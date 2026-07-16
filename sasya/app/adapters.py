"""
Data adapters (pluggable). Every external data source sits behind a simple function
interface so we can swap public/mock sources for the Syngenta CE Hub API and
Biologicals dataset during orientation without touching business logic.

All adapters degrade gracefully to deterministic mock data when a network call or
optional dependency is unavailable, so the prototype always runs and demos.
"""

from __future__ import annotations

import math
import os
from datetime import datetime
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Weather adapter
# ---------------------------------------------------------------------------

def get_weather(lat: float, lon: float, when: Optional[str] = None) -> Dict[str, Any]:
    """
    Return current/forecast weather. Tries Open-Meteo (no API key), falls back to a
    deterministic mock derived from coordinates so results are stable in a demo.
    """
    try:
        import requests  # optional

        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,relative_humidity_2m,precipitation"
            "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum"
            "&forecast_days=7&timezone=auto"
        )
        resp = requests.get(url, timeout=6)
        resp.raise_for_status()
        data = resp.json()
        cur = data.get("current", {})
        daily = data.get("daily", {})
        rainfall_7d = sum(daily.get("precipitation_sum", []) or [0])
        return {
            "source": "open-meteo",
            "temperature": cur.get("temperature_2m", 25.0),
            "humidity": cur.get("relative_humidity_2m", 65.0),
            "precipitation_mm": cur.get("precipitation", 0.0),
            "rainfall_forecast_7d_mm": round(rainfall_7d, 1),
        }
    except Exception:
        # Deterministic mock: temperature/humidity vary smoothly with latitude.
        seed = (abs(lat) * 3.1 + abs(lon) * 1.7)
        temperature = 20 + 12 * abs(math.sin(seed / 10.0))
        humidity = 55 + 35 * abs(math.cos(seed / 7.0))
        rainfall = 40 + 120 * abs(math.sin(seed / 5.0))
        return {
            "source": "mock",
            "temperature": round(temperature, 1),
            "humidity": round(humidity, 1),
            "precipitation_mm": round(rainfall / 30.0, 1),
            "rainfall_forecast_7d_mm": round(rainfall, 1),
        }


# ---------------------------------------------------------------------------
# Soil adapter (Soil Health Card style)
# ---------------------------------------------------------------------------

# SoilGrids (ISRIC) 250 m assets on Earth Engine (0-5 cm topsoil), with unit conversions
# verified empirically against the published ISRIC conversion factors.
_SOILGRIDS = {
    "phh2o": "projects/soilgrids-isric/phh2o_mean",      # pH*10
    "nitrogen": "projects/soilgrids-isric/nitrogen_mean",  # cg/kg  (/100 -> g/kg)
    "soc": "projects/soilgrids-isric/soc_mean",            # dg/kg  (/100 -> %)
    "sand": "projects/soilgrids-isric/sand_mean",          # g/kg   (/10  -> %)
    "silt": "projects/soilgrids-isric/silt_mean",
    "clay": "projects/soilgrids-isric/clay_mean",
    "cec": "projects/soilgrids-isric/cec_mean",            # mmol(c)/kg (/10 -> cmol/kg)
}


def _texture_class(sand_pct: float, silt_pct: float, clay_pct: float) -> str:
    """Map sand/silt/clay % to the catalog's simplified texture vocabulary."""
    if clay_pct >= 35:
        return "clay"
    if sand_pct >= 70:
        return "sandy"
    if sand_pct >= 52 and clay_pct < 20:
        return "sandy_loam"
    return "loam"


def _soil_unavailable(reason: str) -> Dict[str, Any]:
    return {"source": "unavailable", "reason": reason,
            "ph": None, "organic_carbon": None, "total_nitrogen_g_kg": None,
            "cec": None, "texture": None, "N": None, "P": None, "K": None}


def get_soil(lat: float, lon: float, region: str = "default") -> Dict[str, Any]:
    """
    Return a REAL soil profile from SoilGrids (ISRIC) 250 m via Google Earth Engine.
    Provides pH, organic carbon, total nitrogen, texture (sand/silt/clay) and CEC.
    SoilGrids does NOT map plant-available P/K, so those are returned as None (never
    fabricated). If Earth Engine/SoilGrids is unavailable, returns source="unavailable"
    with nulls so the risk engine omits the soil layer rather than showing fake numbers.
    """
    if not _ee_init():
        return _soil_unavailable("earth engine not available")
    try:
        import ee

        pt = ee.Geometry.Point([lon, lat])
        bands = ee.Image([
            ee.Image(aid).select(f"{name}_0-5cm_mean") for name, aid in _SOILGRIDS.items()
        ])
        v = bands.reduceRegion(reducer=ee.Reducer.mean(), geometry=pt.buffer(1500),
                               scale=250, maxPixels=1e9, bestEffort=True).getInfo()

        def g(key):
            return v.get(f"{key}_0-5cm_mean")

        if g("phh2o") is None:
            return _soil_unavailable("no SoilGrids coverage at location")

        ph = round(g("phh2o") / 10.0, 1)
        soc_pct = round(g("soc") / 100.0, 2) if g("soc") is not None else None
        total_n = round(g("nitrogen") / 100.0, 2) if g("nitrogen") is not None else None
        sand = g("sand") / 10.0 if g("sand") is not None else None
        silt = g("silt") / 10.0 if g("silt") is not None else None
        clay = g("clay") / 10.0 if g("clay") is not None else None
        cec = round(g("cec") / 10.0, 1) if g("cec") is not None else None
        texture = _texture_class(sand, silt, clay) if None not in (sand, silt, clay) else None

        return {
            "source": "soilgrids-isric",
            "ph": ph,
            "organic_carbon": soc_pct,           # %
            "total_nitrogen_g_kg": total_n,      # g/kg (total N, not plant-available)
            "cec": cec,                          # cmol(c)/kg
            "texture": texture,
            "sand_pct": round(sand, 1) if sand is not None else None,
            "silt_pct": round(silt, 1) if silt is not None else None,
            "clay_pct": round(clay, 1) if clay is not None else None,
            # Plant-available N/P/K are not provided by SoilGrids -> honestly null.
            "N": None, "P": None, "K": None,
        }
    except Exception as exc:
        return _soil_unavailable(f"SoilGrids query failed: {exc}")


# ---------------------------------------------------------------------------
# Satellite / NDVI adapter
# ---------------------------------------------------------------------------

# Earth Engine init is attempted once and cached. Set EE_PROJECT to your Cloud
# project ID (e.g. "ee-yourname"). Optionally set EE_SERVICE_ACCOUNT_JSON to a
# service-account key path for non-interactive auth.
_EE_STATE = {"tried": False, "ok": False}


def _gcloud_access_token() -> Optional[str]:
    """Fetch an OAuth access token from the locally authenticated gcloud CLI.

    This reuses `gcloud auth login` credentials and avoids browser OAuth flows that
    some managed/organization accounts block. Token is short-lived (~1h); callers
    should re-init if it expires.
    """
    import shutil
    import subprocess

    exe = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "auth", "print-access-token"],
                             capture_output=True, text=True, timeout=30)
        token = (out.stdout or "").strip()
        return token or None
    except Exception:
        return None


def _ee_init() -> bool:
    """Initialize Earth Engine once. Returns True on success, False otherwise.

    Auth precedence:
      1. EE_SERVICE_ACCOUNT_JSON  — service-account key (best for servers/CI).
      2. gcloud access token      — reuses `gcloud auth login` (bypasses blocked OAuth).
      3. persistent/ADC creds     — standard `earthengine authenticate`.
    """
    if _EE_STATE["tried"]:
        return _EE_STATE["ok"]
    _EE_STATE["tried"] = True
    try:
        project = os.environ.get("EE_PROJECT")
        sa_json = os.environ.get("EE_SERVICE_ACCOUNT_JSON")

        # Earth Engine's Cloud API requires a project. Without one (or a service
        # account), skip init entirely and use the mock fallback — this keeps the
        # app fast and predictable when EE isn't configured.
        if not project and not sa_json:
            _EE_STATE["ok"] = False
            _EE_STATE["error"] = "EE_PROJECT not set"
            return False

        import ee

        if sa_json and os.path.exists(sa_json):
            import json
            with open(sa_json) as fh:
                email = json.load(fh).get("client_email")
            creds = ee.ServiceAccountCredentials(email, sa_json)
            ee.Initialize(creds, project=project)
        elif os.environ.get("EE_AUTH", "").lower() == "gcloud" or _gcloud_access_token():
            from google.oauth2.credentials import Credentials
            token = _gcloud_access_token()
            if not token:
                raise RuntimeError("gcloud access token unavailable")
            ee.Initialize(Credentials(token), project=project)
        elif project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        _EE_STATE["ok"] = True
    except Exception as exc:  # not authenticated / not registered / offline
        _EE_STATE["ok"] = False
        _EE_STATE["error"] = str(exc)
    return _EE_STATE["ok"]


def _mock_ndvi(lat: float, lon: float) -> Dict[str, Any]:
    seed = (abs(lat) * 1.3 + abs(lon) * 0.9)
    base = 0.45 + 0.35 * abs(math.sin(seed / 6.0))          # 0.45 - 0.80
    recent = base - (0.12 if int(seed) % 2 == 0 else 0.0)   # simulate stress dip
    series = [round(base + 0.02 * math.sin(i / 2.0), 3) for i in range(6)]
    series[-1] = round(recent, 3)
    ndmi_base = 0.1 + 0.3 * abs(math.cos(seed / 4.0))
    ndmi_series = [round(ndmi_base + 0.03 * math.sin(i / 1.5), 3) for i in range(6)]
    return {"source": "mock", "ndvi": round(recent, 3), "ndvi_baseline": round(base, 3),
            "ndmi": ndmi_series[-1], "ndmi_series": ndmi_series, "series": series}


def get_ndvi(lat: float, lon: float, when: Optional[str] = None,
             buffer_m: int = 50) -> Dict[str, Any]:
    """
    Return NDVI/NDMI vegetation indices for a field from Sentinel-2 (via Google Earth
    Engine) as a recent time series. Falls back to a deterministic mock series if EE is
    unavailable/unauthenticated so the risk engine and dashboard always render.
    """
    if not _ee_init():
        return _mock_ndvi(lat, lon)

    try:
        import ee

        end = ee.Date(when) if when else ee.Date(datetime.utcnow().strftime("%Y-%m-%d"))
        start = end.advance(-180, "day")   # ~full crop cycle
        point = ee.Geometry.Point([lon, lat])
        region = point.buffer(buffer_m)

        def add_indices(img):
            ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
            ndmi = img.normalizedDifference(["B8", "B11"]).rename("NDMI")
            return img.addBands([ndvi, ndmi])

        coll = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(point)
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
            .map(add_indices)
            .sort("system:time_start")
        )

        def reduce_img(img):
            stats = img.select(["NDVI", "NDMI"]).reduceRegion(
                reducer=ee.Reducer.mean(), geometry=region, scale=10, maxPixels=1e9)
            return ee.Feature(None, {
                "date": img.date().format("YYYY-MM-dd"),
                "NDVI": stats.get("NDVI"),
                "NDMI": stats.get("NDMI"),
            })

        feats = coll.map(reduce_img).filter(ee.Filter.notNull(["NDVI"]))
        # One round-trip: pull all three arrays together.
        arrays = feats.reduceColumns(
            ee.Reducer.toList(3), ["date", "NDVI", "NDMI"]).get("list").getInfo() or []

        if not arrays:
            out = _mock_ndvi(lat, lon)
            out["source"] = "mock (no cloud-free S2 scenes in window)"
            return out

        dates = [row[0] for row in arrays]
        series = [round(float(row[1]), 3) for row in arrays]
        # Keep NDMI aligned with dates/NDVI (None where missing) so the chart lines up.
        ndmi_series = [round(float(row[2]), 3) if row[2] is not None else None for row in arrays]
        ndmi_vals = [v for v in ndmi_series if v is not None]

        current = series[-1]
        # Trailing recent baseline: mean of the 3 scenes before the latest, so a genuine
        # dip stands out (a 180-day mean would be dragged down by the sowing/bare period).
        prior = series[-4:-1] if len(series) >= 4 else series[:-1]
        baseline = round(sum(prior) / len(prior), 3) if prior else current
        ndmi = ndmi_vals[-1] if ndmi_vals else 0.2
        return {"source": "gee-sentinel2", "ndvi": current, "ndvi_baseline": baseline,
                "ndmi": ndmi, "ndmi_series": ndmi_series, "series": series, "dates": dates,
                "scenes": len(series), "window_days": 180}
    except Exception as exc:
        out = _mock_ndvi(lat, lon)
        out["source"] = f"mock (EE query failed: {exc})"
        return out


# ---------------------------------------------------------------------------
# Market price adapter — Agmarknet daily mandi prices via data.gov.in (real)
# ---------------------------------------------------------------------------
# data.gov.in "Variety-wise Daily Market Prices" resource (Agmarknet source).
_AGMARKNET_RESOURCE = "9ef84268-d588-465a-a308-a864a43d0070"

# Map our crop keys to Agmarknet commodity names where they differ.
_AGMARKNET_COMMODITY = {
    "rice": "Rice", "wheat": "Wheat", "maize": "Maize", "cotton": "Cotton",
    "chickpea": "Bengal Gram(Gram)(Whole)", "pigeonpeas": "Arhar (Tur/Red Gram)(Whole)",
    "lentil": "Lentil (Masur)(Whole)", "mungbean": "Green Gram (Moong)(Whole)",
    "blackgram": "Black Gram (Urad Beans)(Whole)", "soybean": "Soyabean",
    "sugarcane": "Sugarcane", "jute": "Jute", "banana": "Banana", "grapes": "Grapes",
    "orange": "Orange", "apple": "Apple", "mango": "Mango", "pomegranate": "Pomegranate",
    "papaya": "Papaya", "tomato": "Tomato", "potato": "Potato", "muskmelon": "Musk Melon",
    "watermelon": "Water Melon",
}


# Small in-memory cache so the (often slow/flaky) government API is queried at most once
# per crop per TTL — successes cached for hours, failures briefly, so the demo never hangs.
_PRICE_CACHE: Dict[str, Any] = {}
_PRICE_TTL_OK = 6 * 3600      # daily prices → 6h
_PRICE_TTL_FAIL = 600         # after a failure/502, wait 10 min before retrying


def get_market_price(crop: str, state: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Return the live average modal mandi price (INR/ton) for a crop from Agmarknet via the
    data.gov.in API. Requires env DATAGOV_API_KEY. Returns None if no key / no data / error /
    timeout, so the caller falls back to the official MSP figure. Cached + fast-fail so the
    government API's frequent slowness/502s never block the app. (Prices are ~1-2 days behind.)
    """
    import time

    api_key = os.environ.get("DATAGOV_API_KEY")
    if not api_key:
        return None
    commodity = _AGMARKNET_COMMODITY.get((crop or "").lower())
    if not commodity:
        return None

    ckey = f"{commodity}|{state or ''}"
    hit = _PRICE_CACHE.get(ckey)
    if hit and (time.time() - hit["ts"] < (_PRICE_TTL_OK if hit["val"] else _PRICE_TTL_FAIL)):
        return hit["val"]

    val = None
    try:
        import requests

        params = {"api-key": api_key, "format": "json", "limit": 100,
                  "filters[commodity]": commodity}
        if state:
            params["filters[state]"] = state
        resp = requests.get(f"https://api.data.gov.in/resource/{_AGMARKNET_RESOURCE}",
                            params=params, timeout=6)
        resp.raise_for_status()
        records = resp.json().get("records", [])
        prices = []
        for r in records:
            try:
                prices.append(float(r.get("modal_price")))
            except (TypeError, ValueError):
                continue
        if prices:
            avg_per_quintal = sum(prices) / len(prices)
            val = {
                "price_inr_per_ton": round(avg_per_quintal * 10.0),   # quintal -> ton
                "price_source": f"agmarknet-live (data.gov.in), {len(prices)} mandi records",
                "commodity": commodity,
            }
    except Exception:
        val = None

    _PRICE_CACHE[ckey] = {"val": val, "ts": time.time()}
    return val


def get_ndvi_tile(lat: float, lon: float, when: Optional[str] = None,
                  buffer_m: int = 3000) -> Optional[Dict[str, Any]]:
    """
    Return an XYZ tile-URL template for a Sentinel-2 NDVI composite around the field,
    for overlaying on a Leaflet/web map. Returns None if Earth Engine isn't available.
    Palette: red (bare/stressed) -> yellow -> green (healthy vegetation).
    """
    if not _ee_init():
        return None
    try:
        import ee

        end = ee.Date(when) if when else ee.Date(datetime.utcnow().strftime("%Y-%m-%d"))
        start = end.advance(-90, "day")
        region = ee.Geometry.Point([lon, lat]).buffer(buffer_m)
        coll = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(region)
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
        )
        if coll.size().getInfo() == 0:
            return None
        composite = coll.median()
        ndvi = composite.normalizedDifference(["B8", "B4"]).clip(region)
        vis = {"min": 0.0, "max": 0.8,
               "palette": ["#d73027", "#fee08b", "#a6d96a", "#1a9850"]}
        mapid = ndvi.getMapId(vis)
        fetcher = mapid["tile_fetcher"]
        return {
            "tile_url": fetcher.url_format,
            "center": [lat, lon],
            "palette": vis["palette"],
            "legend": {"min": vis["min"], "max": vis["max"], "label": "NDVI"},
        }
    except Exception:
        return None
