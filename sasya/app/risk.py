"""
Track 01 — Risk Intelligence.

Combines satellite (NDVI/NDMI), weather, and soil signals into a composite,
explainable risk score with detected problem flags. The detected problems feed
directly into the Track 2 biological-product recommender.
"""

from __future__ import annotations

from typing import Any, Dict, List

from . import adapters


def _vegetation_risk(ndvi: Dict[str, Any]) -> Dict[str, Any]:
    """Lower NDVI and a downward trend => higher vegetation stress risk."""
    current = ndvi.get("ndvi", 0.6)
    baseline = ndvi.get("ndvi_baseline", current)
    dip = max(0.0, baseline - current)

    # Absolute health component (NDVI < 0.5 is stressed for most active crops)
    abs_component = max(0.0, (0.6 - current) / 0.6)  # 0 at 0.6+, ~1 near 0
    trend_component = min(1.0, dip / 0.2)            # a 0.2 drop => full trend risk
    score = round(min(100.0, 100.0 * (0.6 * abs_component + 0.4 * trend_component)), 1)

    flags: List[str] = []
    if current < 0.5:
        flags.append("drought_stress")
    if dip >= 0.1:
        flags.append("poor_root_development")
    if ndvi.get("ndmi", 0.3) < 0.15:
        flags.append("drought_stress")
    return {"score": score, "flags": list(dict.fromkeys(flags)),
            "detail": f"NDVI {current} (baseline {baseline}, dip {round(dip,3)}), NDMI {ndvi.get('ndmi')}"}


def _weather_disease_risk(weather: Dict[str, Any], crop: str) -> Dict[str, Any]:
    """Disease-conducive weather heuristics (humidity + temperature windows)."""
    temp = weather.get("temperature", 25.0)
    humidity = weather.get("humidity", 65.0)
    rain7d = weather.get("rainfall_forecast_7d_mm", 0.0)

    flags: List[str] = []
    score = 0.0

    # Fungal blight: warm-moderate temp + high humidity/rain
    if 15 <= temp <= 28 and (humidity >= 75 or rain7d >= 60):
        score = max(score, 70 + min(20, (humidity - 75)))
        flags.append("fungal_blight")
    # Leaf mold: high humidity, moderate temp
    if humidity >= 85 and 18 <= temp <= 27:
        score = max(score, 65)
        flags.append("leaf_mold")
    # Bacterial spot: warm + wet
    if temp >= 25 and rain7d >= 40:
        score = max(score, 55)
        flags.append("bacterial_spot")
    # Heat stress
    if temp >= 38:
        score = max(score, 60 + min(20, temp - 38))
        flags.append("heat_stress")
    # Insect pressure rises in warm humid conditions
    if 22 <= temp <= 34 and humidity >= 60:
        score = max(score, 45)
        flags.append("insect_pest")

    return {"score": round(min(100.0, score), 1), "flags": list(dict.fromkeys(flags)),
            "detail": f"temp {temp}C, humidity {humidity}%, 7d rain {rain7d}mm"}


def _soil_risk(soil: Dict[str, Any]) -> Dict[str, Any]:
    """
    Soil constraints from REAL SoilGrids properties (pH, organic carbon, total N, texture).
    SoilGrids has no plant-available P/K, so we only flag what is genuinely measured.
    If soil data is unavailable, returns available=False (composite reweights, no fake data).
    """
    if not soil or soil.get("source") == "unavailable" or soil.get("ph") is None:
        return {"score": 0.0, "flags": [], "available": False,
                "detail": f"soil data unavailable ({(soil or {}).get('reason','no data')})"}

    flags: List[str] = []
    score = 0.0
    ph = soil.get("ph")
    oc = soil.get("organic_carbon")            # % (real SoilGrids SOC)
    tn = soil.get("total_nitrogen_g_kg")       # g/kg total N (real)

    # Organic carbon is the most reliable fertility / microbial-activity indicator.
    if oc is not None and oc < 0.5:
        flags.append("low_soil_microbial_activity"); score = max(score, 45)
    # Low organic matter also implies limited nitrogen supply (available N tracks OM).
    if oc is not None and oc < 0.4:
        flags.append("nitrogen_deficiency"); score = max(score, 50)
    # pH extremes (acidity / alkalinity-salinity).
    if ph is not None and (ph >= 8.2 or ph <= 5.3):
        flags.append("salinity_stress"); score = max(score, 45)

    detail = (f"pH {ph}, OC {oc}%, total N {tn} g/kg, "
              f"texture {soil.get('texture')}, CEC {soil.get('cec')} cmol/kg (SoilGrids)")
    return {"score": round(min(100.0, score), 1), "flags": list(dict.fromkeys(flags)),
            "available": True, "detail": detail}


def _band(score: float) -> str:
    if score >= 66:
        return "HIGH"
    if score >= 33:
        return "MODERATE"
    return "LOW"


def assess_risk(lat: float, lon: float, crop: str, region: str = "default",
                when: str | None = None) -> Dict[str, Any]:
    """
    Full Track 1 assessment. Returns composite score, sub-scores, detected problem
    flags (for the recommender), and human-readable early-warning messages.
    """
    ndvi = adapters.get_ndvi(lat, lon, when)
    weather = adapters.get_weather(lat, lon, when)
    soil = adapters.get_soil(lat, lon, region)

    veg = _vegetation_risk(ndvi)
    wea = _weather_disease_risk(weather, crop)
    soi = _soil_risk(soil)

    # Weighted composite. If real soil data is unavailable, reweight to vegetation+weather
    # (never substitute fabricated soil numbers).
    if soi.get("available", True):
        composite = round(0.35 * veg["score"] + 0.35 * wea["score"] + 0.30 * soi["score"], 1)
    else:
        composite = round(0.5 * veg["score"] + 0.5 * wea["score"], 1)

    detected_problems = list(dict.fromkeys(veg["flags"] + wea["flags"] + soi["flags"]))

    warnings: List[str] = []
    if wea["score"] >= 60:
        warnings.append(f"Disease-conducive weather detected ({wea['detail']}). Preventive action advised.")
    if veg["score"] >= 60:
        warnings.append(f"Vegetation stress detected ({veg['detail']}).")
    if soi["score"] >= 50:
        warnings.append(f"Soil constraints detected ({soi['detail']}).")
    if not warnings:
        warnings.append("No high-severity risks detected. Continue routine monitoring.")

    return {
        "location": {"lat": lat, "lon": lon, "region": region},
        "crop": crop,
        "composite_risk_score": composite,
        "risk_band": _band(composite),
        "sub_scores": {
            "vegetation": {"score": veg["score"], "band": _band(veg["score"]), "detail": veg["detail"], "flags": veg["flags"]},
            "weather_disease": {"score": wea["score"], "band": _band(wea["score"]), "detail": wea["detail"], "flags": wea["flags"]},
            "soil": {"score": soi["score"], "band": _band(soi["score"]), "detail": soi["detail"], "flags": soi["flags"], "available": soi.get("available", True)},
        },
        "detected_problems": detected_problems,
        "early_warnings": warnings,
        "signals": {"ndvi": ndvi, "weather": weather, "soil": soil},
    }
