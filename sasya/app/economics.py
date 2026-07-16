"""
PS-07 — Yield attribution & ROI predictor.

A transparent agronomic estimate (not a black-box ML claim): from a crop's baseline
attainable yield we subtract stress losses driven by the Track-1 risk score, add an uplift
derived from the recommended biological's learned efficacy, and compute revenue / cost / ROI.
It also attributes the yield story into (a) what the biological contributes and (b) how much
yield is currently at risk (recoverable by acting on the early warnings).

Figures come from data/economics.json (indicative public India values, swappable).
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict

_DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "economics.json")

# Bounds
MAX_STRESS_LOSS = 0.30        # at risk=100, up to 30% of baseline yield is lost
UPLIFT_MIN, UPLIFT_MAX = 0.03, 0.12   # biological uplift range mapped from efficacy 0..1


@lru_cache(maxsize=1)
def _load() -> Dict[str, Any]:
    with open(_DATA, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _crop_econ(crop: str) -> Dict[str, Any]:
    data = _load()
    return data["crops"].get((crop or "").lower().strip(), data["default"])


def estimate(crop: str, area_ha: float, risk_score: float = 30.0,
             biological_efficacy: float = 0.7, biological_cost: float = 3000.0,
             state: str = None) -> Dict[str, Any]:
    """Return a yield + ROI + attribution breakdown for a field, using real MSP/official
    figures and a live Agmarknet market price when a data.gov.in key is configured."""
    from . import adapters

    area_ha = max(0.01, float(area_ha))
    risk_score = max(0.0, min(100.0, float(risk_score)))
    eff = max(0.0, min(1.0, float(biological_efficacy)))

    econ = _crop_econ(crop)
    baseline = float(econ["yield_t_ha"])                   # real avg attainable (t/ha)
    price = float(econ["price_inr_per_ton"])
    price_source = econ.get("price_source", "indicative")
    base_cost = float(econ["base_cost_inr_per_ha"])

    # Prefer a live Agmarknet market price when available (real-time), else the official figure.
    live = adapters.get_market_price(crop, state)
    if live and live.get("price_inr_per_ton"):
        price = float(live["price_inr_per_ton"])
        price_source = live["price_source"]

    stress_factor = MAX_STRESS_LOSS * (risk_score / 100.0)
    attainable = baseline * (1.0 - stress_factor)          # yield WITHOUT biological, under risk
    uplift = UPLIFT_MIN + (UPLIFT_MAX - UPLIFT_MIN) * eff
    with_bio = attainable * (1.0 + uplift)                 # yield WITH biological

    # Per-field totals
    yield_without_t = round(attainable * area_ha, 3)
    yield_with_t = round(with_bio * area_ha, 3)
    baseline_t = round(baseline * area_ha, 3)

    gross = with_bio * area_ha * price
    total_cost = base_cost * area_ha + biological_cost
    net = gross - total_cost
    roi = (net / total_cost * 100.0) if total_cost > 0 else 0.0

    # Attribution (in tonnes and INR)
    bio_gain_t = (with_bio - attainable) * area_ha         # added by the biological
    risk_loss_t = (baseline - attainable) * area_ha        # currently lost to risk (recoverable)

    return {
        "crop": (crop or "").lower(),
        "area_ha": round(area_ha, 3),
        "currency": _load().get("currency", "INR"),
        "risk_score": round(risk_score, 1),
        "assumptions": {
            "baseline_yield_t_per_ha": baseline,
            "price_per_ton": price,
            "price_source": price_source,
            "base_cost_per_ha": base_cost,
            "biological_uplift_pct": round(uplift * 100, 1),
            "stress_loss_pct": round(stress_factor * 100, 1),
            "biological_efficacy": round(eff, 3),
        },
        "yield": {
            "baseline_t": baseline_t,
            "without_biological_t": yield_without_t,
            "with_biological_t": yield_with_t,
        },
        "economics": {
            "gross_revenue": int(round(gross)),
            "total_cost": int(round(total_cost)),
            "net_profit": int(round(net)),
            "roi_percent": round(roi, 1),
        },
        "attribution": {
            "biological_gain_t": round(bio_gain_t, 3),
            "biological_gain_value": int(round(bio_gain_t * price)),
            "risk_loss_recoverable_t": round(risk_loss_t, 3),
            "risk_loss_value": int(round(risk_loss_t * price)),
        },
        "note": "Estimate from indicative public agronomic figures; not financial advice.",
    }
