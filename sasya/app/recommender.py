"""
Track 02 — Biological Product Recommendation Engine.

Hybrid engine: (1) hard constraint filter on crop/soil/climate/region fit,
(2) transparent weighted scorer combining problem-match, learned efficacy, and
season/timing fit. Every recommendation is explainable (feature contributions),
and Track 3's learned efficacy scores flow in via `catalog.apply_efficacy_overrides`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import catalog

# Growth stage -> preferred application timings
_STAGE_TIMING = {
    "sowing": {"sowing", "seed"},
    "germination": {"sowing", "seed"},
    "vegetative": {"vegetative", "soil", "foliar"},
    "flowering": {"flowering", "foliar"},
    "fruiting": {"flowering", "foliar"},
}

# Scoring weights (interpretable; the learning loop tunes efficacy, not these)
W_PROBLEM_MATCH = 0.45
W_EFFICACY = 0.30
W_TIMING = 0.15
W_REGION = 0.10


def _climate_ok(product: Dict[str, Any], temperature: float, humidity: float) -> bool:
    cc = product.get("climate_conditions", {})
    if temperature < cc.get("temp_min", -100) or temperature > cc.get("temp_max", 100):
        return False
    req = cc.get("humidity", "any")
    if req == "moderate_high" and humidity < 55:
        return False
    return True


def _soil_ok(product: Dict[str, Any], ph: float, texture: Optional[str]) -> bool:
    sc = product.get("soil_conditions", {})
    if ph < sc.get("ph_min", 0) or ph > sc.get("ph_max", 14):
        return False
    if texture and sc.get("texture") and texture not in sc["texture"]:
        return False
    return True


def _timing_fit(product: Dict[str, Any], growth_stage: Optional[str]) -> float:
    if not growth_stage:
        return 0.6  # neutral-positive when unknown
    preferred = _STAGE_TIMING.get(growth_stage.lower(), set())
    app = product.get("application", {})
    tokens = {str(app.get("timing", "")).lower(), str(app.get("method", "")).lower()}
    return 1.0 if tokens & preferred else 0.3


def recommend(
    crop: str,
    detected_problems: List[str],
    temperature: float,
    humidity: float,
    ph: float,
    region: str = "default",
    texture: Optional[str] = None,
    growth_stage: Optional[str] = None,
    efficacy_overrides: Optional[Dict[str, float]] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Return ranked biological product recommendations with explanations."""
    crop = (crop or "").lower().strip()
    problems = set(detected_problems or [])
    products = catalog.apply_efficacy_overrides(efficacy_overrides or {})

    candidates: List[Dict[str, Any]] = []
    for p in products:
        # ---- Hard constraints ----
        if crop and p.suitable_crops and crop not in [c.lower() for c in p.suitable_crops]:
            continue
        if not _soil_ok(p, ph, texture):
            continue
        if not _climate_ok(p, temperature, humidity):
            continue

        # ---- Problem match ----
        matched = problems & set(p.target_problems)
        problem_match = (len(matched) / len(problems)) if problems else 0.4  # generic support if no problems flagged
        if problems and not matched:
            continue  # if we know the problems, only suggest products that address them

        # ---- Scoring components ----
        efficacy = p.efficacy_score
        timing = _timing_fit(p, growth_stage)
        region_fit = 1.0 if (region in p.get("region_fit", []) or region == "default") else 0.4

        score = (
            W_PROBLEM_MATCH * problem_match
            + W_EFFICACY * efficacy
            + W_TIMING * timing
            + W_REGION * region_fit
        )

        candidates.append({
            "product_id": p.id,
            "name": p.name,
            "type": p.type,
            "score": round(score, 4),
            "confidence": round(min(0.99, score), 3),
            "addresses": sorted(matched) if matched else ["general_support"],
            "application": p.get("application", {}),
            "active_ingredients": p.get("active_ingredients", []),
            "efficacy_score": round(efficacy, 3),
            "efficacy_source": p.get("efficacy_source", "prior"),
            "explanation": _explain(p, matched, problem_match, efficacy, timing, region_fit, growth_stage),
            "contributions": {
                "problem_match": round(W_PROBLEM_MATCH * problem_match, 4),
                "efficacy": round(W_EFFICACY * efficacy, 4),
                "timing": round(W_TIMING * timing, 4),
                "region_fit": round(W_REGION * region_fit, 4),
            },
        })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return {
        "crop": crop,
        "detected_problems": sorted(problems),
        "growth_stage": growth_stage,
        "num_candidates": len(candidates),
        "recommendations": candidates[:top_k],
    }


def _explain(product, matched, problem_match, efficacy, timing, region_fit, growth_stage) -> List[str]:
    reasons: List[str] = []
    if matched:
        reasons.append(
            f"Addresses your detected issue(s): {', '.join(sorted(matched))}."
        )
    else:
        reasons.append("Provides general crop support for current conditions.")
    reasons.append(
        f"Historical/observed efficacy score {round(efficacy,2)} "
        f"({product.get('efficacy_source','prior')} value)."
    )
    app = product.get("application", {})
    if app:
        when = app.get("timing", "as needed")
        method = app.get("method", "")
        dose = app.get("dose", "")
        reasons.append(f"Apply at {when} stage via {method} ({dose}).")
    if growth_stage and timing >= 0.9:
        reasons.append(f"Timing aligns with your current '{growth_stage}' stage.")
    return reasons
