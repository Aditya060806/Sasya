"""
Demo seed + end-to-end walkthrough of the full loop (no server required).

Run:  python seed_demo.py

It demonstrates: Risk -> Recommend -> Log outcomes -> Retrain -> improved Recommend,
printing a before/after so you can show measurable improvement live to judges.
"""

from __future__ import annotations

import json

from app import learning, recommender, risk


def _print(title, obj):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    print(json.dumps(obj, indent=2, default=str))


def main() -> None:
    # A field in Punjab-ish coordinates, rice, kharif.
    lat, lon, crop, region = 30.9, 75.85, "rice", "north"

    # ---- Track 1: assess risk ----
    r = risk.assess_risk(lat, lon, crop, region)
    _print("TRACK 1 — RISK ASSESSMENT", {
        "composite_risk_score": r["composite_risk_score"],
        "risk_band": r["risk_band"],
        "detected_problems": r["detected_problems"],
        "early_warnings": r["early_warnings"],
    })

    problems = r["detected_problems"]
    w, s = r["signals"]["weather"], r["signals"]["soil"]

    # ---- Track 2: recommend (BEFORE learning) ----
    before = recommender.recommend(
        crop=crop, detected_problems=problems,
        temperature=w["temperature"], humidity=w["humidity"], ph=s["ph"],
        region=region, texture=s.get("texture"), growth_stage="vegetative",
        efficacy_overrides=learning.latest_efficacy(),
    )
    _print("TRACK 2 — RECOMMENDATIONS (BEFORE feedback)",
           [{"name": x["name"], "score": x["score"], "efficacy": x["efficacy_score"],
             "source": x["efficacy_source"]} for x in before["recommendations"]])

    # ---- Track 3: seed realistic outcomes ----
    # Suppose Trichoderma performed excellently, and one product underperformed.
    learning.init_db()
    seeds = [
        ("F001", "BP-TRICHO-009", 0.95), ("F002", "BP-TRICHO-009", 0.90),
        ("F003", "BP-TRICHO-009", 0.92), ("F004", "BF-AZOSPIR-002", 0.40),
        ("F005", "BF-AZOSPIR-002", 0.35), ("F006", "BS-SILICON-015", 0.30),
    ]
    for fid, pid, rating in seeds:
        learning.log_outcome(field_id=fid, product_id=pid, success_rating=rating,
                             crop=crop, region=region, season="kharif")
    print(f"\nLogged {len(seeds)} field outcomes.")

    # ---- Track 3: retrain ----
    result = learning.retrain()
    _print("TRACK 3 — RETRAIN (efficacy lift)", {
        "model_version": result["model_version"],
        "num_products_updated": result["num_products_updated"],
        "top_changes": result["changes"][:5],
    })

    # ---- Track 2: recommend (AFTER learning) ----
    after = recommender.recommend(
        crop=crop, detected_problems=problems,
        temperature=w["temperature"], humidity=w["humidity"], ph=s["ph"],
        region=region, texture=s.get("texture"), growth_stage="vegetative",
        efficacy_overrides=learning.latest_efficacy(),
    )
    _print("TRACK 2 — RECOMMENDATIONS (AFTER feedback)",
           [{"name": x["name"], "score": x["score"], "efficacy": x["efficacy_score"],
             "source": x["efficacy_source"]} for x in after["recommendations"]])

    print("\n" + "=" * 70)
    print("LOOP CLOSED: outcomes updated efficacy -> rankings adapted. This is the")
    print("continuous-learning story to demo live for Track 3.")
    print("=" * 70)


if __name__ == "__main__":
    main()
