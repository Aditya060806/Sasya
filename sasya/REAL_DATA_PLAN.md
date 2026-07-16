# Sasya — "Real Data, No Mock" Plan

Goal: replace fabricated/indicative data with **real, verifiable sources**, honestly labelled.
Comprehensive plan → verify each source empirically → implement → test → update provenance.
No overclaiming: where a property genuinely isn't globally measurable (e.g. plant-available
P/K), we report it as *unavailable* rather than invent it.

---

## P1 — Soil: fabricated → **SoilGrids (ISRIC) via Google Earth Engine** [REAL]

**Source:** SoilGrids 250 m v2.0, ISRIC — global ML soil maps, available as GEE community
assets `projects/soilgrids-isric/<property>_mean`. We're already GEE-authenticated → no new key.

**What SoilGrids really provides (per point, top 0–5 cm & 5–15 cm):**
- `phh2o` — pH in water (×10) → real pH
- `nitrogen` — total N (cg/kg) → real N indicator
- `soc` — soil organic carbon (dg/kg) → real organic carbon
- `sand` / `silt` / `clay` (g/kg) → real **texture class**
- `cec` — cation exchange capacity (mmol(c)/kg) → nutrient-holding capacity

**Honest limitation (no mistakes):** SoilGrids has **no plant-available P or K**. So we will:
- Return **real** pH, total N, organic carbon, texture, CEC.
- Report **P and K as `null` / "not measured"** (never fabricate them).
- Rewrite the risk soil-scoring to flag only what's genuinely measured:
  - low total N → `nitrogen_deficiency`
  - low SOC → `low_soil_microbial_activity`
  - pH ≤5.3 or ≥8.2 → `salinity_stress` / acidity
  - (drop the invented P/K/Zn flags; P/K deficiency can be added later from India SHC bulk data)
- **Verify empirically first:** query the assets at a known lat/lon, confirm band names + unit
  scale factors before writing the adapter (avoids unit mistakes).
- **Fail-safe:** if GEE/SoilGrids is unreachable, return `source: "unavailable"` with nulls — the
  risk engine simply omits the soil sub-score rather than showing fake numbers.

**Files:** `adapters.get_soil()` (rewrite), `risk._soil_risk()` (use real fields + None-safe).

---

## P2 — Economics: indicative → **real official data + optional live mandi prices** [REAL]

**Prices (two layers, both real):**
1. **Baseline = official MSP 2024–25** (Govt of India, CACP) — real, citable ₹/quintal→₹/ton.
2. **Live layer (optional) = Agmarknet via data.gov.in API** — real daily mandi modal prices.
   Activates when `DATAGOV_API_KEY` is set; falls back to MSP if absent/unreachable.

**Yields = real official averages** (Directorate of Economics & Statistics / APY) per crop.

**Implementation:**
- Rebuild `data/economics.json` with **real MSP prices + real average yields**, each with a
  `source` citation; add `msp_year`, `yield_source` metadata.
- New `adapters.get_market_price(crop, state?)` → Agmarknet (data.gov.in) when key present,
  else the MSP baseline. `economics.estimate()` uses it, records which source was used.
- ROI model stays a transparent agronomic heuristic (clearly labelled — not a fake ML claim).

**Files:** `data/economics.json` (real values), `adapters.get_market_price()` (new),
`economics.py` (use real price source + report provenance).

---

## P3 — Biological efficacy: hand-set → **literature-grounded, cited priors** [SEMI-REAL, honest]

Real *measured* efficacy needs Syngenta's dataset (orientation). Until then we stop guessing:
- Re-set each product's `efficacy_score` to a value **grounded in a cited public study/review**
  (meta-analyses on Trichoderma, Rhizobium, AMF, seaweed, etc.), stored in the product's
  `evidence` field with the reference, plus `efficacy_basis: "literature"`.
- Catalog header note: *"priors from public literature; swap for Syngenta efficacy data."*
- The Track-3 learning loop still overrides these with **real logged outcomes** over time.

**Files:** `data/catalog/biological_products.json` (evidence + basis labels).

---

## P4 — Learning demo: label honestly [HONEST]
- Keep `seed_demo` but label seeded rows as **"sample outcomes (demo)"** in output/UI.
- Real outcomes logged live during the demo drive genuine efficacy updates.

---

## Not convertible to "real ML" right now (state honestly, don't fake)
- **Risk & recommender weights** are transparent agronomic heuristics. True ML-tuned weights
  require a corpus of real field outcomes — which is exactly what Track 3 accumulates. We keep
  them transparent + documented, not presented as trained-on-real-data.
- **Product catalog = public real biologicals**, not Syngenta's private portfolio (orientation).

---

## Execution order
1. **Verify** SoilGrids GEE assets/units empirically (test script). 
2. Implement real `get_soil()` + rework `risk._soil_risk()` (None-safe). 
3. Real `economics.json` (MSP + yields) + `get_market_price()` adapter (Agmarknet optional). 
4. Cited efficacy priors in the catalog. 
5. Update tests (soil None-safe, economics real fields, price adapter fallback). 
6. Live-verify real soil + economics responses. 
7. Update README **data-provenance** section to reflect real sources.

## Definition of done
- `/risk` soil sub-score uses **real SoilGrids** values (or honestly reports unavailable) — no `mock-shc`.
- `/economics` uses **real MSP/yields** (+ live Agmarknet if key) — provenance shown in response.
- Catalog efficacy is **cited literature**, clearly labelled.
- All tests green; every path fail-safe; README provenance honest.
