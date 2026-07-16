# HACK CORE 2026 — Sasya (सस्य): Comprehensive Winning Plan
> Sasya = Sanskrit for "crop / that which is cultivated." Built by Aditya Pandey — https://github.com/Aditya060806/Sasya

> Organized by ANNAM.AI (IIT Ropar) + Syngenta Biologicals + Google
> Built by Aditya Pandey · https://github.com/Aditya060806/Sasya · Build Sprint: 9–11 Sept 2026 (36 hrs, IIT Ropar)
> This document is the master plan. It defines the winning thesis, the repo/model
> research, the architecture, the data strategy, per-track solution design, the
> continuous-learning loop, and a phase-by-phase implementation roadmap.

---

## 0. TL;DR — The Winning Thesis

Most teams will build a generic "crop recommendation + disease detection" app. **That loses.**
The problem statement is narrowly about **biological products** (Syngenta biologicals:
biopesticides, biostimulants, biofertilizers) and a **closed learning loop**. We win by being
the team that most precisely and completely nails the three required capabilities:

1. **VISUALISE** → Risk Intelligence dashboard (climate + soil + disease risk, per region/crop/season) using **satellite NDVI + weather + disease surveillance**.
2. **RECOMMEND** → A **Biological Product Recommendation Engine** (not just crop selection): *what biological to apply, when, and why* — grounded in agronomic + product-efficacy data.
3. **TRACK & IMPROVE** → An **outcome-logging + continuous-learning loop** that measurably improves recommendations season over season.

Differentiators judges will reward: **explainability (SHAP + Grad-CAM + LLM rationale)**,
**Indian-context authenticity** (real Soil Health Card data, Indian districts/seasons, local
languages via Gemini), **a genuine feedback loop that retrains**, and a **clean, demo-able prototype**.

---

## 1. What the Hackathon Actually Wants (decoded)

### 1.1 The three tracks
| Track | Goal | Expected Output | Key Data |
|-------|------|-----------------|----------|
| **01 Risk Intelligence** | See threats before they strike | Intuitive risk visualisation + early warnings | Weather APIs, satellite imagery (NDVI), soil maps, disease surveillance |
| **02 Biological Product Recommendation** | Match product to need precisely | Advisory: which biological, when, why | Agronomic data, product efficacy data, local env variables |
| **03 Outcome Tracking & Continuous Learning** | Systems that improve every season | Closed-loop learning system | Farmer/field-agent outcome logs |

> Teams may pick one track or span multiple. **We span all three** — a single coherent product
> that does Visualise → Recommend → Track → Improve. This directly matches the "Deliverables"
> and "Evaluation" sections and shows the full loop, which is the stated vision.

### 1.2 Evaluation criteria (from the brief) → how we score high
- **Clear problem articulation** → Frame around the Indian biological-product adoption gap.
- **Solution representation (prototype)** → Working web dashboard + API + mobile-ready.
- **Functional highlights: Awareness, Recommendation, Feedback loop** → All three present and demoed live.
- **Decision-making process** → Explainability layer (SHAP/Grad-CAM/LLM) on every recommendation.
- **Visual components** → Maps, NDVI overlays, risk heatmaps, charts.
- **Core requirements**: problem-solution fit clarity, usability for target users, latest tech to *simulate the algorithm and visualize impact*.

### 1.3 Free infrastructure we should exploit (given by organizers)
- **Syngenta CE Hub API** — crop + environmental data (`/crop-data`, `/env-index`). Integrate during orientation.
- **Syngenta Biologicals product-efficacy datasets** — proprietary, released for the hackathon. **This is the crown jewel for Track 2** — our engine must be architected to ingest it.
- **Mentorship** from Syngenta GCC + ANNAM.AI — use for domain validation.

> **Design principle:** build against a **pluggable data adapter** so that when the Syngenta
> datasets/APIs drop at orientation, we swap our mock/public data for theirs in hours, not days.

---

## 2. Gap Analysis — Existing Codebase vs. What We Need

You already have (repo `AICropRecommendation`):
- `ai_v2/` — RandomForest crop recommender (22 crops) + FastAPI. **Reusable as a feature-engineering + tabular-ML base**, but must be **repurposed toward biological-product recommendation**.
- `diseases_detection_ai/` — ResNet50, 15 classes (Pepper/Potato/Tomato), Grad-CAM. **Directly reusable for Track 1 disease-risk**, upgradeable with a stronger HF model.
- `backend/` — Express + FastAPI marketplace (mock). **Partially reusable**; we will refocus on outcome-logging + data APIs.
- `client/` — Next.js 15 + Clerk dashboard. **Reusable as the Track 1 visualisation shell.**
- `androidapp/` — Expo RN app. **Reusable for field-agent outcome logging (Track 3).**
- `ai(retarded)/` — legacy. **Archive/ignore.**

Missing (must build):
- ❌ **NDVI / satellite risk layer** (Track 1 core).
- ❌ **Biological product catalog + efficacy-matching engine** (Track 2 core).
- ❌ **Outcome logging + continuous-learning retrain pipeline** (Track 3 core).
- ❌ **Unified region/crop/season risk scoring**.
- ❌ **LLM advisory (Gemini) in Indian languages** + RAG over a biological-product knowledge base.
- ❌ **Real Indian data** (Soil Health Card, districts, seasons).

---

## 3. Research: Repo & Model Comparison

### 3.1 Disease detection models (Hugging Face) — for Track 1 risk + scan
| Model | Arch | Reported Acc | Classes | Best for | Verdict |
|-------|------|--------------|---------|----------|---------|
| `liriope/PlantDiseaseDetection` | EfficientNet-B4 | 97.66% (PlantVillage) | PlantVillage | Server-side accuracy | ⭐ Primary server model |
| `Daksh159/plant-disease-mobilenetv2` | MobileNetV2 | production-ready | 38 | Mobile / edge / offline | ⭐ Mobile model |
| `wambugu71/crop_leaf_diseases_vit` | ViT | — | corn/potato/rice/wheat | Cereal-focused (India-relevant) | ✔ Secondary |
| `JK-TK/PlantDiseaseDetection` | YOLO | 69.8% mAP50 (field) | many | *Real field images* (harder, realistic) | ✔ Robustness demo |
| `Arko007/nfnet-f1-plant-disease` | NFNet-F1 | realistic macro-F1 | — | Honest benchmarking | ✔ Cite for rigor |
| `eymenslimani/plant-disease-detector` | — | 79.86% | — | Baseline | ➖ |
| Your `crop_disease_v3_model.pth` | ResNet50 | 90.09% | 15 (Pepper/Potato/Tomato) | Already integrated + Grad-CAM | ✔ Keep as fallback |

> **Decision:** Server = EfficientNet-B4 (accuracy) with your ResNet50 as fallback; Mobile = MobileNetV2.
> Caveat: PlantVillage accuracies are lab-clean; real field accuracy is lower (see YOLO 69.8%).
> We will **state this honestly** and show field robustness — judges reward intellectual honesty.

### 3.2 Crop / NPK / fertilizer models (Hugging Face) — feed Track 2
| Model | Type | Use |
|-------|------|-----|
| `Novadotgg/Crop-recommendation` | RandomForest (N,P,K,pH,temp,humidity,rainfall) | Baseline crop suitability |
| `DNgigi/NPKRecommendation` | RF regressor → NPK needs | Nutrient-gap → biostimulant/biofertilizer trigger |
| `Briankabiru/FertiliserAdvisor` | Fertilizer requirement | Nutrient advisory layer |
| `AventIQ-AI/Crop_Recommendation` | DistilBERT (text) | Alt approach / ensemble |

> **Decision:** Reuse your existing RF pipeline; add `DNgigi/NPKRecommendation` to compute
> **nutrient gaps**, which become **triggers** for biological product recommendation.

### 3.3 NDVI / satellite (GitHub) — Track 1 core
| Repo | Stack | Strength | Verdict |
|------|-------|----------|---------|
| `IndigoWizard/NDVI-Viewer` | Streamlit + geemap + folium | Compare NDVI across time/location, on-the-fly Sentinel-2 | ⭐ Reference implementation to adapt |
| `SylviaChebetEMTH/Crop-Analysis` | React + Flask + GEE | Many indices (NDVI, EVI, NDWI, SAVI, NDMI, LAI) | ⭐ Multi-index logic to port |
| `starfiee/ndvi-pipeline` | Python + GEE | Polygon → cloud-free Sentinel-2 → NDVI stats + classification | ✔ Batch pipeline pattern |
| `MarcYin/Sen2Yield` | GEE | Yield from Sentinel | ✔ Yield-risk angle |
| `giswqs/streamlit-geospatial`, `leafmap`, `geemap` | Python geospatial | Toolkit backbone | ⭐ Use libraries directly |

> **Decision:** Use **geemap/leafmap + Google Earth Engine + Sentinel-2 L2A**, architecture inspired
> by `IndigoWizard/NDVI-Viewer`, multi-index logic from `Crop-Analysis`. Field polygon → NDVI/NDMI
> time series → vegetation-stress classification → risk score.

### 3.4 Full-stack AgriTech references (GitHub) — patterns to borrow
| Repo | Notable |
|------|---------|
| `kaymen99/AgriGo` | Crop disease + fertilizer rec, clean structure |
| `Blacksujit/ArogyaKrishi` | Disease + soil + fertilizer, Docker/Flask MVP layout |
| `shukur-alom/leaf-diseases-detect` | FastAPI + Streamlit + Llama Vision; severity + treatment |
| `rimabhowal/plant-disease-identifier` | Gemini Vision + LangChain advisory |
| `Aakarsh076788/cropguard-ai` | EfficientNet-B0 99.85% PlantVillage (research site) |

### 3.5 LLM advisory + RAG (Track 2/3 explainability, Indian languages)
| Resource | Use |
|----------|-----|
| **Gemini API** (Google is a partner!) | Vision + multilingual advisory; use their sponsor tech = bonus points |
| `soketlabs/SARTHI-AgriData` (HF dataset) | Biologically-validated **Indian** agri advisories → RAG corpus |
| AgriLLM-India / AgroLLM (papers) | RAG design patterns; region-aware retrieval |

### 3.6 Indian authenticity data (huge credibility win)
| Source | Use |
|--------|-----|
| `google-research-datasets/india-soil-health-card` | Real Indian **Soil Health Card** data (N,P,K,pH,EC,OC,S,Zn,B,Fe,Mn,Cu) |
| data.gov.in / aikosh SHC Dataset | District-level soil + scheme data |
| IMD / Open-Meteo weather API | Free weather + forecast for risk |
| PlantVillage | Disease image training/eval |

---

## 4. Final Architecture

```
                         ┌───────────────────────────────────────────────┐
                         │                FRONTENDS                       │
                         │  Next.js web dashboard  │  Expo mobile (field) │
                         └───────────────┬───────────────────┬───────────┘
                                         │ REST/JSON          │
                         ┌───────────────▼───────────────────▼───────────┐
                         │           API GATEWAY (FastAPI)                │
                         │   auth · rate-limit · request routing          │
                         └───┬───────────┬───────────┬───────────┬────────┘
             ┌───────────────▼┐ ┌────────▼────────┐ ┌▼───────────▼┐ ┌─────▼──────┐
             │ RISK SERVICE   │ │ RECOMMENDER     │ │ OUTCOME/    │ │ ADVISORY   │
             │ (Track 1)      │ │ ENGINE (Track 2)│ │ LEARNING    │ │ (Gemini +  │
             │ NDVI+weather+  │ │ biological prod │ │ (Track 3)   │ │ RAG, i18n) │
             │ disease CV     │ │ efficacy match  │ │ log+retrain │ │            │
             └───────┬────────┘ └───────┬─────────┘ └─────┬───────┘ └─────┬──────┘
                     │                  │                 │               │
             ┌───────▼──────────────────▼─────────────────▼───────────────▼──────┐
             │                       DATA LAYER (adapters)                        │
             │  Sentinel-2/GEE · Weather API · Soil Health Card · Syngenta CE Hub │
             │  Biological Product Catalog + Efficacy · Outcome DB (Postgres)     │
             └────────────────────────────────────────────────────────────────────┘
```

### 4.1 Tech stack (final)
- **Backend:** Python 3.11, **FastAPI**, Pydantic v2, Uvicorn. One gateway + modular services.
- **ML:** scikit-learn / XGBoost (tabular), PyTorch + timm (EfficientNet/MobileNet), SHAP, Grad-CAM.
- **Geospatial:** Google Earth Engine, `geemap`, `leafmap`, `rasterio`, `folium`; Sentinel-2 L2A.
- **LLM/RAG:** Gemini API + a vector store (FAISS/Chroma) over `SARTHI-AgriData` + product KB.
- **DB:** PostgreSQL (outcomes, catalog, users); SQLite for local dev.
- **Frontend:** Next.js 15 (existing) + Recharts + Leaflet/Mapbox; Expo RN for field logging.
- **Deploy:** Docker Compose; optionally Google Cloud Run (partner-aligned).
- **Data adapters:** every external source behind an interface → swap mock↔Syngenta fast.

### 4.2 Repo restructure (target)
```
sasya/
├── services/
│   ├── gateway/            # FastAPI entry, routing, auth
│   ├── risk/               # Track 1: NDVI, weather, disease CV, risk scoring
│   ├── recommender/        # Track 2: biological product engine + efficacy match
│   ├── learning/           # Track 3: outcome logging + retrain pipeline
│   └── advisory/           # Gemini + RAG multilingual explanations
├── ml/
│   ├── disease_cv/         # EfficientNet-B4 / MobileNetV2 / ResNet50 fallback
│   ├── tabular/            # crop suitability + NPK gap models
│   └── training/           # retrain jobs, eval, model registry
├── data/
│   ├── adapters/           # syngenta_hub, weather, gee, soil_health_card
│   ├── catalog/            # biological_products.json (+ efficacy matrix)
│   └── knowledge_base/     # RAG corpus (advisories, product docs)
├── web/                    # Next.js dashboard (from existing client/)
├── mobile/                 # Expo app (from existing androidapp/)
├── infra/                  # docker-compose, env, deploy
└── docs/                   # this plan, API docs, demo script
```

---

## 5. Data Strategy

### 5.1 Sources & fallbacks
| Need | Primary (hackathon) | Public fallback (build now) |
|------|--------------------|------------------------------|
| Crop + env index | Syngenta CE Hub API | Open-Meteo + Kaggle crop dataset |
| Product efficacy | Syngenta Biologicals dataset | Curated `biological_products.json` from public biostimulant/biopesticide literature |
| Soil | Syngenta / SHC | `india-soil-health-card` + data.gov.in |
| Satellite | GEE Sentinel-2 | same (GEE is free) |
| Weather | IMD/Syngenta | Open-Meteo |
| Advisory corpus | Syngenta docs | `SARTHI-AgriData` + agri extension PDFs |

### 5.2 Biological product catalog (we author this now)
Schema per product:
```json
{
  "product_id": "SB-BIOSTIM-001",
  "name": "<biostimulant name>",
  "type": "biostimulant|biopesticide|biofertilizer",
  "active_ingredients": ["Bacillus subtilis", ...],
  "target_problems": ["nitrogen_deficiency", "drought_stress", "fungal_blight"],
  "suitable_crops": ["rice", "wheat", "cotton", ...],
  "soil_conditions": {"ph_min": 5.5, "ph_max": 8.0, "texture": ["loam","clay"]},
  "climate_conditions": {"temp_min": 15, "temp_max": 38, "humidity": "any"},
  "application": {"timing": "vegetative|flowering|sowing", "method": "foliar|soil|seed", "dose": "..."},
  "efficacy_score": 0.0,       // filled/updated by outcome loop
  "evidence": ["doi/ref"],
  "region_fit": ["north","south","east","west"]
}
```
> When Syngenta's real efficacy data arrives, we map their fields into this schema via an adapter.

---

## 6. Track-by-Track Solution Design

### 6.1 Track 01 — Risk Intelligence (VISUALISE)
**Inputs:** field location (polygon or lat/lon + area), crop, season/date, region.
**Pipeline:**
1. **Satellite NDVI/NDMI** via GEE Sentinel-2 → vegetation health + moisture stress; time-series trend.
2. **Weather risk** via forecast API → temp/rainfall/humidity anomalies → disease-conducive conditions (e.g., high humidity + moderate temp → blight risk).
3. **Disease risk (CV)** → optional leaf-image scan → EfficientNet-B4 + Grad-CAM → disease + severity.
4. **Soil risk** → SHC nutrient status → deficiency flags.
5. **Composite Risk Score** = weighted blend (vegetation, weather-disease, soil) → 0–100 with sub-scores.
**Output (dashboard):**
- Map with NDVI overlay + risk heat layer.
- Risk cards: "Fungal blight risk: HIGH (humidity 85% + temp 24°C, NDVI dip 0.62→0.48)".
- Early-warning alerts + trend charts.

### 6.2 Track 02 — Biological Product Recommendation Engine (RECOMMEND)
**Inputs:** crop, soil (N,P,K,pH,texture), climate, detected risks (from Track 1), growth stage.
**Engine (hybrid):**
1. **Rule/constraint filter:** match product `target_problems` ↔ detected risks; filter by crop/soil/climate/region fit.
2. **ML ranker:** score candidates by `efficacy_score` × condition-match × season-timing (learning-to-rank; starts rule-weighted, learns from outcomes).
3. **Timing model:** map growth stage + season → optimal application window.
4. **Explainability:** SHAP on the ranker + **Gemini rationale** ("Recommended *X* because your soil shows N-deficiency and NDVI indicates early stress; apply at vegetative stage, foliar, in the next 7–10 days").
**Output:** ranked biological products with *what / when / why / how much*, multilingual.

### 6.3 Track 03 — Outcome Tracking & Continuous Learning (TRACK & IMPROVE)
**Logging (web + mobile):** farmer/agent records: product used, application date, observed outcome (yield delta, disease reduction, cost), photos, field id, season.
**Data model:** `outcomes(field_id, product_id, crop, season, pre_metrics, post_metrics, rating, ts)`.
**Learning loop:**
1. Aggregate outcomes → update each product's `efficacy_score` per (crop, soil-class, climate-zone).
2. Periodic **retrain** of the ranker (scheduled job / manual "Retrain" button for demo).
3. **Model registry** with versioning + eval; show before/after metric lift in the UI.
4. Close the loop: improved scores feed Track 2's next recommendations.
> For the demo, we **seed historical outcomes** and show a live "retrain → recommendations improve" moment. This literally demonstrates the stated vision.

### 6.4 Cross-cutting — Advisory (Gemini + RAG, Indian languages)
- RAG over product KB + `SARTHI-AgriData` → grounded, non-hallucinated advice.
- Gemini for: image reasoning (secondary to CV), natural-language explanations, translation to Hindi/Punjabi/Tamil/etc.
- Using **Google's Gemini** aligns with the sponsor → strategic bonus.

---

## 7. Phased Implementation Roadmap

> Ordered by leverage. Phases 0–3 are pre-sprint prep; the 36-hr sprint executes 4–7 + polish.

### Phase 0 — Foundation & scaffolding
- [ ] Create `sasya/` structure + docker-compose + FastAPI gateway skeleton.
- [ ] Data-adapter interfaces (weather, gee, soil, syngenta_hub) with mock impls.
- [ ] Port existing disease CV + tabular models into `ml/`.

### Phase 1 — Track 1 vertical slice (Risk)
- [ ] GEE auth + Sentinel-2 NDVI/NDMI for a field polygon (adapt IndigoWizard pattern).
- [ ] Weather-risk + disease-conducive rules.
- [ ] Composite risk scoring + `/risk` endpoint.
- [ ] Dashboard map + risk cards (Next.js).

### Phase 2 — Track 2 vertical slice (Recommend)
- [ ] Author `biological_products.json` (30–60 products) + efficacy matrix.
- [ ] Rule filter + ML ranker + timing logic + `/recommend` endpoint.
- [ ] SHAP + Gemini rationale; multilingual output.

### Phase 3 — Track 3 vertical slice (Learn)
- [ ] Outcome logging endpoints + Postgres schema + mobile/web forms.
- [ ] Efficacy aggregation + retrain job + model registry.
- [ ] "Retrain & compare" demo view (metric lift before/after).

### Phase 4 — Integration & explainability polish
- [ ] Wire Track 1 risks → Track 2 triggers → Track 3 logging → back to Track 2.
- [ ] Unified explainability panel (SHAP + Grad-CAM + LLM).

### Phase 5 — Indian authenticity
- [ ] Load Soil Health Card data; district/season presets; local-language UI.

### Phase 6 — Demo & presentation
- [ ] Seed realistic demo scenario (one district, one crop, full loop).
- [ ] Deck: problem → solution → live demo → metrics → scalability → impact.
- [ ] Docker one-command spin-up; fallback recorded video.

### Phase 7 — Orientation-day swap
- [ ] Replace mock adapters with **Syngenta CE Hub API + Biologicals dataset**.
- [ ] Re-fit ranker on real efficacy data; validate with mentors.

---

## 8. Presentation & Scoring Strategy
- **Open with the gap:** biologicals are effective but under-adopted in India due to *uncertainty about what/when*. Our loop removes that uncertainty.
- **Live demo the full loop** in one continuous flow (Visualise → Recommend → Log → Retrain → improved Recommend).
- **Lead with explainability** — every recommendation has a "why".
- **Show honest metrics** (incl. field vs lab accuracy gap) → credibility.
- **Emphasize scalability & user-centricity** — mobile-first, offline-capable, local languages, works for grower/distributor/retailer.
- **Name-drop the stack alignment**: Gemini (Google), Syngenta data, GEE.

---

## 9. Risks & Mitigations
| Risk | Mitigation |
|------|-----------|
| GEE auth/quota during sprint | Pre-authenticate; cache sample tiles; static NDVI fallback |
| Syngenta data format unknown | Adapter pattern + generic schema; swap in hours |
| Field-image accuracy lower than lab | Disclose; add confidence thresholds + LLM cross-check |
| 36-hr scope creep | Vertical slices; each track demo-able independently |
| Model retrain too slow for live demo | Small seeded dataset + pre-computed "after" state |
| LLM hallucination | RAG grounding + rule constraints + cite sources |

---

## 10. Build Status

### ✅ DONE (runnable, tested — see `sasya/`)
- [x] Scaffolded unified backend `sasya/` with pluggable data adapters (weather/soil/NDVI).
- [x] Authored biological product catalog v1 (16 products, public data).
- [x] **Track 1** risk engine — NDVI + weather + soil → composite explainable score + problem flags.
- [x] **Track 2** biological-product recommender — hard constraints + weighted transparent scorer + explanations.
- [x] **Track 3** outcome logging + learned-efficacy retrain (SQLite) with before/after lift.
- [x] Combined `/advisory` flow (risk → recommend → multilingual advisory, Gemini-ready).
- [x] Self-contained **web dashboard** (`/ui/`): Leaflet map, risk gauge, NDVI chart, rec cards, retrain lift table.
- [x] **Test suite** — 14 pytest tests (catalog, all 3 tracks, API, validation), all passing, warning-clean.
- [x] One-command launcher (`run.bat`) + `seed_demo.py` end-to-end walkthrough.

- [x] **Disease-image detection** (`/scan`) — reuses trained ResNet50 (15 classes), maps disease → recommender problems → biological products; leaf-scan card in the dashboard. Fail-safe/optional.

- [x] **Live Sentinel-2 NDVI via Google Earth Engine** — real NDVI/NDMI time series in `/risk`, plus a **satellite NDVI tile overlay** on the dashboard map (`/ndvi/tile`). Auth via gcloud token (org policy blocks OAuth + SA keys). Project `hunfrey-d840c`. Verified: 16 real scenes.

- [x] **Grad-CAM heatmap** on the leaf scan (`/scan` returns a base64 overlay showing where the CNN focused) — self-contained jet colormap, fail-safe.
- [x] **NDVI + NDMI dual-line** chart over a 180-day cycle with real dates (29 scenes for the demo field).
- [x] **Gemini multilingual advisory** (modern `google-genai` SDK, grounded prompt, template fallback) — live when `GEMINI_API_KEY` is set.

- [x] **EfficientNet-B4 disease model** — trained by us (timm) on full PlantVillage (**38 classes, 99% val accuracy**, up from ResNet50's 15 classes/90%). Pluggable backend (`DISEASE_MODEL`), Grad-CAM works on it, ResNet50 fallback retained. Training script: `ml/train_efficientnet_b4.py`.

### 🔜 REMAINING (deepen toward final)
- [ ] Orientation-day: swap mock adapters for the Syngenta CE Hub API + Biologicals dataset.
- [ ] Live **Gemini** multilingual advisory (set `GEMINI_API_KEY`).
- [ ] Load real **Soil Health Card** data + Indian district/season presets.
- [ ] ML **learning-to-rank** upgrade for the recommender (sklearn) + SHAP panel.
- [ ] Wire into existing **Next.js** client and **Expo** mobile for field-agent logging (optional; static UI already covers demo).
- [ ] **Orientation-day**: replace mock adapters with Syngenta CE Hub API + Biologicals dataset.

_This plan is living; update as Syngenta data and mentor feedback arrive._
