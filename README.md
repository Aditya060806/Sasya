<div align="center">

<img src="assets/sasya-logo.png" alt="Sasya logo" width="180" />

# Sasya · सस्य

### AI for Biological Crop Protection
*See risk early · choose the right biological · get smarter every season*

**Built by [Aditya Pandey](https://github.com/Aditya060806)** · [github.com/Aditya060806/Sasya](https://github.com/Aditya060806/Sasya)
For **HACK CORE 2026** — ANNAM.AI (IIT Ropar) × Syngenta Biologicals × Google

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-1.0-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/EfficientNet--B4-EE4C2C?logo=pytorch&logoColor=white)
![Earth Engine](https://img.shields.io/badge/Sentinel--2-Earth_Engine-4285F4?logo=googleearth&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-Multilingual-8E75B2?logo=google&logoColor=white)
![Accuracy](https://img.shields.io/badge/Disease_model-99.0%25_val-brightgreen)
![Tests](https://img.shields.io/badge/tests-19%2F19-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue)

</div>

---

## 📖 Contents
[Problem](#-the-problem) · [What Sasya does](#-what-sasya-does) · [Architecture](#-system-architecture) · [Learning loop](#-the-closed-learning-loop) · [Disease detection](#-disease-detection-in-action) · [Models & performance](#-models--performance) · [Dashboard](#-dashboard) · [Problem statements](#-problem-statement-coverage) · [How it works](#-how-each-track-works) · [Quick start](#-quick-start) · [API](#-api-reference) · [Stack](#-tech-stack--data-sources) · [Structure](#-project-structure) · [Testing](#-testing--quality) · [Roadmap](#-roadmap)

---

## 🎯 The problem

Biological products (biostimulants, biopesticides, biofertilizers) are effective and
sustainable — yet **under-adopted in India** because farmers face uncertainty about
*what to apply, when, and whether it worked*. Generic crop-recommendation apps don't
answer this. **Sasya** closes the gap with an explainable, self-improving advisory built
specifically for biologicals and the Indian farming ecosystem.

## ✨ What Sasya does

One coherent system running the full **Visualise → Recommend → Track → Improve** loop:

| | Capability | What it delivers |
|---|-----------|------------------|
| 🛰️ | **Risk Intelligence** | Live **Sentinel-2 NDVI + NDMI** (Google Earth Engine) + weather + soil → explainable composite risk, early-warning alerts, satellite map overlay |
| 🧪 | **Biological Product Advisor** | Matches biologicals to crop/soil/climate/detected-problems → *what to apply, when, why* — with confidence + reasoning |
| 🔁 | **Continuous Learning** | Farmers log field outcomes → per-product efficacy retrains → recommendations improve every season |
| 🔬 | **Disease Vision + XAI** | **EfficientNet-B4** leaf scan (38 classes, **99.0% val**) with **Grad-CAM** heatmaps showing *where* the model looked |
| 🗣️ | **Multilingual Advisory** | **Gemini**-generated, grounded farmer advice in Hindi, Punjabi, Tamil, and more |

Every recommendation is **explainable and grounded** — transparent feature contributions,
Grad-CAM visuals, and LLM rationale constrained strictly to the app's own facts (no hallucination).

---

## 🏗️ System architecture

```mermaid
flowchart TB
    subgraph UI["Dashboard — Leaflet + Chart.js, served by FastAPI"]
        MAP[Field map + NDVI overlay]
        SCAN[Leaf scan]
        FORM[Outcome logging]
    end
    subgraph API["Sasya FastAPI backend"]
        RISK["risk.py · Track 1<br/>composite risk"]
        REC["recommender.py · Track 2<br/>biological engine"]
        LEARN["learning.py · Track 3<br/>outcome log + retrain"]
        CV["disease_cv.py<br/>EfficientNet-B4 + Grad-CAM"]
        ADV["advisory.py<br/>Gemini multilingual"]
    end
    subgraph DATA["Pluggable data adapters"]
        GEE[Sentinel-2 / Earth Engine]
        WX[Weather API]
        SOIL[Soil profile]
        CAT[(Biological catalog)]
        DB[(Outcomes DB)]
    end
    UI --> API
    RISK --> GEE & WX & SOIL
    REC --> CAT
    LEARN --> DB
    CV --> SCAN
    RISK -->|detected problems| REC
    REC -->|recommendations| ADV
    LEARN -->|learned efficacy| REC
```

> Every external source sits behind a **pluggable adapter**, so mock/public data swaps for the
> **Syngenta CE Hub API + Biologicals dataset** with no business-logic change. Every feature is
> **fail-safe** — a missing model, API key, or cloud-free scene degrades gracefully, never crashes.

---

## 🔁 The closed learning loop

```mermaid
sequenceDiagram
    participant F as Farmer / Field agent
    participant S as Sasya
    participant M as Learning engine
    F->>S: Field location + crop + (leaf photo)
    S->>S: 1 · VISUALISE — NDVI/NDMI + weather + soil → risk + problems
    S->>F: 2 · RECOMMEND — ranked biologicals (what / when / why) + advisory
    F->>S: 3 · TRACK — logs outcome (worked? yield Δ?)
    S->>M: aggregate outcomes → update product efficacy
    M->>S: 4 · IMPROVE — retrained efficacy feeds the next recommendation
    Note over S,M: Recommendations sharpen every season
```

Logging outcomes then clicking **Retrain** visibly re-ranks products in real time — proving
the "improves every season" promise live, not as a slide.

---

## 🔬 Disease detection in action

Upload a leaf photo → **EfficientNet-B4** classifies the disease (38 classes) → **Grad-CAM**
highlights the exact lesion the model used to decide → the detected problem is mapped to the
recommender, which returns the matching biological product.

<div align="center">
<table>
<tr>
<td align="center" valign="top"><img src="assets/leaf-diseased-1.png" width="330" /><br/><sub>Necrotic spots &amp; holes — fungal damage</sub></td>
<td align="center" valign="top"><img src="assets/leaf-diseased-2.png" width="200" /><br/><sub>Heavy dark spotting — advanced infection</sub></td>
</tr>
</table>
<sub>Example diseased-leaf inputs the model classifies and explains with Grad-CAM.</sub>
</div>

**Scan → recommend pipeline:** `leaf image → disease + confidence → Grad-CAM overlay →
problem flag (e.g. Late blight ⇒ fungal_blight) → matching biopesticide (e.g. Trichoderma / Bacillus subtilis)`.
If PyTorch or the checkpoint is unavailable, the scan cleanly reports "not enabled" — the rest of the app keeps working.

---

## 📊 Models & performance

### Disease detection — the headline upgrade
Sasya trains **its own PyTorch EfficientNet-B4** (via `timm`) on the full PlantVillage corpus —
so weights are ours, Grad-CAM stays native, and no TensorFlow is required.

| Metric | Previous (ResNet50) | **Sasya (EfficientNet-B4)** | Δ |
|--------|--------------------:|----------------------------:|---|
| Validation accuracy | 90.1% | **99.0%** | **+8.9 pts** |
| Disease classes | 15 | **38** | +23 |
| Crops covered | 3 | **14** | +11 |
| Training images | ~14k | **43,503** | 3× |
| Explainability | Grad-CAM | **Grad-CAM** (generalized to B4) | ✓ |
| Fallback | — | ResNet50 → mock (auto) | ✓ |

```mermaid
xychart-beta
    title "Validation accuracy (%)"
    x-axis ["ResNet50 (old)", "EffNet-B4 e1 (head)", "EffNet-B4 e2 (shipped)"]
    y-axis "Accuracy %" 85 --> 100
    bar [90.1, 92.5, 99.0]
```

**Backbone choice (evaluated during research):**

| Backbone | Val acc | Params | Note | Verdict |
|----------|--------:|-------:|------|---------|
| **EfficientNet-B4 (ours)** | **99.0%** | 19M | PyTorch-native, our weights, Grad-CAM | ✅ Shipped |
| ViT | lab-high | 86M+ | heavier, larger footprint | ➖ |
| MobileNetV2 | production | 3.5M | ideal for edge/mobile | 🔜 mobile |
| ResNet50 | 90.1% | 25M | prior model | ✅ fallback |

> **Honesty note:** 99.0% is on a 2,000-image held-out PlantVillage split (curated, lab-style
> leaves). Real field images (occlusion, mixed light) are harder — Sasya pairs every prediction
> with a confidence score and Grad-CAM so a human can verify the call.

### Measured latency (NVIDIA RTX 4050, real timings)
| Operation | Latency | How measured |
|-----------|--------:|--------------|
| Biological recommendation (`/recommend`) | **0.05 ms** | avg of 200 in-process calls |
| Leaf scan — inference (`/scan`) | **17.8 ms** | avg of 20 GPU inferences |
| Leaf scan + Grad-CAM | **81.8 ms** | avg of 20 (adds one backward pass) |
| Live Sentinel-2 NDVI query | ~2–5 s | network + GEE server-side compute |

### Live remote sensing
| Signal | Source | Detail |
|--------|--------|--------|
| **NDVI** (greenness) | Sentinel-2 L2A · GEE | 10 m, 180-day window, ~29 cloud-free scenes for the demo field |
| **NDMI** (moisture) | Sentinel-2 L2A · GEE | flags water stress *before* greenness drops |
| Cloud filter | `CLOUDY_PIXEL_PERCENTAGE < 40` | balances scene count vs. noise |
| Baseline | trailing recent mean | so a real dip registers as stress |

---

## 📊 Dashboard

A self-contained web UI (no npm / build step) served at `/ui/` — live map, charts, scan, and the learning panel in one screen:

- 🗺️ Interactive **field map** with a live Sentinel-2 **NDVI overlay** + legend
- 📈 **NDVI + NDMI dual-line** chart over the 180-day crop cycle (real dates)
- 🎚️ **Risk gauge** + sub-score bars + early-warning cards + detected-problem chips
- 🧪 **Recommendation cards** — biologicals with reasons, confidence, timing
- 🔬 **Leaf scan** with **Grad-CAM** heatmap
- 🗣️ **Farmer advisory** — multilingual, grounded
- 🔁 **Learning panel** — log outcomes, **Retrain & show lift**

---

## 🎯 Problem-statement coverage

Primary target **PS-03 (CropFit advisor)**, delivered inside a closed loop that also solves several others:

| PS | Statement | Status | Delivered by |
|----|-----------|:------:|--------------|
| **PS-03** | Personalised biological product advisor (CropFit) | 🟢 **Primary** | `recommender.py` |
| **PS-02** | Climate stress early warning | 🟢 Core | `risk.py` (NDVI+NDMI+weather+soil) |
| **PS-05** | Field outcome logging (Season Journal) | 🟢 Built | `learning.py` + dashboard |
| **PS-06** | Biological efficacy benchmark | 🟢 Built | learned-efficacy engine + retrain |
| **PS-01** | Application timing & readiness | 🟢 Covered | growth-stage timing + risk band |
| **PS-04** | Multilingual conversational chatbot | 🟡 Partial | Gemini advisory (grounded, one-shot) |
| **PS-07** | Yield attribution & ROI | ⚪ Roadmap | — |

Most teams build a single point solution; Sasya is the one where early-warning (PS-02)
*triggers* a personalised advisory (PS-03), farmers log outcomes (PS-05), and those outcomes
*retrain* efficacy (PS-06) — a genuine closed loop.

---

## ⚙️ How each track works

**Track 1 · Risk Intelligence (`/risk`)** — GEE pulls a 180-day Sentinel-2 series → NDVI + NDMI
with a trailing baseline; weather heuristics flag disease-conducive conditions; soil flags
nutrient deficiencies → weighted composite score (0–100) + band + detected problems (feed Track 2).

**Track 2 · Biological Advisor (`/recommend`)** — hard filter on crop/soil/climate/region, then a
transparent scorer `0.45·problem-match + 0.30·efficacy + 0.15·timing + 0.10·region-fit`, a
growth-stage timing model, and per-recommendation feature contributions + plain-language reasons.

**Track 3 · Continuous Learning (`/outcomes`, `/retrain`)** — log `(field, product, crop, rating,
yield Δ)` to SQLite → Bayesian blend of prior + observed → learned efficacy → `/retrain` reports
before/after lift → efficacy flows back into Track 2.

**Cross-cutting** — `/scan` (leaf → disease → Grad-CAM → matching biological) and `/advisory`
(the whole loop in one call, returned as a grounded multilingual farmer advisory).

---

## 🚀 Quick start

```powershell
cd sasya
run.bat            # installs deps, presets Earth Engine, launches the server
```
Open **http://localhost:8080/ui/** (dashboard) · **/docs** (interactive API).

Optional live features (auto-detected, fail-safe):
```powershell
$env:GEMINI_API_KEY="AIza..."   # multilingual advisory — https://aistudio.google.com/app/apikey
.\run.bat                        # live Sentinel-2 NDVI uses the local gcloud login (preset in run.bat)
```
Full-loop demo, no server: `python seed_demo.py` · Tests: `python -m pytest tests/ -q`

---

## 🔌 API reference

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET`  | `/` → `/ui/` | Dashboard |
| `GET`  | `/health` | Status + which features are live |
| `GET`  | `/catalog` | Biological product catalog (with learned efficacy) |
| `POST` | `/risk` | **Track 1** — risk intelligence |
| `GET`  | `/ndvi/tile` | Sentinel-2 NDVI map-tile URL |
| `POST` | `/recommend` | **Track 2** — biological recommendations |
| `POST` | `/scan` | Leaf disease scan (EfficientNet-B4) + Grad-CAM + recommendations |
| `GET`  | `/scan/status`, `/model/info` | Active disease-model backend |
| `POST`/`GET` | `/outcomes` | **Track 3** — log / list field outcomes |
| `POST` | `/retrain` | **Track 3** — retrain efficacy + before/after lift |
| `POST` | `/advisory` | **Combined** — risk → recommend → multilingual advisory |

---

## 🧰 Tech stack & data sources

**Stack:** Python 3.11 · FastAPI · Pydantic · PyTorch + `timm` (EfficientNet-B4) ·
Google Earth Engine (Sentinel-2 L2A) · Google Gemini (`google-genai`) · SQLite · Leaflet + Chart.js · Uvicorn.

**Data:** Sentinel-2 imagery (GEE) · Open-Meteo weather · Soil-Health-Card-style profiles ·
PlantVillage (38-class disease training) · curated biological-product catalog — all behind adapters,
swappable for the **Syngenta CE Hub API + Biologicals dataset**.

---

## 📁 Project structure

```
Sasya/
├── sasya/                     # ⭐ The Sasya platform
│   ├── app/
│   │   ├── main.py            # FastAPI app + all routes
│   │   ├── risk.py            # Track 1 — composite risk scoring
│   │   ├── recommender.py     # Track 2 — biological product engine
│   │   ├── learning.py        # Track 3 — outcome logging + efficacy retrain
│   │   ├── disease_cv.py      # EfficientNet-B4 / ResNet50 backend + Grad-CAM
│   │   ├── advisory.py        # Gemini multilingual advisory
│   │   ├── adapters.py        # weather / soil / NDVI (GEE) adapters
│   │   └── catalog.py         # catalog access + efficacy overrides
│   ├── web/                   # dashboard (index.html, app.js, styles.css)
│   ├── ml/train_efficientnet_b4.py   # PlantVillage training pipeline
│   ├── data/catalog/          # biological_products.json
│   ├── tests/test_sasya.py    # 19 tests
│   └── run.bat · seed_demo.py · verify_ee.py · requirements.txt
├── assets/                    # logo + diseased-leaf images (used by this README)
├── HACKCORE2026_PLAN.md       # master winning plan
└── LICENSE · README.md
```

---

## ✅ Testing & quality

**19 automated tests** (`pytest`) cover catalog integrity, all three tracks, recommender
constraints, learned-efficacy ranking, disease→problem mapping, Grad-CAM colormap, NDVI/NDMI
alignment, and every API endpoint incl. input validation — **all passing, warning-clean**. Every
optional feature (GEE, Gemini, PyTorch) is fail-safe and degrades to a working default.

```bash
cd sasya && python -m pytest tests/ -q      # 19 passed
```

---

## 🗺️ Roadmap
- **PS-04** — advisory → true conversational chatbot (`/chat`, grounded, with memory)
- **PS-07** — yield attribution + ROI predictor
- Mobile (MobileNetV2) offline leaf scan for low-connectivity fields
- Orientation-day: swap adapters for the **Syngenta CE Hub API + Biologicals dataset**

---

<div align="center">

Built by **[Aditya Pandey](https://github.com/Aditya060806)** for **HACK CORE 2026** · Licensed **MIT**

**🌾 सस्य — intelligent biologicals for every season.**

</div>
