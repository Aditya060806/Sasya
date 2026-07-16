# Sasya (सस्य) — HACK CORE 2026 Backend

> *Sasya* is Sanskrit for "crop / that which is cultivated." Intelligent biologicals for every season.
>
> **Built by [Aditya Pandey](https://github.com/Aditya060806)** · Repo: https://github.com/Aditya060806/Sasya · HACK CORE 2026 (ANNAM.AI × Syngenta × Google)


Unified FastAPI backend implementing all three hackathon tracks in one coherent loop:

- **Track 1 — Risk Intelligence** (`/risk`): NDVI + weather + soil → explainable composite risk + detected problems.
- **Track 2 — Biological Product Recommendation** (`/recommend`): hybrid rule + weighted scorer over a biological product catalog, with per-recommendation explanations.
- **Track 3 — Outcome Tracking & Continuous Learning** (`/outcomes`, `/retrain`): log field outcomes → update learned efficacy → recommendations adapt.
- **Combined** (`/advisory`): risk → recommend → multilingual, farmer-friendly advisory (Gemini-ready).

> This is the first runnable vertical slice of the architecture in `../HACKCORE2026_PLAN.md`.
> It intentionally runs as a single service with **pluggable data adapters** so mock/public
> data can be swapped for the **Syngenta CE Hub API + Biologicals dataset** at orientation
> without touching business logic.

## Run

```bash
# Fastest: one command (creates venv, installs, launches)
run.bat                           # Windows

# Or manually:
cd sasya
python -m venv venv
venv\Scripts\activate             # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8080
```

Then open:
- **Landing page (animated overview):** http://localhost:8080/ui/
- **Interactive dashboard (the live tool):** http://localhost:8080/ui/app.html
- **Interactive API docs:** http://localhost:8080/docs

Other entry points:
```bash
python seed_demo.py               # end-to-end loop demo, no server needed
python -m pytest tests/ -q        # run the test suite (14 tests)
```

## Frontend
A self-contained frontend (no npm / build step, served statically by the API) with two pages:

- **Landing (`/ui/`)** - an animated overview built with a shadcn-inspired token system (semantic
  HSL variables, one emerald accent, single radius scale) and **GSAP + ScrollTrigger** scroll-telling:
  hero entrance, a sticky-stack "closed loop" section, staggered reveals, a Grad-CAM reveal, count-ups,
  a crop marquee, and a scroll-progress bar. Honours `prefers-reduced-motion`, has a light/dark toggle,
  and fails visible (if GSAP or the CDN never loads, all content still shows).
- **Dashboard (`/ui/app.html`)** - the live tool, fully wired to the backend.

The dashboard has:
- A **workflow stepper** that advances as the analysis runs.
- Interactive **Leaflet map** - click to place the field.
- **Track 1** risk gauge, sub-score bars, **NDVI trend chart**, early warnings, problem chips.
- **Track 1 leaf scan** — upload a leaf photo → **EfficientNet-B4 (38 classes, 99% val)** disease classification → **Grad-CAM heatmap** (shows where the model looked) → auto-recommends matching biologicals. Falls back to the ResNet50 (15 classes) if the B4 checkpoint is absent.
- **NDVI + NDMI dual-line chart** — greenness *and* moisture over a 180-day cycle with real dates.
- **Track 2** ranked biological-product cards with per-recommendation explanations + confidence.
- **Farmer advisory** — multilingual via Gemini when `GEMINI_API_KEY` is set (Hindi/Punjabi/Tamil/etc.).
- **Track 3** outcome-logging form + "Seed Demo Outcomes" + "Retrain & Show Lift" (before/after table).

The prototype runs with **only** `fastapi`, `uvicorn`, `pydantic`. Optional packages
(`requests`, `earthengine-api`, `google-generativeai`, `scikit-learn`, `shap`) unlock live
weather, real Sentinel-2 NDVI, Gemini advisory, and an ML learning-to-rank upgrade.

## Example calls

```bash
# Track 1
curl -X POST http://localhost:8080/risk -H "Content-Type: application/json" \
  -d '{"lat":30.9,"lon":75.85,"crop":"rice","region":"north"}'

# Track 2
curl -X POST http://localhost:8080/recommend -H "Content-Type: application/json" \
  -d '{"crop":"rice","detected_problems":["fungal_blight","nitrogen_deficiency"],"temperature":24,"humidity":85,"ph":6.5,"region":"north","growth_stage":"vegetative"}'

# Track 3 — log outcome then retrain
curl -X POST http://localhost:8080/outcomes -H "Content-Type: application/json" \
  -d '{"field_id":"F001","product_id":"BP-TRICHO-009","success_rating":0.95,"crop":"rice","region":"north"}'
curl -X POST http://localhost:8080/retrain

# Combined full loop (add language: hi/pa/ta/... for translated advisory with GEMINI_API_KEY)
curl -X POST http://localhost:8080/advisory -H "Content-Type: application/json" \
  -d '{"lat":30.9,"lon":75.85,"crop":"rice","region":"north","growth_stage":"vegetative","language":"en"}'
```

## Layout
```
sasya/
├── app/
│   ├── main.py         # FastAPI app + routes (all 3 tracks + combined)
│   ├── risk.py         # Track 1 — composite risk scoring
│   ├── recommender.py  # Track 2 — biological product engine
│   ├── learning.py     # Track 3 — outcome logging + efficacy retrain (SQLite)
│   ├── advisory.py     # Gemini + multilingual advisory (fallback template)
│   ├── disease_cv.py   # optional ResNet50 leaf-disease detection (/scan)
│   ├── catalog.py      # product catalog access + efficacy overrides
│   └── adapters.py     # weather / soil / NDVI adapters (mock + live)
├── data/
│   └── catalog/biological_products.json   # public-data v1 catalog (swap w/ Syngenta)
├── seed_demo.py        # end-to-end loop demonstration
└── requirements.txt
```

## Live Sentinel-2 NDVI (Google Earth Engine) — ENABLED
`run.bat` sets `EE_PROJECT=hunfrey-d840c` and `EE_AUTH=gcloud`, so live NDVI works out of
the box on this machine (it reuses the local `gcloud auth login`). Verify with:

```powershell
$env:EE_PROJECT = "hunfrey-d840c"
$env:EE_AUTH = "gcloud"
python verify_ee.py      # -> "NDVI source : gee-sentinel2 ... [OK] LIVE"
```

When live, `/risk` and the dashboard NDVI chart show `"source": "gee-sentinel2"` with a real
recent NDVI/NDMI time series for the clicked field, and the map shows a **Sentinel-2 NDVI
tile overlay** (red = stressed → green = healthy). If EE is unavailable, offline, or a field
has no cloud-free scenes, everything transparently falls back to mock (never crashes).

**Auth precedence** (in `adapters._ee_init`):
1. `EE_SERVICE_ACCOUNT_JSON` — service-account key (best for servers/CI).
2. `EE_AUTH=gcloud` — reuses `gcloud auth login` (used here; bypasses org OAuth blocks).
3. standard `earthengine authenticate` credentials.

> Note: this account's org policy blocks interactive Earth Engine OAuth and service-account
> key creation, so the gcloud-token path (#2) is the working method. Tokens are short-lived;
> if the server runs >1h, restart it (or set up a service account where permitted).

## Disease model backends (EfficientNet-B4 / ResNet50)
The leaf scan uses a **pluggable backend** auto-selected at runtime:
- **`efficientnet_b4`** (preferred) — timm EfficientNet-B4 trained by us on PlantVillage
  (**38 classes, 99% validation accuracy**), checkpoint `models/efficientnet_b4_plantvillage.pth`.
- **`resnet50`** (fallback) — original crop_disease_v3 (15 classes), used if the B4 checkpoint is missing.

Force a backend with `set DISEASE_MODEL=resnet50` (or `efficientnet_b4`). Check the active
model at `GET /model/info`. To (re)train the B4 model:
```powershell
pip install timm datasets
python ml/train_efficientnet_b4.py --epochs 3 --img 256 --batch 16
```
The trained checkpoint (~68 MB) is git-ignored; keep it in `models/` on the demo machine.

## Enabling Gemini multilingual advisory
The farmer advisory works in English by default (grounded template). To get LLM-written,
translated advice (Hindi/Punjabi/Tamil/Telugu/Bengali/Marathi):

```powershell
# Get a key at https://aistudio.google.com/app/apikey, then set it BEFORE launching:
$env:GEMINI_API_KEY="your-key"     # this session
.\run.bat
# or persist across terminals:  setx GEMINI_API_KEY "your-key"  (then reopen)
```
Then pick a language in the dashboard and analyze a field — the advisory is generated by
Gemini, grounded strictly on the app's risk/recommendation facts (no hallucination).

**Model fallback:** the app tries `gemini-flash-latest` → `gemini-2.0-flash` →
`gemini-2.0-flash-lite` → `gemini-1.5-flash`, using the first with available quota. This
matters because some projects (e.g. under a Google **organization**) have the free-tier
quota for `gemini-2.0-flash` set to **0** (HTTP 429 `limit: 0`); the app routes around it
automatically. Override the first choice with `GEMINI_MODEL`. Verified working live in Hindi
and Punjabi via `gemini-flash-latest`. If all models are quota-blocked, it degrades to the
grounded English template — the demo never breaks.

## Swapping in Syngenta data (orientation day)
1. Implement `data/adapters` equivalents pointing at the CE Hub API (`/crop-data`, `/env-index`).
2. Map Syngenta product-efficacy fields into `biological_products.json` schema.
3. Re-run `/retrain` on real outcomes; validate with mentors.
