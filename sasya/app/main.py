"""
Sasya (सस्य) — unified FastAPI backend for HACK CORE 2026.
Built by Aditya Pandey — https://github.com/Aditya060806/Sasya

Endpoints map 1:1 to the three tracks plus a combined flow:
  Track 1  POST /risk          -> risk intelligence (NDVI + weather + soil)
  Track 2  POST /recommend     -> biological product recommendations
  Track 3  POST /outcomes      -> log a field outcome
           GET  /outcomes       -> list outcomes
           POST /retrain        -> update learned efficacy + show lift
  Combined POST /advisory      -> risk -> recommend -> multilingual advisory (the full loop)
"""

from __future__ import annotations

import os
from typing import List, Optional

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import advisory, catalog, chat as chat_mod, disease_cv, economics, learning, recommender, risk

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")


@asynccontextmanager
async def lifespan(app: FastAPI):
    learning.init_db()
    yield


app = FastAPI(
    title="Sasya API",
    description="Sasya (सस्य) — HACK CORE 2026: Risk Intelligence, Biological Product Recommendation, and Continuous Learning for Indian agriculture.",
    version="1.0.0",
    lifespan=lifespan,
)

# The dashboard is served same-origin from /ui, so it needs no CORS at all. We allow
# any origin for read-only API use by external tools, but with credentials DISABLED —
# "*" origins + credentials is an unsafe combination (it would let any site make
# authenticated calls). This API is stateless and uses no cookies/auth, so this is safe.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# --------------------------- Schemas ---------------------------

class RiskRequest(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    crop: str
    region: str = "default"
    date: Optional[str] = None


class RecommendRequest(BaseModel):
    crop: str
    detected_problems: List[str] = []
    temperature: float = 25.0
    humidity: float = 65.0
    ph: float = 6.8
    region: str = "default"
    texture: Optional[str] = None
    growth_stage: Optional[str] = None
    top_k: int = 5


class OutcomeRequest(BaseModel):
    field_id: str
    product_id: str
    success_rating: float = Field(..., ge=0, le=1)
    crop: str = ""
    region: str = "default"
    season: str = ""
    problem_targeted: str = ""
    yield_delta_pct: Optional[float] = None
    notes: str = ""


class AdvisoryRequest(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    crop: str
    region: str = "default"
    growth_stage: Optional[str] = None
    language: str = "en"
    date: Optional[str] = None


class EconomicsRequest(BaseModel):
    crop: str
    area_ha: float = Field(1.0, gt=0, le=100000)
    risk_score: float = Field(30.0, ge=0, le=100)
    biological_efficacy: float = Field(0.7, ge=0, le=1)
    biological_cost: float = Field(3000.0, ge=0)


class ChatRequest(BaseModel):
    message: str = Field(..., max_length=4000)
    session_id: Optional[str] = Field(None, max_length=64)
    language: str = "en"
    lat: Optional[float] = Field(None, ge=-90, le=90)
    lon: Optional[float] = Field(None, ge=-180, le=180)
    crop: str = ""
    region: str = "default"


# --------------------------- Routes ---------------------------

@app.get("/api")
def api_info():
    return {"service": "Sasya", "version": app.version,
            "tracks": ["risk", "recommend", "learning", "advisory"], "docs": "/docs"}


@app.get("/")
def root():
    """Serve the dashboard if present, else redirect to API docs."""
    index = os.path.join(WEB_DIR, "index.html")
    if os.path.exists(index):
        return RedirectResponse(url="/ui/")
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "products_loaded": len(catalog.get_products()),
        "ee_project_configured": bool(os.environ.get("EE_PROJECT")),
        "disease_cv_available": disease_cv.is_available(),
    }


@app.get("/catalog")
def get_catalog():
    """Expose the biological product catalog with current learned efficacy applied."""
    overrides = learning.latest_efficacy()
    return {"products": catalog.apply_efficacy_overrides(overrides),
            "problem_taxonomy": catalog.get_problem_taxonomy()}


@app.post("/risk")
def assess_risk(req: RiskRequest):
    """Track 1 — Risk Intelligence."""
    return risk.assess_risk(req.lat, req.lon, req.crop, req.region, req.date)


@app.get("/ndvi/tile")
def ndvi_tile(lat: float, lon: float, date: Optional[str] = None):
    """
    Return a Sentinel-2 NDVI XYZ tile-URL template for map overlay (Track 1 visual).
    Returns {available: false} when Earth Engine isn't configured/registered.
    """
    from . import adapters
    tile = adapters.get_ndvi_tile(lat, lon, date)
    if not tile:
        return {"available": False,
                "message": "NDVI tiles require Earth Engine (set EE_PROJECT/EE_AUTH and register the project)."}
    return {"available": True, **tile}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    """Track 2 — Biological Product Recommendation (uses learned efficacy)."""
    overrides = learning.latest_efficacy()
    return recommender.recommend(
        crop=req.crop,
        detected_problems=req.detected_problems,
        temperature=req.temperature,
        humidity=req.humidity,
        ph=req.ph,
        region=req.region,
        texture=req.texture,
        growth_stage=req.growth_stage,
        efficacy_overrides=overrides,
        top_k=req.top_k,
    )


@app.post("/outcomes")
def log_outcome(req: OutcomeRequest):
    """Track 3 — log a field outcome."""
    return learning.log_outcome(**req.model_dump())


@app.get("/outcomes")
def list_outcomes(product_id: Optional[str] = None):
    return {"outcomes": learning.get_outcomes(product_id)}


@app.post("/retrain")
def retrain():
    """Track 3 — recompute learned efficacy and report before/after lift."""
    return learning.retrain()


@app.post("/advisory")
def advisory_flow(req: AdvisoryRequest):
    """
    The full loop in one call: assess risk -> derive problems -> recommend biological
    products (with learned efficacy) -> generate a multilingual, farmer-friendly advisory.
    """
    r = risk.assess_risk(req.lat, req.lon, req.crop, req.region, req.date)
    signals = r["signals"]
    overrides = learning.latest_efficacy()
    recs = recommender.recommend(
        crop=req.crop,
        detected_problems=r["detected_problems"],
        temperature=signals["weather"].get("temperature", 25.0),
        humidity=signals["weather"].get("humidity", 65.0),
        ph=signals["soil"].get("ph") or 6.8,
        region=req.region,
        texture=signals["soil"].get("texture"),
        growth_stage=req.growth_stage,
        efficacy_overrides=overrides,
    )
    adv = advisory.build_advisory(r, recs, req.language)

    # PS-07: economics from the live risk + top recommendation's efficacy
    top = (recs.get("recommendations") or [{}])[0]
    econ = economics.estimate(
        crop=req.crop, area_ha=signals["soil"].get("area_ha", 1.0) or 1.0,
        risk_score=r["composite_risk_score"],
        biological_efficacy=top.get("efficacy_score", 0.7),
        biological_cost=float(top.get("application", {}).get("cost", 3000) or 3000),
    )
    return {"risk": r, "recommendations": recs, "advisory": adv, "economics": econ}


@app.post("/economics")
def economics_estimate(req: EconomicsRequest):
    """PS-07 — yield attribution + ROI estimate for a field."""
    return economics.estimate(
        crop=req.crop, area_ha=req.area_ha, risk_score=req.risk_score,
        biological_efficacy=req.biological_efficacy, biological_cost=req.biological_cost,
    )


@app.post("/chat")
def chat(req: ChatRequest):
    """PS-04 — grounded, multilingual conversational advisor (Gemini + rule-based fallback)."""
    return chat_mod.chat(
        message=req.message, session_id=req.session_id, language=req.language,
        lat=req.lat, lon=req.lon, crop=req.crop, region=req.region,
    )


@app.get("/scan/status")
def scan_status():
    """Cheap check: whether disease CV is enabled and which backend is active (no model load)."""
    return {"disease_cv_available": disease_cv.is_available(),
            "backend": disease_cv.active_backend()}


@app.get("/model/info")
def disease_model_info():
    """Details of the active disease-detection model backbone (resnet50 / efficientnet_b4)."""
    return disease_cv.model_info()


@app.post("/scan")
async def scan_leaf(
    file: UploadFile = File(...),
    crop: str = Form(""),
    region: str = Form("default"),
    ph: float = Form(6.8),
    temperature: float = Form(25.0),
    humidity: float = Form(65.0),
    growth_stage: str = Form("vegetative"),
    recommend_products: bool = Form(True),
    explain: bool = Form(True),
):
    """
    Track 1 (image path): classify a leaf photo -> disease -> risk problems, then
    optionally return biological-product recommendations that address the detected disease.
    Includes a Grad-CAM heatmap (explain=True) showing where the model focused.
    Gracefully reports if the CV model is not installed.
    """
    if not disease_cv.is_available():
        return {"available": False,
                "message": "Disease CV not enabled (install torch/torchvision and provide the model checkpoint)."}
    if not (file.content_type or "").startswith("image/"):
        return {"available": True, "error": "uploaded file must be an image"}

    # Bounded, chunked read so a huge upload cannot exhaust server memory.
    MAX_UPLOAD = 12 * 1024 * 1024  # 12 MB
    image_bytes = b""
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        image_bytes += chunk
        if len(image_bytes) > MAX_UPLOAD:
            return {"available": True, "error": "image too large (max 12 MB)"}
    if not image_bytes:
        return {"available": True, "error": "empty file"}

    try:
        result = disease_cv.predict(image_bytes, explain=explain)
    except Exception:  # never crash the API on a bad image/model issue (details logged server-side)
        import logging
        logging.getLogger("sasya.scan").exception("disease prediction failed")
        return {"available": True, "error": "could not process this image"}

    if recommend_products and result.get("detected_problems"):
        overrides = learning.latest_efficacy()
        result["recommendations"] = recommender.recommend(
            crop=(crop or result.get("crop_normalized") or result.get("crop", "")).lower(),
            detected_problems=result["detected_problems"],
            temperature=temperature, humidity=humidity, ph=ph,
            region=region, growth_stage=growth_stage,
            efficacy_overrides=overrides,
        )
    return result


# --------------------------- Static dashboard ---------------------------
# Mounted last so API routes take precedence. Serves the self-contained UI.
if os.path.isdir(WEB_DIR):
    app.mount("/ui", StaticFiles(directory=WEB_DIR, html=True), name="ui")
