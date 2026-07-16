"""
Test suite for the Sasya backend.

Covers: catalog integrity, Track 1 risk logic, Track 2 recommender constraints and
learned-efficacy influence, Track 3 outcome logging + retrain lift, and the API layer
(all endpoints) via FastAPI TestClient. Uses an isolated temp DB so tests never touch
the demo database.
"""

import importlib
import os
import sys
import tempfile

import pytest

# Ensure package import works regardless of pytest invocation dir
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import catalog, recommender, risk  # noqa: E402


# --------------------------------------------------------------------------
# Isolated DB fixture: point learning at a temp file for every test module run
# --------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def isolated_db(monkeypatch):
    # Hermetic tests: strip external-service env vars so no test hits a live/slow API
    # (data.gov.in prices, Gemini, Earth Engine). Deterministic fallbacks are exercised.
    for var in ("DATAGOV_API_KEY", "GEMINI_API_KEY", "GEMINI_MODEL",
                "EE_PROJECT", "EE_AUTH", "EE_SERVICE_ACCOUNT_JSON"):
        monkeypatch.delenv(var, raising=False)
    # Reset cached adapter/init state so stripped env takes effect within the process.
    import app.adapters as adapters
    adapters._EE_STATE.update({"tried": False, "ok": False})
    adapters._PRICE_CACHE.clear()

    import app.learning as learning
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    monkeypatch.setattr(learning, "DB_PATH", tmp.name)
    learning.init_db()
    yield
    try:
        os.unlink(tmp.name)
    except OSError:
        pass


# --------------------------------------------------------------------------
# Catalog
# --------------------------------------------------------------------------
def test_catalog_loads_and_is_valid():
    products = catalog.get_products()
    assert len(products) >= 15
    taxonomy = set(catalog.get_problem_taxonomy())
    ids = set()
    for p in products:
        assert p.id and p.name and p.type in {"biostimulant", "biopesticide", "biofertilizer"}
        assert p.id not in ids, "duplicate product_id"
        ids.add(p.id)
        assert 0.0 <= p.efficacy_score <= 1.0
        # every target problem must be in the taxonomy
        for prob in p.target_problems:
            assert prob in taxonomy, f"{prob} not in taxonomy"


def test_efficacy_overrides_marks_source():
    over = {catalog.get_products()[0].id: 0.99}
    merged = catalog.apply_efficacy_overrides(over)
    learned = [p for p in merged if p.get("efficacy_source") == "learned"]
    assert len(learned) == 1
    assert learned[0]["efficacy_score"] == 0.99


# --------------------------------------------------------------------------
# Track 1 — Risk
# --------------------------------------------------------------------------
def test_risk_assessment_structure():
    r = risk.assess_risk(30.9, 75.85, "rice", "north")
    assert 0 <= r["composite_risk_score"] <= 100
    assert r["risk_band"] in {"LOW", "MODERATE", "HIGH"}
    assert set(["vegetation", "weather_disease", "soil"]).issubset(r["sub_scores"].keys())
    assert isinstance(r["detected_problems"], list)
    assert r["early_warnings"]


def test_risk_flags_are_in_taxonomy():
    taxonomy = set(catalog.get_problem_taxonomy())
    # sweep several locations to exercise different branches
    for lat in range(5, 35, 5):
        r = risk.assess_risk(float(lat), 77.0, "rice", "north")
        for prob in r["detected_problems"]:
            assert prob in taxonomy


# --------------------------------------------------------------------------
# Track 2 — Recommender
# --------------------------------------------------------------------------
def test_recommender_respects_problem_match():
    out = recommender.recommend(
        crop="rice", detected_problems=["fungal_blight"],
        temperature=24, humidity=85, ph=6.5, region="north", growth_stage="vegetative",
    )
    assert out["recommendations"], "should recommend for a known crop/problem"
    for rec in out["recommendations"]:
        assert "fungal_blight" in rec["addresses"]


def test_recommender_filters_unsuitable_crop():
    # a crop not in any product's suitable list should yield nothing when problems known
    out = recommender.recommend(
        crop="nonexistent_crop", detected_problems=["fungal_blight"],
        temperature=24, humidity=85, ph=6.5,
    )
    assert out["recommendations"] == []


def test_recommender_ph_constraint():
    # extreme pH should exclude products whose range doesn't cover it
    out = recommender.recommend(
        crop="rice", detected_problems=["nitrogen_deficiency"],
        temperature=25, humidity=60, ph=4.0,  # below most product minimums
    )
    for rec in out["recommendations"]:
        prod = catalog.get_product(rec["product_id"])
        assert prod["soil_conditions"]["ph_min"] <= 4.0


def test_learned_efficacy_changes_ranking():
    base = recommender.recommend(
        crop="rice", detected_problems=["fungal_blight"],
        temperature=24, humidity=85, ph=6.5, region="north",
    )
    # Boost a specific lower-ranked product massively; it should climb.
    target = base["recommendations"][-1]["product_id"]
    boosted = recommender.recommend(
        crop="rice", detected_problems=["fungal_blight"],
        temperature=24, humidity=85, ph=6.5, region="north",
        efficacy_overrides={target: 0.99},
    )
    boosted_score = next(r["score"] for r in boosted["recommendations"] if r["product_id"] == target)
    base_score = next(r["score"] for r in base["recommendations"] if r["product_id"] == target)
    assert boosted_score > base_score


# --------------------------------------------------------------------------
# Track 3 — Learning loop
# --------------------------------------------------------------------------
def test_outcome_logging_and_retrain_lift():
    import app.learning as learning
    pid = "BP-TRICHO-009"
    prior = catalog.get_product(pid)["efficacy_score"]
    for i in range(4):
        learning.log_outcome(field_id=f"F{i}", product_id=pid, success_rating=0.98,
                             crop="rice", region="north")
    result = learning.retrain()
    assert result["num_outcomes_used"] == 4
    learned = result["learned_efficacy"][pid]
    assert learned > prior, "positive outcomes should raise efficacy"
    # only products with outcomes appear in latest_efficacy overrides
    over = learning.latest_efficacy()
    assert set(over.keys()) == {pid}


def test_negative_outcomes_lower_efficacy():
    import app.learning as learning
    pid = "BF-AZOSPIR-002"
    prior = catalog.get_product(pid)["efficacy_score"]
    for i in range(4):
        learning.log_outcome(field_id=f"N{i}", product_id=pid, success_rating=0.1)
    learned = learning.compute_learned_efficacy()[pid]
    assert learned < prior


# --------------------------------------------------------------------------
# API layer
# --------------------------------------------------------------------------
@pytest.fixture
def client(monkeypatch):
    # rebuild app with isolated db already patched by isolated_db fixture
    from fastapi.testclient import TestClient
    import app.main as main
    return TestClient(main.app)


def test_api_health_and_catalog(client):
    assert client.get("/health").json()["products_loaded"] >= 15
    cat = client.get("/catalog").json()
    assert "products" in cat and "problem_taxonomy" in cat


def test_api_risk_recommend_advisory(client):
    r = client.post("/risk", json={"lat": 30.9, "lon": 75.85, "crop": "rice", "region": "north"})
    assert r.status_code == 200 and "composite_risk_score" in r.json()

    rec = client.post("/recommend", json={
        "crop": "rice", "detected_problems": ["fungal_blight"],
        "temperature": 24, "humidity": 85, "ph": 6.5, "region": "north", "growth_stage": "vegetative"})
    assert rec.status_code == 200 and rec.json()["recommendations"]

    adv = client.post("/advisory", json={
        "lat": 30.9, "lon": 75.85, "crop": "rice", "region": "north",
        "growth_stage": "vegetative", "language": "en"})
    body = adv.json()
    assert adv.status_code == 200
    assert "risk" in body and "recommendations" in body and "advisory" in body


def test_api_outcome_and_retrain(client):
    log = client.post("/outcomes", json={
        "field_id": "F1", "product_id": "BP-TRICHO-009", "success_rating": 0.95,
        "crop": "rice", "region": "north"})
    assert log.status_code == 200 and "outcome_id" in log.json()

    rt = client.post("/retrain").json()
    assert rt["num_outcomes_used"] >= 1
    assert any(c["product_id"] == "BP-TRICHO-009" for c in rt["changes"])


def test_api_validation_rejects_bad_input(client):
    # latitude out of range should be rejected by pydantic
    bad = client.post("/risk", json={"lat": 999, "lon": 0, "crop": "rice"})
    assert bad.status_code == 422
    # success_rating > 1 rejected
    bad2 = client.post("/outcomes", json={
        "field_id": "F", "product_id": "X", "success_rating": 5})
    assert bad2.status_code == 422


# --------------------------------------------------------------------------
# Disease CV (optional module) — mapping is pure/fast; model load not required
# --------------------------------------------------------------------------
def test_disease_to_problem_mapping():
    from app import disease_cv
    assert disease_cv.map_to_problems("Tomato_Late_blight") == ["fungal_blight"]
    assert disease_cv.map_to_problems("Tomato_Leaf_Mold") == ["leaf_mold"]
    assert disease_cv.map_to_problems("Pepper__bell___Bacterial_spot") == ["bacterial_spot"]
    assert disease_cv.map_to_problems("Tomato_healthy") == []
    # every mapped problem must exist in the recommender taxonomy
    taxonomy = set(catalog.get_problem_taxonomy())
    for label in ["Tomato_Late_blight", "Tomato_Spider_mites_Two_spotted_spider_mite",
                  "Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato_Septoria_leaf_spot"]:
        for prob in disease_cv.map_to_problems(label):
            assert prob in taxonomy


def test_scan_status_endpoint(client):
    body = client.get("/scan/status").json()
    assert "disease_cv_available" in body
    assert isinstance(body["disease_cv_available"], bool)


def test_api_economics(client):
    r = client.post("/economics", json={"crop": "rice", "area_ha": 2.0, "risk_score": 50,
                                         "biological_efficacy": 0.7})
    assert r.status_code == 200
    body = r.json()
    assert body["economics"]["roi_percent"] is not None
    assert body["yield"]["with_biological_t"] >= body["yield"]["without_biological_t"]


def test_api_chat(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r = client.post("/chat", json={"message": "fungal blight on rice", "crop": "rice"})
    assert r.status_code == 200
    body = r.json()
    assert body["reply"] and body["session_id"]


# --------------------------------------------------------------------------
# NDVI/NDMI adapter (mock path) + Grad-CAM colormap (pure functions)
# --------------------------------------------------------------------------
def test_ndvi_returns_aligned_ndmi_series():
    """NDMI series must align 1:1 with the NDVI series (works for both mock and live)."""
    from app import adapters
    r = adapters.get_ndvi(30.9, 75.85)
    assert "series" in r and "ndmi_series" in r
    assert len(r["ndmi_series"]) == len(r["series"]), "NDMI must align with NDVI series"
    for v in r["series"]:
        assert -1.0 <= v <= 1.0
    for v in r["ndmi_series"]:
        assert v is None or -1.0 <= v <= 1.0


def test_jet_colormap_shape_and_range():
    import numpy as np
    from app import disease_cv
    cam = np.linspace(0, 1, 16).reshape(4, 4)
    rgb = disease_cv._jet_colormap(cam)
    assert rgb.shape == (4, 4, 3)
    assert rgb.dtype == np.uint8
    assert rgb.min() >= 0 and rgb.max() <= 255


# --------------------------------------------------------------------------
# PS-07 — Economics (yield attribution + ROI)
# --------------------------------------------------------------------------
def test_economics_structure_and_roi_math():
    from app import economics
    e = economics.estimate("rice", area_ha=2.0, risk_score=40, biological_efficacy=0.7, biological_cost=3000)
    econ = e["economics"]
    # ROI must be internally consistent with net/cost
    assert econ["net_profit"] == econ["gross_revenue"] - econ["total_cost"]
    expected_roi = round(econ["net_profit"] / econ["total_cost"] * 100, 1)
    assert abs(econ["roi_percent"] - expected_roi) < 0.2
    assert e["yield"]["with_biological_t"] > e["yield"]["without_biological_t"]


def test_economics_risk_reduces_yield():
    from app import economics
    low = economics.estimate("rice", 1.0, risk_score=10, biological_efficacy=0.7)
    high = economics.estimate("rice", 1.0, risk_score=90, biological_efficacy=0.7)
    assert high["yield"]["without_biological_t"] < low["yield"]["without_biological_t"]


def test_economics_efficacy_raises_yield_and_attribution():
    from app import economics
    lo = economics.estimate("rice", 1.0, risk_score=50, biological_efficacy=0.1)
    hi = economics.estimate("rice", 1.0, risk_score=50, biological_efficacy=0.9)
    assert hi["yield"]["with_biological_t"] > lo["yield"]["with_biological_t"]
    assert hi["attribution"]["biological_gain_t"] > lo["attribution"]["biological_gain_t"]


def test_economics_unknown_crop_uses_default():
    from app import economics
    e = economics.estimate("nonexistent", 1.0)
    assert e["economics"]["gross_revenue"] > 0  # default figures applied


# --------------------------------------------------------------------------
# PS-04 — Chatbot
# --------------------------------------------------------------------------
def test_chat_rule_based_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from app import chat
    r = chat.chat("fungal blight on my rice", crop="rice")
    assert r["reply"] and r["session_id"]
    assert r["source"] == "rule-based"
    assert "trichoderma" in r["reply"].lower() or "biological" in r["reply"].lower()


def test_chat_session_memory(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from app import chat
    a = chat.chat("hello", crop="rice")
    b = chat.chat("what about cotton?", session_id=a["session_id"], crop="cotton")
    assert b["session_id"] == a["session_id"]
    assert b["turns"] >= 2


def test_scan_detectable_crops_have_recommendations():
    """The disease model covers tomato/potato/pepper; the catalog must be able to
    recommend biologicals for the diseases it detects (scan -> recommend must work)."""
    for crop in ("tomato", "potato", "pepper"):
        out = recommender.recommend(
            crop=crop, detected_problems=["fungal_blight"],
            temperature=24, humidity=85, ph=6.5, region="south", growth_stage="vegetative")
        assert out["recommendations"], f"no recommendation for {crop} fungal_blight"
