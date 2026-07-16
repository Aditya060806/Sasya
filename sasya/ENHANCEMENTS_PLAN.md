# Sasya — Enhancement Batch Plan (NDMI · Grad-CAM · Gemini)

Goal: raise the demo's explainability and insight with three additions, each fail-safe
(never breaks the app if a dependency/key is missing) and each independently testable.

---

## Enhancement 1 — NDMI moisture line on the NDVI chart
**Why:** NDVI shows greenness; **NDMI** (moisture) reveals water stress *before* it hits
greenness. Two lines on one time-series chart = a richer "we can see the crop" story.

**Backend (`adapters.get_ndvi`)**
- Already computes NDMI per scene. Return the **full `ndmi_series`** aligned to `dates`
  (same length as `series`; use `None` for any missing value so points stay aligned).
- Mock path returns an `ndmi_series` too, so the chart works offline.

**Frontend (`web/app.js`)**
- Add a second Chart.js dataset (NDMI) on a secondary style (blue, dashed), sharing the
  same date x-axis. Chart.js skips `null` points cleanly.

**Test:** assert `get_ndvi` mock returns `ndmi_series` with same length as `series`.

**Risk:** none (additive). Cost: tiny.

---

## Enhancement 2 — Grad-CAM heatmap on leaf disease scan
**Why:** Explainability is an explicit judging criterion. A heatmap showing *where* the
CNN looked (the lesion) turns a black-box label into a trustworthy diagnosis.

**Backend (`app/disease_cv.py`)**
- Add `predict(..., explain=True)` → compute Grad-CAM on the ResNet50:
  1. Forward pass (grad enabled) → logits.
  2. Backprop the predicted-class score.
  3. Hook `model.layer4` for activations + gradients.
  4. `weights = grad.mean(H,W)`; `cam = relu(Σ weights·activations)`; normalize 0–1.
  5. Resize CAM → 224, apply a self-contained **jet colormap** (no matplotlib dep),
     blend over the original image, encode PNG → base64.
- Fail-safe: any error → return prediction without heatmap (never crash `/scan`).

**API (`app/main.py`)**
- `/scan` gains `explain: bool = Form(True)`; response includes `heatmap_base64` when available.

**Frontend**
- Scan result card shows the heatmap image beside the verdict.

**Test:** unit-test the jet colormap (pure fn) + shape/normalize of the CAM helper on a
tiny synthetic tensor (no 100MB model load in CI). Manual: verify `/scan` returns a base64 PNG.

**Risk:** torch already installed & model verified. Grad-CAM adds a backward pass (~ms). Cost: moderate.

---

## Enhancement 3 — Gemini multilingual farmer advisory
**Why:** Real farmers need advice in their language (Hindi/Punjabi/Tamil…), and using
Google's Gemini aligns with the sponsor. Grounded on our structured facts (no hallucination).

**Backend (`app/advisory.py`)**
- Already scaffolded. Upgrade to the current SDK/model:
  - Model configurable via `GEMINI_MODEL` (default `gemini-2.0-flash`).
  - Strong grounding prompt: "use ONLY these facts, don't invent products/numbers,"
    write in the requested language, keep it short & practical.
- Robust fallback chain: no key → template (English); Gemini error → template + note.
- Add `google-generativeai` to requirements (optional).

**Config**
- Free key from https://aistudio.google.com/app/apikey → `setx GEMINI_API_KEY "..."`.
- (Vertex path avoided: needs billing; AI Studio free tier is enough for the demo.)

**Test:** advisory returns `source="template"` and non-empty text when no key set (already
covered by `/advisory` test). With a key, `source` becomes the Gemini model id.

**Risk:** needs a key to go live; degrades gracefully without one. Cost: low.

---

## Sequencing
1. NDMI (fast, no deps) → 2. Grad-CAM (torch, testable now) → 3. Gemini (code + key instructions).
4. Update tests (NDMI series, colormap, CAM shape). 5. Run suite. 6. Live-verify NDMI + Grad-CAM.

## Definition of done
- `pytest` green (existing 17 + new).
- Live `/scan` returns a heatmap PNG; dashboard shows NDVI+NDMI dual-line chart with dates.
- Gemini works when `GEMINI_API_KEY` is set; clean template fallback otherwise.
- No regressions; every feature fail-safe.
