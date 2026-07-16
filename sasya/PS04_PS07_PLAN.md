# Sasya — PS-04 (Chatbot) & PS-07 (Yield/ROI) Implementation Plan

Goal: move PS-04 and PS-07 from 🟡/⚪ to 🟢 **fully built**, each grounded, tested, and
fail-safe (works with or without a Gemini key), and surfaced in the dashboard.

---

## PS-04 — Conversational farmer chatbot (`/chat`)

**Why:** farmers want a back-and-forth advisor in their language, not a one-shot advisory.

**Design**
- **Endpoint** `POST /chat` → `{ session_id, message, language, lat?, lon?, crop? }`.
- **Memory:** per-`session_id` conversation history (in-memory, capped to last ~10 turns).
  Deterministic session id returned so the UI can continue a thread.
- **Grounding (anti-hallucination):**
  - Always inject a compact **catalog summary** (product names/types/target problems).
  - If `lat/lon/crop` provided, run Track 1 + Track 2 and inject the **current field's risk +
    top recommendations** so answers are field-specific.
  - System prompt constrains the model to biologicals/agriculture and the injected facts.
- **Generation:** reuse the Gemini model-fallback chain (shared helper refactored out of
  `advisory.py`), multilingual via the same language map.
- **Fail-safe fallback (no key / quota):** a **rule-based responder** that keyword-matches the
  question against the catalog (crop, problem, product) and returns a grounded answer — so the
  chatbot is useful even offline. Source is labelled (`gemini-*` vs `rule-based`).
- **UI:** a floating chat widget on the dashboard (toggle button → panel with history + input +
  language). Sends `session_id`; renders replies.

**Tests:** `/chat` returns a reply + session_id; rule-based path works without a key; grounding
includes catalog terms; memory persists across two turns in a session.

---

## PS-07 — Yield attribution & ROI predictor (`/economics`)

**Why:** farmers/distributors need the money story — expected yield, profit, ROI, and how much
the biological contributes.

**Design (transparent agronomic model — honest, not a black box)**
- **Data** `data/economics.json`: per crop → `baseline_yield_t_ha`, `price_inr_per_ton`,
  `base_cost_inr_per_ha` (indicative public India figures; configurable / swappable for Syngenta data).
- **Model** (`economics.py`):
  1. **Attainable yield** = baseline × (1 − stress_factor), where stress_factor scales with the
     Track-1 risk score (higher risk ⇒ more yield lost, capped ~30%).
  2. **With-intervention yield** = attainable × (1 + biological_uplift), where uplift is derived
     from the recommended product's learned **efficacy** (bounded, e.g. 3–12%).
  3. **Economics:** gross = yield_with × area × price; costs = base_cost × area + biological_cost;
     net = gross − costs; **ROI% = net / costs × 100**; payback in months (heuristic by crop cycle).
  4. **Yield attribution:** split the uplift into *risk-mitigation* (recovering stress losses) and
     *biological contribution* (the product's efficacy), in tonnes and ₹.
- **Endpoint** `POST /economics` → full breakdown. Also **embedded into `/advisory`** using the
  live risk score + top recommendation's efficacy, so the loop shows the money impact.
- **UI:** an "Economics / ROI" card (yield with vs without, net profit, ROI%, attribution bars).
- **Honesty:** clearly labelled as an *estimate from indicative agronomic figures* — no fake ML claim.

**Tests:** ROI math correctness; higher risk ⇒ lower attainable yield; higher efficacy ⇒ higher
with-yield; attribution sums correctly; unknown crop → graceful default.

---

## Shared refactor
- Extract `advisory._gemini_generate(prompt, language) -> {text, source} | None` (model-fallback
  chain) and reuse in both advisory and chat. No behaviour change to `/advisory`.

## Sequence
1. Refactor Gemini helper. 2. `economics.py` + data + `/economics` + embed in `/advisory`.
3. `chat.py` + `/chat` (+ rule-based fallback). 4. Dashboard: ROI card + chat widget.
5. Tests (existing 19 stay green + new). 6. Live verify. 7. Update README PS table (PS-04/07 → 🟢).

## Definition of done
- `/chat` holds a grounded multilingual conversation (Gemini) and still answers without a key.
- `/economics` returns yield + ROI + attribution; embedded in `/advisory`.
- Dashboard shows chat + ROI. All tests pass. Every path fail-safe. README PS table updated.
