"""
PS-04 — Conversational farmer chatbot.

A grounded, multilingual, back-and-forth advisor. It injects a compact catalog summary
(and, if a field location is given, the live risk + recommendations) so answers stay
factual. Generation uses the shared Gemini helper; if no key/quota, a rule-based responder
keyword-matches the catalog so the chatbot is still useful offline.

Session memory is in-memory (last N turns per session_id) — fine for a demo; swap for a
store in production.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from typing import Any, Dict, List, Optional

from . import advisory, catalog

_MAX_TURNS = 10
_SESSIONS: Dict[str, List[Dict[str, str]]] = defaultdict(list)


def _catalog_summary(limit: int = 16) -> str:
    lines = []
    for p in catalog.get_products()[:limit]:
        lines.append(f"- {p.name} ({p.type}): targets {', '.join(p.target_problems)}; "
                     f"crops {', '.join(p.suitable_crops[:6])}")
    return "\n".join(lines)


def _field_context(lat, lon, crop, region) -> Optional[str]:
    if lat is None or lon is None or not crop:
        return None
    try:
        from . import risk, recommender, learning
        r = risk.assess_risk(float(lat), float(lon), crop, region or "default")
        s = r["signals"]
        recs = recommender.recommend(
            crop=crop, detected_problems=r["detected_problems"],
            temperature=s["weather"].get("temperature", 25),
            humidity=s["weather"].get("humidity", 65), ph=s["soil"].get("ph") or 6.8,
            region=region or "default", texture=s["soil"].get("texture"),
            efficacy_overrides=learning.latest_efficacy(), top_k=3)
        top = "; ".join(f"{x['name']} (for {', '.join(x['addresses'])})"
                        for x in recs["recommendations"])
        return (f"Field {crop} risk {r['risk_band']} ({r['composite_risk_score']}/100); "
                f"detected: {', '.join(r['detected_problems']) or 'none'}; "
                f"top biologicals: {top or 'none matched'}.")
    except Exception:
        return None


def _rule_based_reply(message: str, crop: str) -> str:
    """Offline fallback: match the question to catalog problems/products."""
    msg = message.lower()
    taxonomy = catalog.get_problem_taxonomy()
    hit = next((t for t in taxonomy if t.replace("_", " ") in msg or t in msg), None)
    products = catalog.get_products()
    if hit:
        matches = [p for p in products if hit in p.target_problems
                   and (not crop or crop.lower() in [c.lower() for c in p.suitable_crops])]
        if matches:
            m = matches[0]
            app = m.get("application", {})
            return (f"For {hit.replace('_',' ')}, consider {m.name} ({m.type}) — "
                    f"apply at {app.get('timing','the right stage')} via {app.get('method','')} "
                    f"({app.get('dose','')}). (Offline mode: set GEMINI_API_KEY for a fuller chat.)")
    # crop mention
    if crop:
        cm = [p.name for p in products if crop.lower() in [c.lower() for c in p.suitable_crops]][:3]
        if cm:
            return (f"For {crop}, commonly suitable biologicals include: {', '.join(cm)}. "
                    f"Ask about a specific problem (e.g. 'fungal blight') for a targeted suggestion.")
    return ("I can advise on biological products for crop stress, diseases, pests, and soil "
            "nutrition. Tell me your crop and the problem you're seeing. "
            "(Offline mode: set GEMINI_API_KEY for a fuller conversation.)")


_MAX_SESSIONS = 500
_MAX_MESSAGE_CHARS = 2000


def chat(message: str, session_id: Optional[str] = None, language: str = "en",
         lat: Optional[float] = None, lon: Optional[float] = None,
         crop: str = "", region: str = "default") -> Dict[str, Any]:
    # Bound message length (keeps prompts/costs sane and blocks oversized payloads).
    message = (message or "")[:_MAX_MESSAGE_CHARS]
    sid = (session_id or uuid.uuid4().hex[:12])[:64]
    # Bound the number of in-memory sessions so arbitrary session_ids can't grow memory
    # without limit (evict the oldest, insertion-ordered).
    if sid not in _SESSIONS and len(_SESSIONS) >= _MAX_SESSIONS:
        _SESSIONS.pop(next(iter(_SESSIONS)), None)
    history = _SESSIONS[sid]
    history.append({"role": "user", "text": message})

    field = _field_context(lat, lon, crop, region)

    result = None
    if message.strip():
        convo = "\n".join(f"{h['role'].upper()}: {h['text']}" for h in history[-_MAX_TURNS:])
        prompt = (
            "You are Sasya, a friendly agronomy advisor for Indian farmers specializing in "
            "biological products (biostimulants, biopesticides, biofertilizers). Answer the "
            "farmer's latest message conversationally and practically (<=120 words). Use ONLY "
            "the facts below and general agronomy best-practice; do NOT invent product names, "
            "numbers, or claims. If unsure, ask a clarifying question.\n\n"
            f"Reply in {advisory.lang_name(language)}.\n\n"
            f"AVAILABLE BIOLOGICAL PRODUCTS:\n{_catalog_summary()}\n\n"
            + (f"CURRENT FIELD:\n{field}\n\n" if field else "")
            + f"CONVERSATION SO FAR:\n{convo}\n\nSasya's reply:"
        )
        result = advisory.gemini_generate(prompt)

    if result:
        reply, source = result["text"], result["source"]
    else:
        reply, source = _rule_based_reply(message, crop), "rule-based"

    history.append({"role": "assistant", "text": reply})
    # cap memory
    if len(history) > _MAX_TURNS * 2:
        _SESSIONS[sid] = history[-_MAX_TURNS * 2:]

    return {"session_id": sid, "reply": reply, "source": source, "language": language,
            "grounded_on_field": bool(field), "turns": len(_SESSIONS[sid]) // 2}
