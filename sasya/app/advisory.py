"""
Cross-cutting — Advisory layer (LLM + multilingual).

Turns structured risk + recommendation output into a farmer-friendly narrative.
Uses Google Gemini when GEMINI_API_KEY is set (sponsor-aligned), otherwise falls
back to a deterministic template so the demo always produces readable advice.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

_LANG_LABEL = {
    "en": "English", "hi": "Hindi", "pa": "Punjabi", "ta": "Tamil",
    "te": "Telugu", "bn": "Bengali", "mr": "Marathi",
}


def lang_name(language: str) -> str:
    return _LANG_LABEL.get(language, "English")


def gemini_generate(prompt: str) -> Dict[str, Any] | None:
    """
    Shared Gemini call with a model-fallback chain. Returns {"text","source"} on success,
    or None if no key / all models fail. Used by both the advisory and the chatbot.
    Default model is gemini-flash-latest (some org projects have 0 free quota on 2.0-flash).
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    primary = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
    # Keep the fallback chain short so a broken key / blocked network fails fast
    # (each model is bounded by an HTTP timeout) and the caller can use its
    # rule-based / template fallback quickly instead of hanging the request.
    candidates = [primary, "gemini-1.5-flash"]
    seen: set = set()
    candidates = [m for m in candidates if not (m in seen or seen.add(m))]
    try:
        from google import genai
        try:
            from google.genai import types as _gt
            http_opts = _gt.HttpOptions(timeout=7000)  # milliseconds, per request
        except Exception:
            http_opts = {"timeout": 7000}
        client = genai.Client(api_key=api_key, http_options=http_opts)
        for model_name in candidates:
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                text = (getattr(resp, "text", None) or "").strip()
                if text:
                    return {"text": text, "source": model_name}
            except Exception:
                continue
    except Exception:
        return None
    return None


def _template_advisory(risk: Dict[str, Any], recs: Dict[str, Any]) -> str:
    lines: List[str] = []
    band = risk.get("risk_band", "UNKNOWN")
    score = risk.get("composite_risk_score", 0)
    lines.append(f"Overall field risk: {band} ({score}/100).")
    for w in risk.get("early_warnings", [])[:3]:
        lines.append(f"- {w}")
    recos = recs.get("recommendations", [])
    if recos:
        lines.append("Recommended biological products:")
        for i, r in enumerate(recos[:3], 1):
            app = r.get("application", {})
            lines.append(
                f"{i}. {r['name']} ({r['type']}) — targets {', '.join(r['addresses'])}. "
                f"Apply at {app.get('timing','as needed')} via {app.get('method','')} "
                f"({app.get('dose','')}). Confidence {r.get('confidence')}."
            )
    else:
        lines.append("No biological product matched all constraints; monitor and re-check.")
    return "\n".join(lines)


def build_advisory(risk: Dict[str, Any], recs: Dict[str, Any], language: str = "en") -> Dict[str, Any]:
    base_text = _template_advisory(risk, recs)
    if not os.environ.get("GEMINI_API_KEY"):
        return {"language": language, "source": "template", "text": base_text,
                "note": "Set GEMINI_API_KEY for LLM-generated, translated advisory."}

    prompt = (
        "You are an agronomy advisor for Indian farmers, specializing in biological "
        "products (biostimulants, biopesticides, biofertilizers). Using ONLY the facts "
        "below, write a short, practical, encouraging advisory (max ~120 words). "
        "Explain clearly WHAT to apply, WHEN, and WHY it helps this field. "
        "Do NOT invent products, numbers, or claims beyond the facts. "
        "Use simple language a farmer can act on.\n\n"
        f"Write the ENTIRE response in {lang_name(language)}.\n\n"
        f"FACTS:\n{base_text}"
    )
    result = gemini_generate(prompt)
    if result:
        return {"language": language, "source": result["source"], "text": result["text"]}
    return {"language": language, "source": "template-fallback", "text": base_text,
            "note": "Gemini quota/model unavailable; showing grounded template."}
