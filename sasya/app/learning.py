"""
Track 03 — Outcome Tracking & Continuous Learning.

Farmers/field-agents log outcomes for products they applied. We aggregate outcomes
into per-product learned efficacy scores (a Bayesian-style blend of the seeded prior
and observed results), which the recommender consumes on its next call. This closes
the loop: Visualise -> Recommend -> Track -> Improve -> better Recommend.

Storage is SQLite (stdlib) so the prototype runs with zero external services.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

from . import catalog

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "outcomes.db")

# How strongly the seeded prior counts vs observed outcomes (in "virtual observations").
PRIOR_WEIGHT = 5.0


def _conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                field_id TEXT NOT NULL,
                product_id TEXT NOT NULL,
                crop TEXT,
                region TEXT,
                season TEXT,
                problem_targeted TEXT,
                success_rating REAL,        -- 0..1 farmer/agent rating of effectiveness
                yield_delta_pct REAL,       -- optional observed yield change
                notes TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_registry (
                version INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                num_outcomes INTEGER,
                efficacy_json TEXT
            )
            """
        )


def log_outcome(
    field_id: str,
    product_id: str,
    success_rating: float,
    crop: str = "",
    region: str = "default",
    season: str = "",
    problem_targeted: str = "",
    yield_delta_pct: Optional[float] = None,
    notes: str = "",
) -> Dict[str, Any]:
    init_db()
    ts = datetime.utcnow().isoformat()
    with _conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO outcomes
              (field_id, product_id, crop, region, season, problem_targeted,
               success_rating, yield_delta_pct, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (field_id, product_id, crop, region, season, problem_targeted,
             float(success_rating), yield_delta_pct, notes, ts),
        )
        return {"outcome_id": cur.lastrowid, "logged_at": ts}


def get_outcomes(product_id: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db()
    with _conn() as conn:
        if product_id:
            rows = conn.execute("SELECT * FROM outcomes WHERE product_id = ? ORDER BY id DESC",
                                (product_id,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM outcomes ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def compute_learned_efficacy() -> Dict[str, float]:
    """
    Blend seeded prior with observed success ratings per product:
        learned = (PRIOR_WEIGHT * prior + sum(ratings)) / (PRIOR_WEIGHT + n)
    Products without outcomes keep their prior.
    """
    init_db()
    priors = {p.id: p.efficacy_score for p in catalog.get_products()}
    agg: Dict[str, Dict[str, float]] = {}
    with _conn() as conn:
        rows = conn.execute(
            "SELECT product_id, AVG(success_rating) AS avg_r, COUNT(*) AS n "
            "FROM outcomes GROUP BY product_id"
        ).fetchall()
        for r in rows:
            agg[r["product_id"]] = {"avg": r["avg_r"] or 0.0, "n": r["n"]}

    learned: Dict[str, float] = {}
    for pid, prior in priors.items():
        if pid in agg:
            n = agg[pid]["n"]
            avg = agg[pid]["avg"]
            learned[pid] = round((PRIOR_WEIGHT * prior + n * avg) / (PRIOR_WEIGHT + n), 4)
        else:
            learned[pid] = round(prior, 4)
    return learned


def retrain() -> Dict[str, Any]:
    """
    'Retrain' the recommender's efficacy layer from accumulated outcomes and register
    a new model version. Returns before/after deltas so the UI can show measurable lift.
    """
    init_db()
    learned = compute_learned_efficacy()
    priors = {p.id: p.efficacy_score for p in catalog.get_products()}

    import json
    ts = datetime.utcnow().isoformat()
    num_outcomes = len(get_outcomes())
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO model_registry (created_at, num_outcomes, efficacy_json) VALUES (?, ?, ?)",
            (ts, num_outcomes, json.dumps(learned)),
        )
        version = cur.lastrowid

    changes = []
    for pid, new in learned.items():
        old = priors[pid]
        if abs(new - old) >= 1e-4:
            changes.append({
                "product_id": pid,
                "prior_efficacy": round(old, 4),
                "learned_efficacy": new,
                "delta": round(new - old, 4),
            })
    changes.sort(key=lambda c: abs(c["delta"]), reverse=True)

    return {
        "model_version": version,
        "retrained_at": ts,
        "num_outcomes_used": num_outcomes,
        "num_products_updated": len(changes),
        "changes": changes,
        "learned_efficacy": learned,
    }


def latest_efficacy() -> Dict[str, float]:
    """
    Return learned efficacy overrides ONLY for products that have observed outcomes.
    Products without feedback keep their catalog prior (and are marked 'prior' by the
    recommender), which keeps the before/after demo distinction meaningful.
    """
    init_db()
    with _conn() as conn:
        rows = conn.execute("SELECT DISTINCT product_id FROM outcomes").fetchall()
        observed = {r["product_id"] for r in rows}
    if not observed:
        return {}
    learned = compute_learned_efficacy()
    return {pid: v for pid, v in learned.items() if pid in observed}
