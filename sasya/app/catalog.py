"""
Biological product catalog loader and access layer.

Loads the public-data catalog and exposes typed access. Efficacy scores can be
overridden at runtime by the learning loop (Track 3) via `apply_efficacy_overrides`.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

CATALOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "catalog", "biological_products.json"
)


class Product(dict):
    """Thin dict wrapper with convenient attribute-style access for common fields."""

    @property
    def id(self) -> str:
        return self["product_id"]

    @property
    def name(self) -> str:
        return self["name"]

    @property
    def type(self) -> str:
        return self["type"]

    @property
    def target_problems(self) -> List[str]:
        return self.get("target_problems", [])

    @property
    def suitable_crops(self) -> List[str]:
        return self.get("suitable_crops", [])

    @property
    def efficacy_score(self) -> float:
        return float(self.get("efficacy_score", 0.5))


@lru_cache(maxsize=1)
def _load_raw() -> Dict[str, Any]:
    with open(CATALOG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def get_problem_taxonomy() -> List[str]:
    return list(_load_raw().get("problem_taxonomy", []))


def get_products() -> List[Product]:
    return [Product(p) for p in _load_raw().get("products", [])]


def get_product(product_id: str) -> Optional[Product]:
    for p in get_products():
        if p.id == product_id:
            return p
    return None


def apply_efficacy_overrides(overrides: Dict[str, float]) -> List[Product]:
    """
    Return catalog products with efficacy_score replaced by learned values where present.
    `overrides` maps product_id -> learned efficacy (0..1). Used by the recommender so
    that Track 3 outcomes influence Track 2 ranking without mutating the source file.
    """
    products = []
    for p in get_products():
        merged = Product(dict(p))
        if p.id in overrides:
            merged["efficacy_score"] = float(overrides[p.id])
            merged["efficacy_source"] = "learned"
        else:
            merged["efficacy_source"] = "prior"
        products.append(merged)
    return products
