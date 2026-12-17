"""Portion scaling and explainable nutrition rules."""

from build_dataset import COLS
import numpy as np


def nutrients(row, grams=100):
    return {key: float(np.round(float(row[key]) * grams / 100, 1)) for key in COLS}


def score_breakdown(row, grams: float = 100) -> dict:
    """Return each fired rule and the bounded score for the submitted portion."""
    cal, protein, fat, fiber = (
        float(row[k]) * grams / 100 for k in ("calories", "protein", "fat", "fiber")
    )
    rules = [
        ("Base", 50, True),
        ("At least 5 g protein per 100 kcal", 10, cal > 0 and protein / cal * 100 >= 5),
        ("At most 3.9 g fat per 100 kcal", 10, cal > 0 and fat / cal * 100 <= 3.9),
        ("At least 2 g fiber in the portion", 15, fiber >= 2),
        ("Portion under 200 kcal", 15, cal < 200),
        ("Portion over 500 kcal", -10, cal > 500),
    ]
    fired = [
        dict(rule=name, points=points) for name, points, applies in rules if applies
    ]
    return {"score": max(0, min(100, sum(r["points"] for r in fired))), "rules": fired}


def _compute_health_score(row, grams: float = 100) -> int:
    return score_breakdown(row, grams)["score"]
