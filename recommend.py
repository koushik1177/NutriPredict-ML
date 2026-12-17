"""Goal-constrained nearest-neighbour swaps and food analysis."""

import re
import pandas as pd
from catalogue import product_name
from loading import group_index, features, foods, match_food, cluster_labels
from scoring import nutrients, score_breakdown
from build_dataset import COLS


def alternatives(
    row: pd.Series,
    goal: str = "balanced",
    excluded: list[str] | None = None,
    grams: float = 100,
) -> list[dict]:
    """Find nutritionally similar foods in the same culinary category at equal weight."""
    idx = int(row.name)
    original = nutrients(row, grams)
    tree, group = group_index(row.category)
    distances, local = tree.kneighbors(
        features[idx : idx + 1], n_neighbors=min(256, len(group))
    )
    indices = group[local]
    candidates = []
    excluded = [term.strip().casefold() for term in (excluded or []) if term.strip()]
    # Prefer a shared dish/ingredient over an equally eligible but unrelated food.
    generic = {
        "cooked",
        "prepared",
        "frozen",
        "fresh",
        "canned",
        "with",
        "without",
        "raw",
        "plain",
        "boiled",
        "baked",
        "salt",
        "sauce",
        "made",
        "added",
    }

    def terms(name):
        return set(re.findall(r"[a-z]+", name.lower())) - generic

    def name_key(name):
        return tuple(sorted(re.findall(r"[a-z0-9]+", name.casefold())))

    source_terms = terms(product_name(row["name"], row.brand))
    for distance, other_idx in zip(distances[0], indices[0]):
        if other_idx == idx:
            continue
        other = foods.iloc[other_idx]
        name = other["name"]
        if any(term in name.casefold() for term in excluded):
            continue
        if re.search(
            r"\b(raw|unprepared|dry mix|uncooked)\b", name, re.I
        ) and not re.search(
            r"\b(raw|unprepared|dry mix|uncooked)\b", row["name"], re.I
        ):
            continue
        values = nutrients(other, grams)
        diff = {k: round(values[k] - original[k], 1) for k in COLS}
        if goal == "weight_loss":
            eligible = diff["calories"] < 0
            reason = "Lower in calories for your weight-loss goal."
        elif goal == "weight_gain":
            eligible = diff["calories"] > 0 and diff["protein"] >= 0
            reason = "Provides more energy for your weight-gain goal, with at least as much protein."
        elif goal == "muscle_gain":
            eligible = diff["protein"] > 0
            reason = "Provides more protein for your muscle-gain goal."
        else:
            gains = [k for k in ("fiber", "protein") if diff[k] > 0]
            eligible = (
                bool(gains)
                and diff["calories"] <= 0
                and min(diff["fiber"], diff["protein"]) >= 0
            )
            reason = "More " + " and ".join(gains) + " at the same or lower calories."
        # Different brands of the same item should never be the entire result.
        # In broad produce/other families insist on an ingredient in common.
        shared = source_terms & terms(product_name(name, other.brand))
        if (
            row.category in ("fruit", "vegetables")
            or str(row.category).startswith("other/")
        ) and not shared:
            continue
        if eligible:
            candidates.append(
                (not bool(shared), distance, name, values, diff, reason, other.brand)
            )

    seen = set()

    def variant_key(name, brand):
        description = product_name(name, brand).split(",")[0]
        return name_key(
            re.sub(
                r"\b\d+(?:[.]\d+)?\s*(?:oz|lb|g|kg|ct|pack)\b",
                "",
                description,
                flags=re.I,
            )
        )

    seen_names = {variant_key(row["name"], row.brand)}
    seen_brands = set()
    results = []
    for _, distance, name, values, diff, reason, brand in sorted(
        candidates, key=lambda x: x[:3]
    ):
        profile = tuple(values.values())
        key = variant_key(name, brand)
        if (
            profile in seen
            or key in seen_names
            or (brand and brand.casefold() in seen_brands)
        ):
            continue
        seen_brands.add(brand.casefold())
        seen_names.add(key)
        seen.add(profile)
        results.append(
            {
                "original": row["name"],
                "suggested": name,
                "name": name,
                "grams": grams,
                "originalNutrition": original,
                "nutrition": values,
                "differences": diff,
                "reason": reason,
                "distance": round(float(distance), 4),
            }
        )
        if len(results) == 5:
            break
    return results


def analyze(name: str, grams: float = 100, goal: str = "balanced") -> dict:
    """Analyze the selected reference at the requested portion."""
    row = match_food(name)
    if row is None:
        raise ValueError(
            f'Food "{name}" not found. Please try a common food name (e.g. paneer, rice, chicken, salad).'
        )
    return analyze_row(row, grams, goal)


def analyze_row(row: pd.Series, grams: float, goal: str) -> dict:
    """Build a source-traceable analysis for a confirmed catalogue row."""
    vals = nutrients(row, grams)
    alts = alternatives(row, goal, grams=grams)
    nutrition_dict = dict(vals)
    for attr, column in [("sodium", "sodium_mg"), ("cholesterol", "cholesterol_mg")]:
        if pd.notna(row[column]):
            nutrition_dict[attr] = round(float(row[column]) * grams / 100, 2)
    food_item = {
        "sourceRow": int(row["source_row"]),
        "dataType": str(row["source"]),
        "name": row["name"],
        "quantity": f"{grams:g}",
        "unit": "g",
        "calories": vals["calories"],
        "protein": vals["protein"],
        "carbs": vals["carbs"],
        "fat": vals["fat"],
        "fiber": vals["fiber"],
        "nutrition": nutrition_dict,
    }
    breakdown = score_breakdown(row, grams)
    result = {
        "mealName": row["name"],
        "mealDescription": f"Database lookup: {grams:g} g of {row['name']}. Nutrition is an approximate reference value, not an image prediction.",
        "foodItems": [food_item],
        "totalNutrition": nutrition_dict,
        "healthScore": breakdown["score"],
        "scoreBreakdown": breakdown["rules"],
        "recommendations": [
            "Nutrition values are reference estimates; suitability depends on your overall diet."
        ],
        "improvements": [],
        "alternatives": alts,
        "cluster": int(cluster_labels[int(row.name)]),
        "method": "KNN + KMeans; nutrition from bundled reference table",
    }
    result["source"] = str(row["source"])
    result["sourceRow"] = int(row["source_row"])
    # Include category if available
    if "category" in row.index:
        result["category"] = str(row["category"])
    return result
