"""Local meal planning from indexed food groups."""

import re
import pandas as pd
import numpy as np
from build_dataset import key
from catalogue import product_name
from loading import group_indices, foods, cluster_labels
from scoring import nutrients

# A bounded draw from these pre-indexed meal families avoids rebuilding a catalogue on each request.
PLAN_GROUPS = {
    "breakfast": ("cereal", "bread", "pancake", "yogurt", "eggs"),
    "lunch": (
        "sandwich",
        "pizza",
        "rice",
        "soup",
        "beans",
        "salad",
        "biryani",
        "pasta meal",
    ),
    "dinner": (
        "pasta meal",
        "biryani",
        "curry",
        "pasta",
        "rice",
        "soup",
        "poultry",
        "fish",
        "beans",
    ),
}
UNPREPARED = re.compile(
    r"\b(raw|uncooked|unprepared|dry mix|seasoning|powder|dough|dried|unbaked)\b", re.I
)


def plan_food(rng, meal_type, exclusions, used, brands):
    families = list(PLAN_GROUPS[meal_type])
    rng.shuffle(families)
    for family in families:
        pool = group_indices.get(family, [])
        if not len(pool):
            continue
        # Shuffle enough to find an eligible choice quickly, then try remaining rows if needed.
        offset = int(rng.integers(len(pool)))
        for step in range(len(pool)):
            idx = pool[(offset + step) % len(pool)]
            name = foods.name.iat[idx]
            brand = foods.brand.iat[idx]
            product = product_name(name, brand)
            token = key(product.split(",")[0])
            if (
                foods.calories.iat[idx] < 40
                or token in used
                or (brand and brand.casefold() in brands)
            ):
                continue
            if UNPREPARED.search(product) or any(
                term in name.casefold() for term in exclusions
            ):
                continue
            if family in ("poultry", "fish") and not re.search(
                r"cooked|grilled|baked|roasted|fried|smoked|prepared", product, re.I
            ):
                continue
            used.add(token)
            if brand:
                brands.add(brand.casefold())
            return foods.iloc[idx]
    raise ValueError("Too few suitable distinct meal foods after applying exclusions.")


def optimize_day(rng, target, exclusions, used, brands, goal, macro_shares=None):
    """Minimize weighted relative target errors with 50–600 g bounds per serving."""
    from scipy.optimize import lsq_linear

    shares = (0.30, 0.40, 0.30) if goal == "muscle_gain" else (0.20, 0.50, 0.30)
    if macro_shares:
        protein, carbs = macro_shares["protein"] / 100, macro_shares["carbs"] / 100
        if min(protein, carbs, 1 - protein - carbs) <= 0:
            raise ValueError("Leave a positive percentage for protein, carbs and fat.")
        shares = protein, carbs, 1 - protein - carbs
    targets = np.array(
        [target, target * shares[0] / 4, target * shares[1] / 4, target * shares[2] / 9]
    )
    weights = np.array([3.0, 1.0, 1.0, 1.0])
    types = ("breakfast", "lunch", "dinner")
    # Pool meals independently so useful breakfast/lunch/dinner combinations
    # are not lost merely because they came from different random draws.
    pools = []
    for meal_type in types:
        pool, seen, seen_brands = [], used.copy(), brands.copy()
        for _ in range(12):
            try:
                pool.append(plan_food(rng, meal_type, exclusions, seen, seen_brands))
            except ValueError:
                break
        if not pool:
            raise ValueError("Too few distinct foods satisfy the requested exclusions.")
        pools.append(pool)
    axes = [
        np.array(
            [[r[k] for k in ("calories", "protein", "carbs", "fat")] for r in pool]
        )
        * (weights / targets)
        / 100
        for pool in pools
    ]
    choices = np.indices(tuple(map(len, pools))).reshape(3, -1).T
    matrices = np.stack([axes[i][choices[:, i]] for i in range(3)], axis=2)
    # Unconstrained least squares supplies an inexpensive shortlist. Clip for
    # ranking, then fit the bounded objective exactly for shortlisted triples.
    approximate = (np.linalg.pinv(matrices) @ weights).clip(50, 600)
    residuals = np.linalg.norm(
        (matrices @ approximate[:, :, None])[:, :, 0] - weights, axis=1
    )
    best = None
    evaluated = 0
    for index in np.argsort(residuals, kind="stable"):
        rows = [pools[i][n] for i, n in enumerate(choices[index])]
        tokens = {key(product_name(r["name"], r.brand).split(",")[0]) for r in rows}
        brand_list = [r.brand.casefold() for r in rows if r.brand]
        if len(tokens) != 3 or len(brand_list) != len(set(brand_list)):
            continue
        matrix = matrices[index]
        grams = np.rint(lsq_linear(matrix, weights, bounds=(50, 600)).x).astype(int)
        loss = np.linalg.norm(matrix @ grams - weights)
        # A small diversity preference across fitted nutrient clusters breaks near ties.
        clusters = len({cluster_labels[r.name] for r in rows})
        objective = loss + 0.001 * (3 - clusters)
        if best is None or objective < best[0]:
            best = objective, rows, grams, tokens, brand_list
        evaluated += 1
        if evaluated == 12:
            break
    if best is None:
        raise ValueError("Too few distinct foods satisfy the requested exclusions.")
    _, rows, grams, tokens, selected_brands = best
    used.update(tokens)
    brands.update(selected_brands)
    return zip(types, rows, grams.tolist()), dict(
        zip(("calories", "protein", "carbs", "fat"), targets.tolist())
    )


def make_plan(
    duration: int = 7,
    goal: str = "balanced",
    exclusions: list[str] | None = None,
    target_calories: float = 2000,
    macro_shares: dict | None = None,
) -> dict:
    """Transparent constrained optimization over food combinations; not clinical advice."""
    rng = np.random.default_rng(42)
    exclusions = [e.strip().casefold() for e in exclusions or [] if e.strip()]
    if not 1000 <= target_calories <= 4000:
        raise ValueError("Daily calorie target must be between 1000 and 4000")
    used, brands = set(), set()
    days = []
    for day in range(duration):
        meals = {}
        selections, targets = optimize_day(
            rng, target_calories, exclusions, used, brands, goal, macro_shares
        )
        for key, selected, grams in selections:
            v = nutrients(pd.Series(selected), grams)
            nutrition_info = {
                "calories": v["calories"],
                "protein": v["protein"],
                "carbs": v["carbs"],
                "fat": v["fat"],
                "fiber": v["fiber"],
            }
            meals[key] = {
                "mealType": key,
                "name": selected["name"],
                "description": f"Approximate {grams} g portion; add variety and check dietary suitability",
                "calories": v["calories"],
                "protein": v["protein"],
                "carbs": v["carbs"],
                "fat": v["fat"],
                "fiber": v["fiber"],
                "nutrition": nutrition_info,
                "ingredients": [selected["name"]],
                "instructions": [
                    "Verify food ingredients and allergies before eating."
                ],
                "servings": 1,
                "grams": grams,
            }
        day_total_cal = round(sum(m["calories"] for m in meals.values()), 1)
        day_total_protein = round(sum(m["protein"] for m in meals.values()), 1)
        day_total_carbs = round(sum(m["carbs"] for m in meals.values()), 1)
        day_total_fat = round(sum(m["fat"] for m in meals.values()), 1)
        day_total_fiber = round(sum(m["fiber"] for m in meals.values()), 1)
        days.append(
            {
                "day": day + 1,
                "meals": list(meals.values()),  # list not dict — frontend expects array
                "totalCalories": day_total_cal,
                "dailyTotals": {
                    "calories": day_total_cal,
                    "protein": day_total_protein,
                    "carbs": day_total_carbs,
                    "fat": day_total_fat,
                    "fiber": day_total_fiber,
                },
            }
        )
    return {
        "dailyPlans": days,
        "targetCalories": target_calories,
        "nutrientTargets": targets,
        "note": "Experimental calorie-targeted food portions, not complete meals or validated nutrition plans. Check micronutrients, allergies and clinical needs with a qualified professional.",
    }
