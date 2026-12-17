import pytest

try:
    from model import foods, match_food, analyze, alternatives, evaluate, make_plan
except ImportError:
    from ml_service.model import (
        foods,
        match_food,
        analyze,
        alternatives,
        evaluate,
        make_plan,
    )


def test_food_lookup():
    assert match_food("Rice, cooked") is not None
    assert match_food("not-a-real-food") is None


def test_indian_foods_present():
    # Verify Indian staples exist in the expanded dataset
    assert match_food("dal") is not None or match_food("lentils") is not None
    assert match_food("paneer") is not None
    assert match_food("roti") is not None or match_food("chapati") is not None
    assert match_food("biryani") is not None


def test_fuzzy_and_phonetic_matching():
    # Verify typos, phonetic spellings, and plurals match successfully
    assert match_food("panner") is not None
    assert match_food("panir") is not None
    assert match_food("chapatis") is not None
    assert match_food("rotis") is not None
    assert match_food("chiken") is not None


def test_portion_scales():
    analysis = analyze("Rice, cooked", 200)
    row = match_food("Rice, cooked")
    assert analysis["foodItems"][0]["calories"] == round(2 * row.calories, 1)
    assert analysis["foodItems"][0]["protein"] == round(2 * row.protein, 1)


def test_recommendations_exclude_self():
    row = match_food("Rice, cooked")
    alts = alternatives(row)
    assert len(alts) > 0
    assert all(a["name"] != row["name"] for a in alts)
    assert all(a["distance"] >= 0 for a in alts)


def test_health_score_computed():
    analysis = analyze("Rice, cooked", 100)
    assert "healthScore" in analysis
    assert 0 <= analysis["healthScore"] <= 100


def test_make_plan_meals_is_list():
    plan = make_plan(duration=2, target_calories=2000)
    assert len(plan["dailyPlans"]) == 2
    day1 = plan["dailyPlans"][0]
    assert isinstance(day1["meals"], list)
    assert len(day1["meals"]) == 3
    for meal in day1["meals"]:
        assert "name" in meal
        assert "calories" in meal
        assert "mealType" in meal


def test_evaluation_diagnostics():
    ev = evaluate()
    assert ev["records"] >= 200
    assert ev["clusters"] >= 3
    assert -1.0 <= ev["silhouette_score"] <= 1.0
    assert ev["davies_bouldin_index"] > 0
    assert ev["nearest_neighbor_mean_distance"] > 0
