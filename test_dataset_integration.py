import numpy as np
from app import app
from fastapi.testclient import TestClient
from model import (
    foods,
    catalogue,
    alternatives,
    match_food,
    make_plan,
    stats,
    evaluate,
    group_index,
    features,
    cluster_labels,
)
from build_dataset import family_of, key

client = TestClient(app)


def test_counts_reconcile_to_upload():
    audit = stats["cleaning"]
    excluded = sum(
        v
        for k, v in audit.items()
        if k not in ("retained", "input", "reported_kcal", "verified_kJ_to_kcal")
    )
    assert audit["input"] == audit["retained"] + excluded
    assert audit["retained"] == int(
        foods.source.isin(["sr_legacy_food", "branded_food"]).sum()
    )
    added = stats["supplement"]["record_count"]
    assert added == stats["sources"]["survey_fndds_food"] > 0
    assert sum(stats["sources"].values()) == audit["retained"] + added == len(foods)
    assert audit["verified_kJ_to_kcal"] > 0


def test_search_is_bounded_and_finds_real_preparations():
    result = client.get("/foods", params={"q": "chicken biryani", "limit": 8}).json()
    assert result["total"] == len(foods) and 1 <= len(result["foods"]) <= 8
    assert all("biryani" in n.lower() for n in result["foods"])
    assert "sauce" not in match_food("biryani")["name"].lower()
    assert "rotisserie" not in match_food("roti")["name"].lower()
    assert client.get("/foods?limit=101").status_code == 422
    assert len(client.get("/foods").json()["foods"]) <= 25
    assert (
        client.get("/foods?limit=3&offset=17").json()["foods"]
        == foods.name.iloc[17:20].tolist()
    )


def test_only_new_master_names_can_be_confirmed():
    assert catalogue.exact("Idli (steamed rice cake)") is None
    assert (
        client.post(
            "/photo-nutrition",
            json={"items": [{"food": "Idli (steamed rice cake)", "grams": 100}]},
        ).status_code
        == 422
    )
    name = match_food("chicken biryani")["name"]
    res = client.post(
        "/photo-nutrition", json={"items": [{"food": name, "grams": 125}]}
    ).json()
    assert res["foodItems"][0]["name"] == name
    assert res["totalNutrition"]["sodium"] == round(
        match_food(name).sodium_mg * 1.25, 1
    )


def test_neighbours_are_exact_within_food_family():
    row = match_food("Rice, cooked")
    tree, ids = group_index(row.category)
    d, _ = tree.kneighbors(features[row.name : row.name + 1], n_neighbors=10)
    brute = np.sort(np.linalg.norm(features[ids] - features[row.name], axis=1))
    np.testing.assert_allclose(d[0], brute[:10], atol=1e-5)


def test_swaps_diversify_brands_and_meet_goal():
    r = match_food("Rice, cooked")
    alts = alternatives(r, goal="weight_loss")
    assert alts
    brands = []
    for a in alts:
        candidate = foods.iloc[catalogue.exact(a["suggested"])]
        assert candidate.category == r.category and a["differences"]["calories"] < 0
        if candidate.brand:
            brands.append(candidate.brand.casefold())
    assert len(brands) == len(set(brands))


def test_clusters_cover_master_and_evaluation_is_sampled():
    m = evaluate()
    assert m["records"] == len(foods) == len(cluster_labels)
    assert m["cluster_sizes"] == np.bincount(cluster_labels).tolist()
    assert 0 < m["evaluation_sample"] < len(foods) and -1 <= m["silhouette_score"] <= 1
    assert m["davies_bouldin_index"] > 0 and m["nearest_neighbor_mean_distance"] >= 0


def test_plan_uses_real_foods_without_repeating_brands():
    plan = make_plan(14, exclusions=["rice"])
    meals = [m for day in plan["dailyPlans"] for m in day["meals"]]
    assert len(meals) == 42
    rows = [foods.iloc[catalogue.exact(m["name"])] for m in meals]
    brands = [r.brand.casefold() for r in rows if r.brand]
    assert len(brands) == len(set(brands))
    for row, meal in zip(rows, meals):
        assert "rice" not in meal["name"].casefold()
        assert meal["calories"] == round(row.calories * meal["grams"] / 100, 1)


def test_new_usda_survey_units_and_portion():
    # USDA FDC 2708346 from the pinned survey archive.
    row = match_food("Idli")
    assert int(row.source_row) == 2708346 and row.carbs == 24.98
    assert (
        client.post("/analyze", json={"food": "Idli", "grams": 150}).json()[
            "totalNutrition"
        ]["carbs"]
        == 37.5
    )


def test_bounded_multi_nutrient_planner():
    plan = make_plan(3, goal="muscle_gain", target_calories=2100)
    targets = plan["nutrientTargets"]
    assert targets == {"calories": 2100, "protein": 157.5, "carbs": 210, "fat": 70}
    for day in plan["dailyPlans"]:
        for meal in day["meals"]:
            assert 50 <= meal["grams"] <= 600
        for k in targets:
            assert (
                abs(
                    day["dailyTotals"][k] - sum(m["nutrition"][k] for m in day["meals"])
                )
                < 0.11
            )
