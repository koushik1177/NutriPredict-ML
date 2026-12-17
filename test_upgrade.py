from model import foods, analyze, evaluate, make_plan, alternatives, match_food


def test_evaluation():
    e = evaluate()
    assert -1 <= e["silhouette_score"] <= 1
    assert e["records"] == len(foods)


def test_plan():
    p = make_plan(4, target_calories=1800, exclusions=["rice"])
    assert len(p["dailyPlans"]) == 4
    meals = [
        m
        for day in p["dailyPlans"]
        for m in (
            day["meals"] if isinstance(day["meals"], list) else day["meals"].values()
        )
    ]
    assert all("rice" not in meal["name"].lower() for meal in meals)


def test_lookup():
    assert analyze(foods.iloc[0]["name"])["foodItems"][0]["calories"] >= 0


def test_swaps():
    assert all(
        x["name"] != foods.iloc[0]["name"]
        for x in alternatives(match_food(foods.iloc[0]["name"]))
    )


def test_pdf_exports_and_invalid_plan_rejection():
    from app import app
    from fastapi.testclient import TestClient
    import re

    client = TestClient(app)
    plan = make_plan(3)
    result = client.post("/plan-pdf", json=plan)
    assert (
        result.status_code == 200
        and result.headers["content-type"] == "application/pdf"
    )
    assert (
        result.content.startswith(b"%PDF")
        and len(re.findall(rb"/Type\s*/Page\b", result.content)) == 3
    )
    assert client.post("/plan-pdf", json={"dailyPlans": []}).status_code == 422


def test_idli_portion_comes_from_survey():
    from photo_recognition import household_measures

    assert household_measures()["idli"] == {
        "grams": 38,
        "measure": "1 item",
        "fdcId": "2708346",
    }


def test_requested_macro_shares_reach_planner():
    from app import app
    from fastapi.testclient import TestClient

    client = TestClient(app)
    req = {
        "duration": 1,
        "target_calories": 1800,
        "macro_shares": {"protein": 25, "carbs": 45},
    }
    plan = client.post("/plan", json=req)
    assert plan.status_code == 200
    targets = plan.json()["nutrientTargets"]
    assert (
        abs(targets["fat"] - 60) < 1e-8
        and targets["protein"] == 112.5
        and targets["carbs"] == 202.5
    )
    req["macro_shares"]["protein"] = 60
    assert client.post("/plan", json=req).status_code == 400
