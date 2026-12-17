from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health_and_evaluation():
    assert client.get("/health").status_code == 200
    response = client.get("/evaluation")
    assert response.status_code == 200
    assert -1 <= response.json()["silhouette_score"] <= 1


def test_analyze_unknown_food_is_not_guessed():
    response = client.post("/analyze", json={"food": "unlisted-fantasy-food"})
    assert response.status_code == 404


def test_plan_rejects_invalid_targets():
    response = client.post("/plan", json={"target_calories": 100})
    assert response.status_code == 422


def test_absent_combination_returns_real_review_choices_without_nutrition():
    from model import catalogue

    for query in ("panner biryani", "paneer biryani"):
        result = client.post("/analyze", json={"food": query})
        assert result.status_code == 404
        names = result.json()["suggestions"]
        assert any("paneer" in name.lower() for name in names)
        assert any("biryani" in name.lower() for name in names)
        assert all(catalogue.exact(name) is not None for name in names)
        assert "totalNutrition" not in result.json()
    assert client.get("/foods", params={"q": "panner"}).json()["foods"]


def test_goal_and_photo_error_paths():
    assert (
        client.post("/swaps", json={"food": "rice", "goal": "unsupported"}).status_code
        == 422
    )
    for data, region, status in [
        (b"x" * (5 * 1024 * 1024 + 1), "[]", 413),
        (b"bad", "invalid", 422),
    ]:
        assert (
            client.post(
                "/classify-image",
                files={"image": ("pic.jpg", data, "image/jpeg")},
                data={"regions": region},
            ).status_code
            == status
        )


def test_score_accounts_for_each_point():
    r = client.post("/analyze", json={"food": "Rice, cooked"}).json()
    assert (
        max(0, min(100, sum(x["points"] for x in r["scoreBreakdown"])))
        == r["healthScore"]
    )
