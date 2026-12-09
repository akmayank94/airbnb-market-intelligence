from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)


def test_health_endpoint():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["active_listings"] > 25000
    assert body["model_loaded"] is True
    assert body["rag_index_ready"] is True


def test_overview_endpoint():
    r = client.get("/api/overview")
    assert r.status_code == 200
    body = r.json()
    assert len(body["city_summary"]) == 4
    assert len(body["shap_importance"]) == 8
    assert body["kpis"]["ai_eval_score"] == "20/20"


def test_meta_options_endpoint():
    r = client.get("/api/meta/options")
    assert r.status_code == 200
    body = r.json()
    assert set(body["cities"]) == {"Austin", "Chicago", "Seattle", "Boston"}
    assert len(body["city_neighbourhoods"]["Austin"]) > 5


def test_live_price_prediction_endpoint():
    payload = {
        "city_name": "Austin",
        "neighbourhood_cleansed": "78704",
        "room_type": "Entire home/apt",
        "property_type_grouped": "Entire bungalow",
        "accommodates": 4,
        "bedrooms": 2,
        "bathrooms": 1.5,
        "beds": 2,
        "minimum_nights": 2,
        "host_is_superhost": True,
        "instant_bookable": False,
        "amenities": ["has_ac", "has_kitchen", "has_parking"],
        "asking_price_usd": 350,
    }
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert 20 <= body["predicted_price_usd"] <= 3000
    assert body["pricing_tier"] in {"Underpriced", "Fairly Priced", "Overpriced"}
    assert len(body["shap_drivers"]) == 7