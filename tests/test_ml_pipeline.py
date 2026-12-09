import json
import os
from pathlib import Path

import joblib
import psycopg2
import pytest
from dotenv import load_dotenv

load_dotenv()


@pytest.fixture(scope="module")
def db_cur():
    conn = psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", "5432"),
        dbname=os.getenv("PG_DATABASE", "airbnb_intelligence"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PASSWORD", ""),
    )
    cur = conn.cursor()
    yield cur
    cur.close()
    conn.close()


def test_model_beats_baseline_on_mae_and_rmse():
    metrics = json.loads(Path("models/ml_metrics.json").read_text(encoding="utf-8"))
    assert metrics["lightgbm"]["mae_usd"] < metrics["baseline"]["mae_usd"]
    assert metrics["lightgbm"]["rmse_usd"] < metrics["baseline"]["rmse_usd"]
    assert metrics["lightgbm"]["r2_log"] > 0.65


def test_no_leakage_features_in_saved_model():
    bundle = joblib.load("models/lgbm_price_model.joblib")
    forbidden = {"price_usd", "estimated_revenue_l365d", "predicted_price_usd"}
    assert forbidden.isdisjoint(set(bundle["feature_names"]))


def test_predictions_match_active_listings_one_to_one(db_cur):
    db_cur.execute("SELECT COUNT(*) FROM vw_active_listings;")
    active_cnt = db_cur.fetchone()[0]
    db_cur.execute("SELECT COUNT(*) FROM fact_listing_predictions;")
    pred_cnt = db_cur.fetchone()[0]
    assert pred_cnt == active_cnt


def test_no_invalid_predicted_prices(db_cur):
    db_cur.execute(
        """
        SELECT COUNT(*) FROM fact_listing_predictions
        WHERE predicted_price_usd IS NULL OR predicted_price_usd <= 0 OR top_price_drivers = '';
        """
    )
    assert db_cur.fetchone()[0] == 0


def test_all_three_pricing_tiers_present(db_cur):
    db_cur.execute("SELECT COUNT(DISTINCT pricing_tier) FROM fact_listing_predictions;")
    assert db_cur.fetchone()[0] == 3


def test_pricing_intelligence_view_works(db_cur):
    db_cur.execute("SELECT COUNT(*) FROM vw_pricing_intelligence;")
    assert db_cur.fetchone()[0] > 25000
