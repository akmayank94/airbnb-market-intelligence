import json
import math
import os
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, List, Optional

import joblib
import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
load_dotenv(dotenv_path=ROOT_DIR / ".env", override=True)

from src.ai.review_rag import ReviewRetriever
from src.ai.text_to_sql import ask_sql_analyst, synthesize_review_rag
from src.ml.train_price_model import AMENITY_PATTERNS, CITY_CENTERS, haversine_km

app = FastAPI(
    title="Airbnb Market Intelligence & AI Copilot API",
    version="1.0.0",
)

STATIC_DIR = ROOT_DIR / "app" / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Lazy-loaded singletons
_model_bundle = None
_retriever = None
_sim_lookup = None


def get_conn():
    return psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", "5432"),
        dbname=os.getenv("PG_DATABASE", "airbnb_intelligence"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PASSWORD", ""),
    )


def query_df(sql: str) -> pd.DataFrame:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        cur.close()
        return pd.DataFrame(rows, columns=cols)
    finally:
        conn.close()


def serialize_val(v: Any) -> Any:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    if isinstance(v, Decimal):
        return float(v)
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if math.isnan(float(v)) else float(v)
    return v


def df_to_records(df: pd.DataFrame) -> list[dict]:
    records = []
    for row in df.to_dict(orient="records"):
        records.append({k: serialize_val(v) for k, v in row.items()})
    return records


def get_model_bundle():
    global _model_bundle
    if _model_bundle is None:
        _model_bundle = joblib.load(ROOT_DIR / "models" / "lgbm_price_model.joblib")
    return _model_bundle


def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = ReviewRetriever(ROOT_DIR / "data" / "processed" / "rag")
    return _retriever


def get_sim_lookup():
    """Cache neighbourhood centroids and city medians from PostgreSQL for live simulation."""
    global _sim_lookup
    if _sim_lookup is None:
        nb_df = query_df(
            """
            SELECT city_name, neighbourhood_cleansed,
                   AVG(latitude) AS lat, AVG(longitude) AS lon, COUNT(*) AS cnt
            FROM vw_active_listings
            WHERE neighbourhood_cleansed IS NOT NULL
            GROUP BY city_name, neighbourhood_cleansed
            HAVING COUNT(*) >= 10
            ORDER BY city_name, cnt DESC;
            """
        )
        med_df = query_df(
            """
            SELECT
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY availability_30) AS availability_30,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY availability_365) AS availability_365,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY number_of_reviews) AS number_of_reviews,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY reviews_per_month) AS reviews_per_month,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY review_scores_rating) AS review_scores_rating,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY review_scores_cleanliness) AS review_scores_cleanliness,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY review_scores_location) AS review_scores_location,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY review_scores_value) AS review_scores_value,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY host_response_rate) AS host_response_rate,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY host_acceptance_rate) AS host_acceptance_rate,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY host_listings_count) AS host_listings_count
            FROM vw_active_listings;
            """
        )
        rt_df = query_df("SELECT DISTINCT room_type FROM vw_active_listings WHERE room_type IS NOT NULL ORDER BY room_type;")
        pt_df = query_df(
            """
            SELECT property_type, COUNT(*) AS cnt
            FROM vw_active_listings
            WHERE property_type IS NOT NULL
            GROUP BY property_type
            ORDER BY cnt DESC
            LIMIT 15;
            """
        )

        centroids = {}
        city_nbs = {}
        for _, r in nb_df.iterrows():
            c, nb = str(r["city_name"]), str(r["neighbourhood_cleansed"])
            centroids[(c, nb)] = (float(r["lat"]), float(r["lon"]))
            city_nbs.setdefault(c, []).append(nb)

        bundle = get_model_bundle()
        cat_map = {}
        try:
            cats = getattr(bundle["model"].booster_, "pandas_categorical", None)
            if cats and len(cats) == len(bundle["cat_cols"]):
                cat_map = {col: [str(x) for x in vals] for col, vals in zip(bundle["cat_cols"], cats)}
        except Exception:
            cat_map = {}

        room_types = cat_map.get("room_type") or [str(x) for x in rt_df["room_type"].tolist()]
        prop_types = cat_map.get("property_type_grouped") or ([str(x) for x in pt_df["property_type"].tolist()] + ["Other"])

        _sim_lookup = {
            "centroids": centroids,
            "city_neighbourhoods": city_nbs,
            "medians": {k: (float(v) if v is not None else 0.0) for k, v in med_df.iloc[0].to_dict().items()},
            "room_types": room_types,
            "property_types": prop_types,
            "cat_map": cat_map,
        }
    return _sim_lookup



class PredictRequest(BaseModel):
    city_name: str = "Austin"
    neighbourhood_cleansed: str
    room_type: str = "Entire home/apt"
    property_type_grouped: str = "Entire rental unit"
    accommodates: int = Field(default=4, ge=1, le=16)
    bedrooms: int = Field(default=2, ge=0, le=10)
    bathrooms: float = Field(default=1.5, ge=0.5, le=10.0)
    beds: int = Field(default=2, ge=1, le=16)
    minimum_nights: int = Field(default=2, ge=1, le=365)
    host_is_superhost: bool = True
    instant_bookable: bool = False
    amenities: List[str] = Field(default_factory=lambda: ["has_ac", "has_kitchen", "has_parking", "has_washer_dryer"])
    asking_price_usd: Optional[float] = Field(default=None, ge=10, le=5000)


class SQLRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


class ReviewRAGRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    city: Optional[str] = "All"
    pricing_tier: Optional[str] = "All"
    top_k: int = Field(default=6, ge=1, le=12)


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check():
    df = query_df("SELECT COUNT(*) AS n FROM vw_pricing_intelligence;")
    return {
        "status": "ok",
        "active_listings": int(df.iloc[0]["n"]),
        "model_loaded": (ROOT_DIR / "models" / "lgbm_price_model.joblib").exists(),
        "rag_index_ready": (ROOT_DIR / "data" / "processed" / "rag" / "reviews.faiss").exists(),
    }


@app.get("/api/overview")
def get_overview():
    city_summary = query_df("SELECT * FROM vw_city_summary;")
    tiers = query_df(
        """
        SELECT city_name, pricing_tier, COUNT(*) AS listing_count
        FROM vw_pricing_intelligence
        GROUP BY city_name, pricing_tier
        ORDER BY city_name, pricing_tier;
        """
    )
    review_cnt = int(query_df("SELECT COUNT(*) AS n FROM fact_reviews;").iloc[0]["n"])

    ml_metrics = json.loads((ROOT_DIR / "models" / "ml_metrics.json").read_text(encoding="utf-8"))
    eval_metrics = json.loads((ROOT_DIR / "evals" / "eval_results.json").read_text(encoding="utf-8"))
    fi_df = pd.read_csv(ROOT_DIR / "models" / "feature_importance.csv").head(8)

    return {
        "kpis": {
            "priced_listings": int(city_summary["priced_listings"].sum()),
            "total_listings": int(city_summary["total_listings"].sum()),
            "total_reviews": review_cnt,
            "ml_mae_usd": ml_metrics["lightgbm"]["mae_usd"],
            "ml_mae_improvement_pct": ml_metrics["mae_improvement_pct"],
            "ml_r2_log": ml_metrics["lightgbm"]["r2_log"],
            "ai_eval_score": eval_metrics["total_passed"],
        },
        "city_summary": df_to_records(city_summary),
        "pricing_tiers": df_to_records(tiers),
        "shap_importance": df_to_records(fi_df),
    }


@app.get("/api/meta/options")
def get_options():
    lookup = get_sim_lookup()
    return {
        "cities": list(CITY_CENTERS.keys()),
        "city_neighbourhoods": lookup["city_neighbourhoods"],
        "room_types": lookup["room_types"],
        "property_types": lookup["property_types"],
        "amenities": list(AMENITY_PATTERNS.keys()),
    }


@app.post("/api/predict")
def predict_price(req: PredictRequest):
    bundle = get_model_bundle()
    lookup = get_sim_lookup()
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    cat_cols = bundle["cat_cols"]
    med = lookup["medians"]

    lat, lon = lookup["centroids"].get(
        (req.city_name, req.neighbourhood_cleansed),
        CITY_CENTERS.get(req.city_name, (30.2672, -97.7431)),
    )
    dist_km = float(haversine_km(pd.Series([lat]), pd.Series([lon]), pd.Series([req.city_name])).iloc[0])

    row = {
        "latitude": lat,
        "longitude": lon,
        "accommodates": req.accommodates,
        "bathrooms": req.bathrooms,
        "bedrooms": req.bedrooms,
        "beds": req.beds,
        "amenities_count": max(len(req.amenities) * 4, 8),
        "minimum_nights": req.minimum_nights,
        "availability_30": med["availability_30"],
        "availability_365": med["availability_365"],
        "number_of_reviews": med["number_of_reviews"],
        "reviews_per_month": med["reviews_per_month"],
        "review_scores_rating": med["review_scores_rating"],
        "review_scores_cleanliness": med["review_scores_cleanliness"],
        "review_scores_location": med["review_scores_location"],
        "review_scores_value": med["review_scores_value"],
        "host_response_rate": med["host_response_rate"],
        "host_acceptance_rate": med["host_acceptance_rate"],
        "host_listings_count": med["host_listings_count"],
        "distance_to_center_km": dist_km,
        "guests_per_bedroom": req.accommodates / max(req.bedrooms, 1),
        "is_long_term_stay": int(req.minimum_nights >= 30),
        "has_reviews": 1,
        "host_tenure_years": 4.5,
        "instant_bookable": int(req.instant_bookable),
        "host_is_superhost": int(req.host_is_superhost),
        "host_identity_verified": 1,
        "city_name": req.city_name,
        "room_type": req.room_type,
        "neighbourhood_cleansed": req.neighbourhood_cleansed,
        "property_type_grouped": req.property_type_grouped,
    }
    selected = set(req.amenities)
    for k in AMENITY_PATTERNS:
        row[k] = int(k in selected)

    X_one = pd.DataFrame([row])[feature_names]
    for col in cat_cols:
        cats = lookup["cat_map"].get(col, [])
        val = row[col] if row[col] in cats else (cats[0] if cats else row[col])
        X_one[col] = pd.Categorical([val], categories=cats)

    pred_log = float(model.predict(X_one)[0])
    pred_usd = round(float(np.clip(np.expm1(pred_log), 10.0, 5000.0)), 2)

    contribs = model.predict(X_one, pred_contrib=True)[0][:-1]
    top_idx = np.argsort(np.abs(contribs))[::-1][:7]
    drivers = [
        {
            "feature": feature_names[i],
            "impact_pct": round(float(np.expm1(contribs[i]) * 100.0), 1),
        }
        for i in top_idx
    ]

    gap_usd = gap_pct = tier = None
    if req.asking_price_usd is not None:
        gap_usd = round(req.asking_price_usd - pred_usd, 2)
        gap_pct = round((gap_usd / pred_usd) * 100.0, 1)
        tier = "Overpriced" if gap_pct >= 20 else ("Underpriced" if gap_pct <= -20 else "Fairly Priced")

    return {
        "predicted_price_usd": pred_usd,
        "distance_to_center_km": round(dist_km, 2),
        "price_gap_usd": gap_usd,
        "price_gap_pct": gap_pct,
        "pricing_tier": tier,
        "shap_drivers": drivers,
    }


@app.post("/api/ai/sql")
def run_ai_sql(req: SQLRequest):
    try:
        res = ask_sql_analyst(req.question)
        return {
            "ok": res["ok"],
            "answer": res["answer"],
            "sql": res["sql"],
            "attempts": res["attempts"],
            "columns": list(res["df"].columns),
            "rows": df_to_records(res["df"].head(50)),
            "row_count": len(res["df"]),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/ai/reviews")
def run_ai_reviews(req: ReviewRAGRequest):
    try:
        retriever = get_retriever()
        city = None if req.city in (None, "", "All") else req.city
        tier = None if req.pricing_tier in (None, "", "All") else req.pricing_tier
        hits = retriever.search(req.question, top_k=req.top_k, city=city, pricing_tier=tier)
        answer = synthesize_review_rag(req.question, hits, city=city, pricing_tier=tier)
        return {
            "answer": answer,
            "reviews": df_to_records(hits),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))