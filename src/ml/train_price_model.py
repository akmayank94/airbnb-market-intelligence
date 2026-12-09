import io
import json
import os
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

load_dotenv()

ML_VIEWS_SQL = Path("sql/views/create_ml_views.sql")
MODELS_DIR = Path("models")

# Downtown coordinates for Haversine distance feature
CITY_CENTERS = {
    "Austin": (30.2672, -97.7431),
    "Chicago": (41.8781, -87.6298),
    "Seattle": (47.6062, -122.3321),
    "Boston": (42.3601, -71.0589),
}

# High-signal amenities to extract from amenities_json
AMENITY_PATTERNS = {
    "has_pool": r"pool",
    "has_hot_tub": r"hot tub|jacuzzi",
    "has_gym": r"gym|fitness",
    "has_ac": r"air conditioning|central air",
    "has_parking": r"parking|garage",
    "has_washer_dryer": r"washer|dryer",
    "has_kitchen": r"kitchen",
    "has_workspace": r"workspace",
    "has_ev_charger": r"ev charger",
    "has_view_or_waterfront": r"waterfront|lake access|beachfront|city skyline view|water view",
    "has_patio_balcony": r"patio|balcony",
    "has_pet_friendly": r"pets allowed",
}

FORBIDDEN_LEAKAGE_COLS = {
    "price_usd",
    "estimated_revenue_l365d",
    "predicted_price_usd",
}


def get_conn():
    return psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", "5432"),
        dbname=os.getenv("PG_DATABASE", "airbnb_intelligence"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PASSWORD", ""),
    )


def haversine_km(lat: pd.Series, lon: pd.Series, city: pd.Series) -> pd.Series:
    c_lat = city.map(lambda c: CITY_CENTERS[c][0]).astype(float)
    c_lon = city.map(lambda c: CITY_CENTERS[c][1]).astype(float)
    r = 6371.0
    dlat = np.radians(lat - c_lat)
    dlon = np.radians(lon - c_lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(c_lat)) * np.cos(np.radians(lat)) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def load_data() -> pd.DataFrame:
    query = """
    SELECT
        l.listing_id,
        l.host_id,
        c.city_name,
        c.snapshot_date,
        l.neighbourhood_cleansed,
        l.latitude,
        l.longitude,
        l.property_type,
        l.room_type,
        l.accommodates,
        l.bathrooms,
        l.bedrooms,
        l.beds,
        l.amenities_count,
        l.amenities_json,
        l.price_usd,
        l.minimum_nights,
        l.availability_30,
        l.availability_365,
        l.number_of_reviews,
        l.reviews_per_month,
        l.review_scores_rating,
        l.review_scores_cleanliness,
        l.review_scores_location,
        l.review_scores_value,
        l.instant_bookable,
        h.host_since,
        h.host_is_superhost,
        h.host_identity_verified,
        h.host_response_rate,
        h.host_acceptance_rate,
        h.host_listings_count
    FROM dim_listing l
    JOIN dim_city c ON l.city_id = c.city_id
    JOIN dim_host h ON l.host_id = h.host_id
    WHERE l.is_price_valid = TRUE
    ORDER BY l.listing_id;
    """
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(query)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        cur.close()
        return pd.DataFrame(rows, columns=cols)
    finally:
        conn.close()


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    feat = pd.DataFrame(index=df.index)

    # Numeric property & demand features
    num_cols = [
        "latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds",
        "amenities_count", "minimum_nights", "availability_30", "availability_365",
        "number_of_reviews", "reviews_per_month", "review_scores_rating",
        "review_scores_cleanliness", "review_scores_location", "review_scores_value",
        "host_response_rate", "host_acceptance_rate", "host_listings_count",
    ]
    for col in num_cols:
        feat[col] = pd.to_numeric(df[col], errors="coerce")

    # Derived domain features
    feat["distance_to_center_km"] = haversine_km(feat["latitude"], feat["longitude"], df["city_name"])
    feat["guests_per_bedroom"] = feat["accommodates"] / feat["bedrooms"].fillna(0).clip(lower=1)
    feat["is_long_term_stay"] = (feat["minimum_nights"].fillna(1) >= 30).astype(int)
    feat["has_reviews"] = (feat["number_of_reviews"].fillna(0) > 0).astype(int)

    snap = pd.to_datetime(df["snapshot_date"], errors="coerce")
    hs = pd.to_datetime(df["host_since"], errors="coerce")
    feat["host_tenure_years"] = ((snap - hs).dt.days / 365.25).clip(lower=0)

    # Booleans as 0/1
    for bcol in ["instant_bookable", "host_is_superhost", "host_identity_verified"]:
        feat[bcol] = df[bcol].fillna(False).astype(int)

    # Amenity flags
    amen_lower = df["amenities_json"].fillna("[]").astype(str).str.lower()
    for name, pattern in AMENITY_PATTERNS.items():
        feat[name] = amen_lower.str.contains(pattern, regex=True).astype(int)

    # Categorical features (group rare property types into 'Other')
    top_props = df["property_type"].value_counts().nlargest(15).index
    prop_clean = df["property_type"].where(df["property_type"].isin(top_props), "Other").fillna("Other")

    cat_cols = ["city_name", "room_type", "neighbourhood_cleansed", "property_type_grouped"]
    feat["city_name"] = df["city_name"].astype("category")
    feat["room_type"] = df["room_type"].fillna("Unknown").astype("category")
    feat["neighbourhood_cleansed"] = df["neighbourhood_cleansed"].fillna("Unknown").astype("category")
    feat["property_type_grouped"] = prop_clean.astype("category")

    # Safety assertion: ensure zero leakage columns slipped in
    overlap = set(feat.columns).intersection(FORBIDDEN_LEAKAGE_COLS)
    assert not overlap, f"Leakage columns detected: {overlap}"

    return feat, cat_cols


def compute_oof_baseline(df: pd.DataFrame, splits: list) -> np.ndarray:
    """Out-of-fold hierarchical median baseline: (city, room_type, neighbourhood) -> (city, room_type) -> city."""
    oof_pred = np.zeros(len(df), dtype=float)
    prices = df["price_usd"].astype(float).values

    for tr_idx, va_idx in splits:
        tr = df.iloc[tr_idx]
        va = df.iloc[va_idx]

        m_nb = tr.groupby(["city_name", "room_type", "neighbourhood_cleansed"])["price_usd"].median()
        m_rt = tr.groupby(["city_name", "room_type"])["price_usd"].median()
        m_ct = tr.groupby("city_name")["price_usd"].median()
        global_med = float(np.median(prices[tr_idx]))

        preds = (
            va.set_index(["city_name", "room_type", "neighbourhood_cleansed"]).index.map(m_nb).to_series(index=va.index)
        )
        preds = preds.fillna(va.set_index(["city_name", "room_type"]).index.map(m_rt).to_series(index=va.index))
        preds = preds.fillna(va["city_name"].map(m_ct))
        preds = preds.fillna(global_med)
        oof_pred[va_idx] = preds.astype(float).values

    return oof_pred


def format_top_drivers(contrib_row: np.ndarray, feature_names: list[str], top_k: int = 3) -> str:
    # Exclude final column (base value)
    vals = contrib_row[:-1]
    top_idx = np.argsort(np.abs(vals))[::-1][:top_k]
    parts = []
    for idx in top_idx:
        pct_effect = np.expm1(vals[idx]) * 100.0
        sign = "+" if pct_effect >= 0 else ""
        parts.append(f"{feature_names[idx]} ({sign}{pct_effect:.0f}%)")
    return ", ".join(parts)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae_usd": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "medae_usd": round(float(median_absolute_error(y_true, y_pred)), 2),
        "rmse_usd": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "mape_pct": round(float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0), 2),
        "r2_log": round(float(r2_score(np.log1p(y_true), np.log1p(np.clip(y_pred, 1, None)))), 4),
    }


def write_predictions_to_db(pred_df: pd.DataFrame) -> None:
    conn = get_conn()
    conn.autocommit = False
    cur = conn.cursor()
    try:
        cur.execute(ML_VIEWS_SQL.read_text(encoding="utf-8"))
        buf = io.StringIO()
        pred_df.to_csv(buf, index=False, na_rep="\\N")
        buf.seek(0)
        cols = ", ".join(pred_df.columns)
        cur.copy_expert(
            f"COPY fact_listing_predictions ({cols}) FROM STDIN WITH (FORMAT csv, HEADER true, NULL '\\N')",
            buf,
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Loading active priced listings from PostgreSQL...")
    df = load_data()
    df["price_usd"] = df["price_usd"].astype(float)
    print(f"   Loaded {len(df):,} active listings across {df['host_id'].nunique():,} unique hosts.")

    print("2. Engineering leak-free features...")
    X, cat_cols = build_features(df)
    y_usd = df["price_usd"].values
    y_log = np.log1p(y_usd)
    groups = df["host_id"].values
    feature_names = list(X.columns)

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X, y_log, groups=groups))

    print("3. Evaluating GroupKFold baseline (City + Room Type + Neighbourhood Median)...")
    oof_base = compute_oof_baseline(df, splits)
    base_metrics = evaluate(y_usd, oof_base)
    print(f"   Baseline -> {base_metrics}")

    print("4. Training 5-fold GroupKFold LightGBM on log1p(price_usd) + computing TreeSHAP...")
    oof_lgb_log = np.zeros(len(df), dtype=float)
    oof_drivers = [""] * len(df)
    shap_abs_sum = np.zeros(len(feature_names), dtype=float)

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "n_estimators": 1500,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    best_iters = []
    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y_log[tr_idx], y_log[va_idx]

        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best_iters.append(model.best_iteration_)
        preds_log = model.predict(X_va)
        oof_lgb_log[va_idx] = preds_log

        # Exact TreeSHAP contributions for unseen validation fold
        contribs = model.predict(X_va, pred_contrib=True)
        shap_abs_sum += np.abs(contribs[:, :-1]).sum(axis=0)
        for local_i, global_i in enumerate(va_idx):
            oof_drivers[global_i] = format_top_drivers(contribs[local_i], feature_names)

        fold_metrics = evaluate(y_usd[va_idx], np.expm1(preds_log))
        print(f"   Fold {fold} (iter={model.best_iteration_}): MAE=${fold_metrics['mae_usd']}, MedAE=${fold_metrics['medae_usd']}, R2_log={fold_metrics['r2_log']}")

    oof_lgb_usd = np.clip(np.expm1(oof_lgb_log), 10.0, 5000.0)
    lgb_metrics = evaluate(y_usd, oof_lgb_usd)
    print(f"\n   LightGBM OOF -> {lgb_metrics}")

    # Train final model on full dataset using median best_iteration for live inference
    final_iters = int(np.median(best_iters))
    final_params = {**params, "n_estimators": final_iters}
    final_model = lgb.LGBMRegressor(**final_params)
    final_model.fit(X, y_log, categorical_feature=cat_cols)

    # Save model & global SHAP feature importance
    joblib.dump(
        {"model": final_model, "feature_names": feature_names, "cat_cols": cat_cols},
        MODELS_DIR / "lgbm_price_model.joblib",
    )

    fi_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap_log": np.round(shap_abs_sum / len(df), 5),
    }).sort_values("mean_abs_shap_log", ascending=False)
    fi_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)

    # Build out-of-fold fair-value table for PostgreSQL
    price_gap_usd = np.round(y_usd - oof_lgb_usd, 2)
    price_gap_pct = np.round((price_gap_usd / oof_lgb_usd) * 100.0, 2)
    tiers = np.where(
        price_gap_pct >= 20.0,
        "Overpriced",
        np.where(price_gap_pct <= -20.0, "Underpriced", "Fairly Priced"),
    )

    pred_df = pd.DataFrame({
        "listing_id": df["listing_id"].astype("Int64"),
        "actual_price_usd": np.round(y_usd, 2),
        "predicted_price_usd": np.round(oof_lgb_usd, 2),
        "price_gap_usd": price_gap_usd,
        "price_gap_pct": price_gap_pct,
        "pricing_tier": tiers,
        "top_price_drivers": oof_drivers,
    })

    print("5. Writing out-of-fold predictions & SHAP drivers to PostgreSQL...")
    write_predictions_to_db(pred_df)

    # Save verified metrics JSON
    metrics_payload = {
        "n_listings": int(len(df)),
        "n_unique_hosts": int(df["host_id"].nunique()),
        "n_features": int(len(feature_names)),
        "cv_strategy": "5-fold GroupKFold(host_id)",
        "final_n_estimators": final_iters,
        "baseline": base_metrics,
        "lightgbm": lgb_metrics,
        "mae_improvement_pct": round((1 - lgb_metrics["mae_usd"] / base_metrics["mae_usd"]) * 100.0, 2),
        "rmse_improvement_pct": round((1 - lgb_metrics["rmse_usd"] / base_metrics["rmse_usd"]) * 100.0, 2),
        "pricing_tier_counts": pred_df["pricing_tier"].value_counts().to_dict(),
        "top_10_shap_features": fi_df.head(10).to_dict(orient="records"),
    }
    (MODELS_DIR / "ml_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\nPhase 3 Complete!")
    print(f"MAE improvement vs baseline : {metrics_payload['mae_improvement_pct']}%")
    print(f"RMSE improvement vs baseline: {metrics_payload['rmse_improvement_pct']}%")
    print(f"Pricing tiers               : {metrics_payload['pricing_tier_counts']}")
    print("\nTop 8 Global SHAP Price Drivers:")
    print(fi_df.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
