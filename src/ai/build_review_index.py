import os
import re
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import psycopg2
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

RAG_DIR = Path("data/processed/rag")
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
REVIEWS_PER_CITY = 10000  # 40,000 total stratified reviews (~65 MB deployable index)


def get_conn():
    return psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", "5432"),
        dbname=os.getenv("PG_DATABASE", "airbnb_intelligence"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PASSWORD", ""),
    )


def clean_html(text: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fetch_stratified_reviews() -> pd.DataFrame:
    query = f"""
    WITH ranked AS (
        SELECT
            r.review_id,
            r.listing_id,
            r.review_date,
            r.comments,
            v.city_name,
            v.neighbourhood_cleansed,
            v.room_type,
            v.price_usd,
            v.predicted_price_usd,
            v.pricing_tier,
            v.review_scores_rating,
            v.review_scores_cleanliness,
            v.review_scores_value,
            ROW_NUMBER() OVER (
                PARTITION BY v.city_name
                ORDER BY r.review_date DESC, r.review_id DESC
            ) AS rn
        FROM fact_reviews r
        JOIN vw_pricing_intelligence v ON r.listing_id = v.listing_id
        WHERE r.comments IS NOT NULL
          AND LENGTH(r.comments) BETWEEN 80 AND 1200
          AND r.review_date >= '2024-01-01'
    )
    SELECT
        review_id, listing_id, review_date, comments,
        city_name, neighbourhood_cleansed, room_type,
        price_usd, predicted_price_usd, pricing_tier,
        review_scores_rating, review_scores_cleanliness, review_scores_value
    FROM ranked
    WHERE rn <= {REVIEWS_PER_CITY}
    ORDER BY city_name, review_date DESC;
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


def main() -> None:
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"1. Using device: {device} | Model: {EMBED_MODEL_NAME}")

    print(f"2. Fetching up to {REVIEWS_PER_CITY:,} recent substantive reviews per city from PostgreSQL...")
    df = fetch_stratified_reviews()
    df["comments_clean"] = df["comments"].astype(str).map(clean_html)
    df["price_usd"] = df["price_usd"].astype(float)
    df["predicted_price_usd"] = df["predicted_price_usd"].astype(float)
    df["review_date"] = df["review_date"].astype(str)
    print(f"   Fetched {len(df):,} reviews across cities:")
    print(df["city_name"].value_counts().to_string())

    # Enrich text slightly with city + neighbourhood + room type for sharper semantic retrieval
    passages = (
        "City: " + df["city_name"].astype(str)
        + " | Neighbourhood: " + df["neighbourhood_cleansed"].fillna("Unknown").astype(str)
        + " | Room: " + df["room_type"].fillna("Unknown").astype(str)
        + " | Price: $" + df["price_usd"].round(0).astype(int).astype(str)
        + " (" + df["pricing_tier"].astype(str) + ") | Review: "
        + df["comments_clean"]
    ).tolist()

    print("3. Encoding reviews into embeddings...")
    t0 = time.time()
    model = SentenceTransformer(EMBED_MODEL_NAME, device=device)
    embeddings = model.encode(
        passages,
        batch_size=256 if device == "cuda" else 64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")
    elapsed = time.time() - t0
    print(f"   Encoded {len(embeddings):,} embeddings of dim {embeddings.shape[1]} in {elapsed:.1f}s.")

    print("4. Building FAISS cosine-similarity index...")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    index_path = RAG_DIR / "reviews.faiss"
    meta_path = RAG_DIR / "reviews_meta.parquet"
    faiss.write_index(index, str(index_path))
    df.drop(columns=["comments"]).to_parquet(meta_path, index=False)

    idx_mb = index_path.stat().st_size / (1024 * 1024)
    meta_mb = meta_path.stat().st_size / (1024 * 1024)
    print(f"\nDone! Saved FAISS index ({idx_mb:.1f} MB) and metadata ({meta_mb:.1f} MB) to {RAG_DIR}")


if __name__ == "__main__":
    main()