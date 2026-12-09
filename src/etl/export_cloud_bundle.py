import os
from decimal import Decimal
from pathlib import Path

import duckdb
import pandas as pd
import psycopg2
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(dotenv_path=ROOT_DIR / ".env", override=True)

OUT_DIR = ROOT_DIR / "data" / "cloud"
OUT_DB = OUT_DIR / "airbnb_cloud.duckdb"


def pg_query(sql: str) -> pd.DataFrame:
    conn = psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", "5432"),
        dbname=os.getenv("PG_DATABASE", "airbnb_intelligence"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PASSWORD", ""),
    )
    try:
        cur = conn.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        cur.close()
        df = pd.DataFrame(rows, columns=cols)
        # Convert PostgreSQL Decimal objects to native float for clean DuckDB types
        for col in df.columns:
            if df[col].dtype == "object":
                sample = df[col].dropna().head(5)
                if len(sample) > 0 and all(isinstance(x, Decimal) for x in sample):
                    df[col] = df[col].astype(float)
        return df
    finally:
        conn.close()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_DB.exists():
        OUT_DB.unlink()

    print("1. Exporting tables and views from local PostgreSQL...")
    vw_pricing = pg_query("SELECT * FROM vw_pricing_intelligence;")
    vw_city = pg_query("SELECT * FROM vw_city_summary;")
    dim_city = pg_query("SELECT * FROM dim_city;")
    reviews_monthly = pg_query(
        """
        SELECT
            c.city_name,
            EXTRACT(YEAR FROM r.review_date)::INTEGER AS review_year,
            EXTRACT(MONTH FROM r.review_date)::INTEGER AS review_month,
            COUNT(*)::BIGINT AS review_count
        FROM fact_reviews r
        JOIN dim_city c ON r.city_id = c.city_id
        WHERE r.review_date IS NOT NULL
        GROUP BY c.city_name, review_year, review_month
        ORDER BY c.city_name, review_year, review_month;
        """
    )
    total_reviews = int(pg_query("SELECT COUNT(*) AS n FROM fact_reviews;").iloc[0]["n"])
    cloud_meta = pd.DataFrame([{"key": "total_reviews", "val_int": total_reviews}])

    print("2. Writing compact read-only DuckDB cloud warehouse...")
    con = duckdb.connect(str(OUT_DB))
    con.register("df_pricing", vw_pricing)
    con.execute("CREATE TABLE vw_pricing_intelligence AS SELECT * FROM df_pricing;")
    con.execute("CREATE VIEW vw_active_listings AS SELECT * FROM vw_pricing_intelligence;")

    con.register("df_city_sum", vw_city)
    con.execute("CREATE TABLE vw_city_summary AS SELECT * FROM df_city_sum;")

    con.register("df_dim_city", dim_city)
    con.execute("CREATE TABLE dim_city AS SELECT * FROM df_dim_city;")

    con.register("df_rev_monthly", reviews_monthly)
    con.execute("CREATE TABLE fact_reviews_monthly AS SELECT * FROM df_rev_monthly;")

    con.register("df_meta", cloud_meta)
    con.execute("CREATE TABLE cloud_meta AS SELECT * FROM df_meta;")
    con.close()

    size_mb = OUT_DB.stat().st_size / (1024 * 1024)
    print(f"\nDone! Exported {OUT_DB} ({size_mb:.2f} MB)")
    print(f"  vw_pricing_intelligence : {len(vw_pricing):,} rows")
    print(f"  vw_city_summary         : {len(vw_city):,} rows")
    print(f"  fact_reviews_monthly    : {len(reviews_monthly):,} rows (covers {total_reviews:,} total reviews)")


if __name__ == "__main__":
    main()