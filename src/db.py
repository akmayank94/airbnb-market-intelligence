import os
from pathlib import Path

import duckdb
import pandas as pd
import psycopg2
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=ROOT_DIR / ".env", override=True)

CLOUD_DB_PATH = ROOT_DIR / "data" / "cloud" / "airbnb_cloud.duckdb"


def get_backend() -> str:
    return os.getenv("DB_BACKEND", "postgres").strip().lower()


def query_df(sql: str, readonly: bool = True) -> pd.DataFrame:
    backend = get_backend()
    if backend == "duckdb":
        if not CLOUD_DB_PATH.exists():
            raise RuntimeError(f"DuckDB cloud file not found at {CLOUD_DB_PATH}")
        con = duckdb.connect(str(CLOUD_DB_PATH), read_only=True)
        try:
            return con.execute(sql).df()
        finally:
            con.close()

    conn = psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", "5432"),
        dbname=os.getenv("PG_DATABASE", "airbnb_intelligence"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PASSWORD", ""),
    )
    try:
        cur = conn.cursor()
        if readonly:
            cur.execute("SET TRANSACTION READ ONLY;")
            cur.execute("SET LOCAL statement_timeout = '10s';")
        cur.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        cur.close()
        if readonly:
            conn.rollback()
        return pd.DataFrame(rows, columns=cols)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_total_review_count() -> int:
    if get_backend() == "duckdb":
        df = query_df("SELECT val_int FROM cloud_meta WHERE key = 'total_reviews';")
        return int(df.iloc[0]["val_int"])
    df = query_df("SELECT COUNT(*) AS n FROM fact_reviews;")
    return int(df.iloc[0]["n"])