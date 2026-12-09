import os
import re
from typing import Any, Optional

import pandas as pd
import psycopg2
from dotenv import load_dotenv
from google import genai

# load_dotenv()
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)


SCHEMA_CONTEXT = """
You are a senior PostgreSQL data analyst for an Airbnb Market Intelligence warehouse covering 4 US cities (Austin, Chicago, Seattle, Boston) in USD.

Available views and tables (prefer vw_pricing_intelligence and vw_city_summary whenever possible):

1. vw_pricing_intelligence (27,435 active valid-priced USD listings with ML fair-value predictions):
   - listing_id (BIGINT), city_name (VARCHAR: 'Austin', 'Chicago', 'Seattle', 'Boston'), state_code (VARCHAR)
   - host_id (BIGINT), host_name (TEXT), host_is_superhost (BOOLEAN), host_identity_verified (BOOLEAN)
   - host_response_rate (NUMERIC), host_acceptance_rate (NUMERIC), host_listings_count (INTEGER)
   - listing_name (TEXT), neighbourhood_cleansed (TEXT), property_type (TEXT), room_type (VARCHAR: 'Entire home/apt', 'Private room', 'Shared room', 'Hotel room')
   - accommodates (INTEGER), bathrooms (NUMERIC), bedrooms (INTEGER), beds (INTEGER), amenities_count (INTEGER)
   - price_usd (NUMERIC), minimum_nights (INTEGER), availability_30 (INTEGER), availability_365 (INTEGER)
   - number_of_reviews (INTEGER), reviews_per_month (NUMERIC)
   - review_scores_rating, review_scores_accuracy, review_scores_cleanliness, review_scores_communication, review_scores_location, review_scores_value (NUMERIC, 0-5 scale)
   - instant_bookable (BOOLEAN)
   - predicted_price_usd (NUMERIC: LightGBM fair-value price), price_gap_usd (NUMERIC: actual - predicted), price_gap_pct (NUMERIC)
   - pricing_tier (VARCHAR: 'Underpriced', 'Fairly Priced', 'Overpriced'), top_price_drivers (TEXT)

2. vw_city_summary (4 rows, one per city):
   - city_name, snapshot_date, total_listings, priced_listings, median_price_usd, avg_price_usd, superhost_pct, avg_rating, total_reported_reviews

3. fact_reviews (2.11M+ reviews):
   - review_id, listing_id, city_id, review_date, reviewer_id, reviewer_name, comments

4. dim_city (city_id, city_name, state_code, currency, snapshot_date)

Rules:
- Output ONLY a single valid PostgreSQL SELECT (or WITH ... SELECT) query. No markdown, no explanations.
- Use ROUND(..., 2) on numeric aggregates and cast PERCENTILE_CONT(...) to ::numeric before ROUND.
- Always filter out NULLs when ordering DESC (e.g., NULLS LAST) and include LIMIT 25 unless aggregating <= 25 rows.
"""

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|COPY|EXECUTE|CALL|DO|PG_SLEEP|PG_TERMINATE_BACKEND)\b",
    re.IGNORECASE,
)


def get_conn():
    return psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", "5432"),
        dbname=os.getenv("PG_DATABASE", "airbnb_intelligence"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PASSWORD", ""),
    )


def get_genai_client() -> tuple[genai.Client, str]:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError("Missing valid LLM_API_KEY in .env")
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    return genai.Client(api_key=api_key), model_name


def clean_sql_output(raw_text: str) -> str:
    text = raw_text.strip()
    text = re.sub(r"^```(?:sql)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip().rstrip(";").strip()


def validate_sql(sql: str) -> str:
    """Strict application-level read-only guardrail."""
    cleaned = clean_sql_output(sql)
    if not cleaned:
        raise ValueError("Empty SQL query.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        raise ValueError("Only SELECT or WITH read-only queries are allowed.")
    match = FORBIDDEN_SQL_PATTERN.search(cleaned)
    if match:
        raise ValueError(f"Blocked unsafe SQL keyword: {match.group(1).upper()}")
    if not re.search(r"\bLIMIT\s+\d+", cleaned, flags=re.IGNORECASE):
        cleaned = f"{cleaned}\nLIMIT 100"
    return cleaned


def run_readonly_sql(sql: str) -> pd.DataFrame:
    """Execute validated SQL inside a PostgreSQL READ ONLY transaction with timeout."""
    safe_sql = validate_sql(sql)
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("SET TRANSACTION READ ONLY;")
        cur.execute("SET LOCAL statement_timeout = '10s';")
        cur.execute(safe_sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        cur.close()
        conn.rollback()
        return pd.DataFrame(rows, columns=cols)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def ask_sql_analyst(question: str) -> dict[str, Any]:
    """Generate SQL from plain English, execute safely with 1 retry, and summarize."""
    client, model_name = get_genai_client()

    prompt = f"{SCHEMA_CONTEXT}\nUser question: {question}\nSQL:"
    resp = client.models.generate_content(model=model_name, contents=prompt)
    sql = clean_sql_output(resp.text)

    error_msg = None
    df = None
    attempts = 0

    for attempt in range(2):
        attempts = attempt + 1
        try:
            safe_sql = validate_sql(sql)
            df = run_readonly_sql(safe_sql)
            sql = safe_sql
            error_msg = None
            break
        except Exception as exc:
            error_msg = str(exc)
            if attempt == 0:
                fix_prompt = (
                    f"{SCHEMA_CONTEXT}\n"
                    f"User question: {question}\n"
                    f"Previous SQL failed:\n{sql}\n"
                    f"Error: {error_msg}\n"
                    f"Write a corrected single read-only PostgreSQL SELECT query:"
                )
                fix_resp = client.models.generate_content(model=model_name, contents=fix_prompt)
                sql = clean_sql_output(fix_resp.text)

    if error_msg is not None or df is None:
        return {"ok": False, "sql": sql, "df": pd.DataFrame(), "answer": f"Query failed: {error_msg}", "attempts": attempts}

    preview_csv = df.head(20).to_csv(index=False)
    summary_prompt = (
        "You are a concise, accurate business data analyst.\n"
        f"User question: {question}\n"
        f"Executed SQL:\n{sql}\n"
        f"Query results ({len(df)} rows returned, showing up to 20):\n{preview_csv}\n\n"
        "Answer the user's question in 2-4 clear sentences using ONLY the numbers in the query results. "
        "Do not invent numbers or mention internal table names."
    )
    ans_resp = client.models.generate_content(model=model_name, contents=summary_prompt)
    return {
        "ok": True,
        "sql": sql,
        "df": df,
        "answer": ans_resp.text.strip(),
        "attempts": attempts,
    }


def synthesize_review_rag(
    question: str,
    hits: pd.DataFrame,
    city: Optional[str] = None,
    pricing_tier: Optional[str] = None,
) -> str:
    """Synthesize a grounded, cited answer from retrieved guest reviews."""
    if hits.empty:
        return "No matching guest reviews were found for those filters."

    client, model_name = get_genai_client()
    context_lines = []
    for i, row in hits.iterrows():
        context_lines.append(
            f"[Review {i+1}] City: {row['city_name']} | Neighbourhood: {row['neighbourhood_cleansed']} | "
            f"Room: {row['room_type']} | Price: ${row['price_usd']:.0f} ({row['pricing_tier']}) | "
            f"Date: {row['review_date']} | Text: {row['comments_clean']}"
        )
    context_block = "\n".join(context_lines)

    prompt = (
        "You are an Airbnb Market Intelligence Analyst. Answer the user's question using ONLY the retrieved guest reviews below.\n"
        f"Active filters: City={city or 'All'}, Pricing Tier={pricing_tier or 'All'}\n"
        f"Question: {question}\n\n"
        f"Retrieved Guest Reviews:\n{context_block}\n\n"
        "Instructions:\n"
        "- Summarize the main themes clearly in 3-5 bullet points.\n"
        "- MANDATORY: Every single bullet point MUST include at least one exact citation tag in the format [Review 1], [Review 2], etc.\n"
        "- Write separate tags like [Review 1] [Review 3] instead of grouping them like [Reviews 1-3] or [1, 3].\n"
        "- Do not invent claims that are not in the reviews."

    )
    resp = client.models.generate_content(model=model_name, contents=prompt)
    return resp.text.strip()