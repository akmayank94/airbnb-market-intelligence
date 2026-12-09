import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv

load_dotenv()

RAW_DIR = Path("data/raw")
SCHEMA_SQL = Path("sql/schema/create_star_schema.sql")
VIEWS_SQL = Path("sql/views/create_views.sql")

CITY_META = {
    "austin": ("Austin", "TX"),
    "chicago": ("Chicago", "IL"),
    "seattle": ("Seattle", "WA"),
    "boston": ("Boston", "MA"),
}

MAX_VALID_PRICE_USD = 5000.0


def get_conn():
    return psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", "5432"),
        dbname=os.getenv("PG_DATABASE", "airbnb_intelligence"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PASSWORD", ""),
    )


def clean_text(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.replace("\x00", "", regex=False)
        .str.strip()
    )


def parse_bool(series: pd.Series) -> pd.Series:
    return series.map({"t": True, "f": False, True: True, False: False})


def parse_pct(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype("string").str.replace("%", "", regex=False).str.strip(),
        errors="coerce",
    )


def parse_price(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="coerce",
    )


def parse_bathrooms(df: pd.DataFrame) -> pd.Series:
    baths = pd.to_numeric(df.get("bathrooms"), errors="coerce")
    if "bathrooms_text" in df.columns:
        txt = df["bathrooms_text"].astype("string").str.lower()
        extracted = pd.to_numeric(txt.str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
        half_mask = txt.str.contains("half", na=False) & extracted.isna()
        extracted = extracted.mask(half_mask, 0.5)
        baths = baths.fillna(extracted)
    return baths.round(1)


def parse_amenities(series: pd.Series):
    counts = []
    cleaned = []
    for val in series:
        if pd.isna(val):
            counts.append(0)
            cleaned.append("[]")
            continue
        try:
            items = json.loads(val)
            if isinstance(items, list):
                counts.append(len(items))
                cleaned.append(json.dumps(items, ensure_ascii=False))
                continue
        except Exception:
            pass
        counts.append(0)
        cleaned.append("[]")
    return pd.Series(counts, dtype="Int64"), pd.Series(cleaned, dtype="string")


def to_nullable_int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").round().astype("Int64")


def copy_df(cur, df: pd.DataFrame, table_name: str) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=False, na_rep="\\N")
    buf.seek(0)
    cols = ", ".join(df.columns)
    sql = f"COPY {table_name} ({cols}) FROM STDIN WITH (FORMAT csv, HEADER true, NULL '\\N')"
    cur.copy_expert(sql, buf)


def main() -> None:
    manifest = json.loads((RAW_DIR / "manifest.json").read_text(encoding="utf-8"))

    conn = get_conn()
    conn.autocommit = False
    cur = conn.cursor()

    try:
        print("1. Creating star schema tables and indexes...")
        cur.execute(SCHEMA_SQL.read_text(encoding="utf-8"))

        print("2. Loading dim_city...")
        city_id_map = {}
        for slug, (city_name, state_code) in CITY_META.items():
            snap_date = manifest[slug]["snapshot_date"]
            cur.execute(
                """
                INSERT INTO dim_city (city_name, state_code, currency, snapshot_date)
                VALUES (%s, %s, 'USD', %s)
                RETURNING city_id
                """,
                (city_name, state_code, snap_date),
            )
            city_id_map[slug] = cur.fetchone()[0]

        print("3. Reading and cleaning listings across all 4 cities...")
        listing_frames = []
        host_frames = []

        for slug in CITY_META:
            df = pd.read_csv(RAW_DIR / slug / "listings.csv.gz", low_memory=False)
            df["city_id"] = city_id_map[slug]
            df["price_usd"] = parse_price(df["price"])
            df["is_price_valid"] = (
                df["price_usd"].notna()
                & (df["price_usd"] > 0)
                & (df["price_usd"] <= MAX_VALID_PRICE_USD)
            )

            amenities_count, amenities_json = parse_amenities(df["amenities"])

            hosts = pd.DataFrame({
                "host_id": to_nullable_int(df["host_id"]),
                "host_name": clean_text(df["host_name"]),
                "host_since": pd.to_datetime(df["host_since"], errors="coerce").dt.strftime("%Y-%m-%d"),
                "host_response_time": clean_text(df["host_response_time"]),
                "host_response_rate": parse_pct(df["host_response_rate"]),
                "host_acceptance_rate": parse_pct(df["host_acceptance_rate"]),
                "host_is_superhost": parse_bool(df["host_is_superhost"]),
                "host_has_profile_pic": parse_bool(df["host_has_profile_pic"]),
                "host_identity_verified": parse_bool(df["host_identity_verified"]),
                "host_listings_count": to_nullable_int(df["calculated_host_listings_count"]),
            })
            host_frames.append(hosts)

            listings = pd.DataFrame({
                "listing_id": to_nullable_int(df["id"]),
                "city_id": df["city_id"].astype("Int64"),
                "host_id": to_nullable_int(df["host_id"]),
                "name": clean_text(df["name"]),
                "neighbourhood_cleansed": clean_text(df["neighbourhood_cleansed"]),
                "latitude": pd.to_numeric(df["latitude"], errors="coerce"),
                "longitude": pd.to_numeric(df["longitude"], errors="coerce"),
                "property_type": clean_text(df["property_type"]),
                "room_type": clean_text(df["room_type"]),
                "accommodates": to_nullable_int(df["accommodates"]),
                "bathrooms": parse_bathrooms(df),
                "bedrooms": to_nullable_int(df["bedrooms"]),
                "beds": to_nullable_int(df["beds"]),
                "amenities_count": amenities_count,
                "amenities_json": amenities_json,
                "price_usd": df["price_usd"].round(2),
                "is_price_valid": df["is_price_valid"],
                "minimum_nights": to_nullable_int(df["minimum_nights"]),
                "maximum_nights": to_nullable_int(df["maximum_nights"]),
                "availability_30": to_nullable_int(df["availability_30"]),
                "availability_365": to_nullable_int(df["availability_365"]),
                "number_of_reviews": to_nullable_int(df["number_of_reviews"]),
                "reviews_per_month": pd.to_numeric(df["reviews_per_month"], errors="coerce").round(2),
                "review_scores_rating": pd.to_numeric(df["review_scores_rating"], errors="coerce").round(2),
                "review_scores_accuracy": pd.to_numeric(df["review_scores_accuracy"], errors="coerce").round(2),
                "review_scores_cleanliness": pd.to_numeric(df["review_scores_cleanliness"], errors="coerce").round(2),
                "review_scores_checkin": pd.to_numeric(df["review_scores_checkin"], errors="coerce").round(2),
                "review_scores_communication": pd.to_numeric(df["review_scores_communication"], errors="coerce").round(2),
                "review_scores_location": pd.to_numeric(df["review_scores_location"], errors="coerce").round(2),
                "review_scores_value": pd.to_numeric(df["review_scores_value"], errors="coerce").round(2),
                "instant_bookable": parse_bool(df["instant_bookable"]),
                "estimated_occupancy_l365d": to_nullable_int(df["estimated_occupancy_l365d"]) if "estimated_occupancy_l365d" in df.columns else pd.Series(pd.NA, index=df.index, dtype="Int64"),
                "estimated_revenue_l365d": pd.to_numeric(df["estimated_revenue_l365d"], errors="coerce").round(2) if "estimated_revenue_l365d" in df.columns else np.nan,
            })
            listing_frames.append(listings)

        all_hosts = (
            pd.concat(host_frames, ignore_index=True)
            .dropna(subset=["host_id"])
            .drop_duplicates(subset=["host_id"], keep="first")
        )
        all_listings = (
            pd.concat(listing_frames, ignore_index=True)
            .dropna(subset=["listing_id", "host_id"])
            .drop_duplicates(subset=["listing_id"], keep="first")
        )

        print(f"   Loading dim_host ({len(all_hosts):,} unique hosts)...")
        copy_df(cur, all_hosts, "dim_host")

        print(f"   Loading dim_listing ({len(all_listings):,} listings; {int(all_listings['is_price_valid'].sum()):,} valid priced)...")
        copy_df(cur, all_listings, "dim_listing")

        valid_listing_ids = set(all_listings["listing_id"].tolist())

        print("4. Loading fact_reviews via PostgreSQL COPY...")
        seen_review_ids = set()
        total_loaded_reviews = 0
        total_dropped_orphans = 0
        total_dropped_dups = 0

        for slug in CITY_META:
            rev = pd.read_csv(RAW_DIR / slug / "reviews.csv.gz", low_memory=False)
            rev["review_id"] = to_nullable_int(rev["id"])
            rev["listing_id"] = to_nullable_int(rev["listing_id"])
            rev = rev.dropna(subset=["review_id", "listing_id"])

            before_orphan = len(rev)
            rev = rev[rev["listing_id"].isin(valid_listing_ids)]
            total_dropped_orphans += before_orphan - len(rev)

            before_dup = len(rev)
            rev = rev.drop_duplicates(subset=["review_id"], keep="first")
            rev = rev[~rev["review_id"].isin(seen_review_ids)]
            total_dropped_dups += before_dup - len(rev)
            seen_review_ids.update(rev["review_id"].tolist())

            out = pd.DataFrame({
                "review_id": rev["review_id"],
                "listing_id": rev["listing_id"],
                "city_id": pd.Series(city_id_map[slug], index=rev.index, dtype="Int64"),
                "review_date": pd.to_datetime(rev["date"], errors="coerce").dt.strftime("%Y-%m-%d"),
                "reviewer_id": to_nullable_int(rev["reviewer_id"]),
                "reviewer_name": clean_text(rev["reviewer_name"]),
                "comments": clean_text(rev["comments"]),
            })
            copy_df(cur, out, "fact_reviews")
            total_loaded_reviews += len(out)
            print(f"   {slug.title():8s}: loaded {len(out):,} reviews")

        print("5. Creating analytics views...")
        cur.execute(VIEWS_SQL.read_text(encoding="utf-8"))

        conn.commit()
        print("\nETL Complete! Summary from vw_city_summary:")
        cur.execute("SELECT * FROM vw_city_summary;")
        cols = [d[0] for d in cur.description]
        summary_df = pd.DataFrame(cur.fetchall(), columns=cols)
        print(summary_df.to_string(index=False))
        print(
            f"\nReviews loaded: {total_loaded_reviews:,} | "
            f"Orphans dropped: {total_dropped_orphans:,} | "
            f"Duplicates dropped: {total_dropped_dups:,}"
        )
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    main()