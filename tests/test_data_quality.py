import os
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


def test_four_usd_cities_loaded(db_cur):
    db_cur.execute("SELECT COUNT(*), COUNT(*) FILTER (WHERE currency = 'USD') FROM dim_city;")
    total, usd_only = db_cur.fetchone()
    assert total == 4
    assert usd_only == 4


def test_listings_and_hosts_populated(db_cur):
    db_cur.execute("SELECT COUNT(*) FROM dim_listing;")
    listings_cnt = db_cur.fetchone()[0]
    db_cur.execute("SELECT COUNT(*) FROM dim_host;")
    hosts_cnt = db_cur.fetchone()[0]
    assert listings_cnt > 25000
    assert hosts_cnt > 10000


def test_active_listings_prices_valid(db_cur):
    db_cur.execute(
        """
        SELECT COUNT(*) FROM vw_active_listings
        WHERE price_usd IS NULL OR price_usd <= 0 OR price_usd > 5000;
        """
    )
    assert db_cur.fetchone()[0] == 0


def test_no_duplicate_primary_keys(db_cur):
    db_cur.execute("SELECT COUNT(*) - COUNT(DISTINCT listing_id) FROM dim_listing;")
    assert db_cur.fetchone()[0] == 0
    db_cur.execute("SELECT COUNT(*) - COUNT(DISTINCT review_id) FROM fact_reviews;")
    assert db_cur.fetchone()[0] == 0


def test_no_orphan_reviews(db_cur):
    db_cur.execute(
        """
        SELECT COUNT(*) FROM fact_reviews r
        LEFT JOIN dim_listing l ON r.listing_id = l.listing_id
        WHERE l.listing_id IS NULL;
        """
    )
    assert db_cur.fetchone()[0] == 0


def test_coordinates_within_us_bounds(db_cur):
    db_cur.execute(
        """
        SELECT COUNT(*) FROM vw_active_listings
        WHERE latitude NOT BETWEEN 24 AND 50 OR longitude NOT BETWEEN -125 AND -66;
        """
    )
    assert db_cur.fetchone()[0] == 0


def test_reviews_volume_loaded(db_cur):
    db_cur.execute("SELECT COUNT(*) FROM fact_reviews;")
    assert db_cur.fetchone()[0] > 1500000


def test_city_summary_view_returns_all_cities(db_cur):
    db_cur.execute("SELECT COUNT(*) FROM vw_city_summary;")
    assert db_cur.fetchone()[0] == 4