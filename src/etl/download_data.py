import json
import re
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

INSIDE_AIRBNB_URL = "https://insideairbnb.com/get-the-data/"
RAW_DIR = Path("data/raw")
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AirbnbMarketIntelligence/1.0)"}

CITIES = {
    "austin": "united-states/tx/austin",
    "chicago": "united-states/il/chicago",
    "seattle": "united-states/wa/seattle",
    "boston": "united-states/ma/boston",
}


def find_latest_urls() -> dict:
    """Scrape Inside Airbnb to find the latest snapshot URLs for each target city."""
    print(f"Fetching latest dataset links from {INSIDE_AIRBNB_URL} ...")
    resp = requests.get(INSIDE_AIRBNB_URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    hrefs = [a["href"] for a in soup.find_all("a", href=True)]

    results = {}
    for city, city_path in CITIES.items():
        pattern = re.compile(
            rf"https?://data\.insideairbnb\.com/{re.escape(city_path)}/(\d{{4}}-\d{{2}}-\d{{2}})/data/(listings|reviews)\.csv\.gz$"
        )
        snapshots = {}
        for href in hrefs:
            match = pattern.match(href)
            if match:
                snap_date, file_kind = match.groups()
                snapshots.setdefault(snap_date, {})[file_kind] = href

        # Pick the latest snapshot date that has both listings and reviews
        complete_dates = [
            d for d, files in snapshots.items()
            if "listings" in files and "reviews" in files
        ]
        if not complete_dates:
            raise RuntimeError(f"Could not find listings & reviews URLs for {city}")

        latest_date = max(complete_dates)
        results[city] = {
            "snapshot_date": latest_date,
            "listings_url": snapshots[latest_date]["listings"],
            "reviews_url": snapshots[latest_date]["reviews"],
        }

    return results


def download_file(url: str, dest: Path) -> None:
    """Stream-download a file if it does not already exist."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] Already exists: {dest}")
        return

    with requests.get(url, headers=HEADERS, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=f"  {dest.parent.name}/{dest.name}",
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def profile_raw_files(manifest: dict) -> dict:
    """Verify downloaded files and record row counts and column lists."""
    print("\nProfiling downloaded raw files...")
    for city, info in manifest.items():
        city_dir = RAW_DIR / city
        listings_path = city_dir / "listings.csv.gz"
        reviews_path = city_dir / "reviews.csv.gz"

        listings_df = pd.read_csv(listings_path, low_memory=False)
        reviews_df = pd.read_csv(reviews_path, low_memory=False)

        info["listings_rows"] = int(len(listings_df))
        info["listings_cols"] = int(len(listings_df.columns))
        info["reviews_rows"] = int(len(reviews_df))
        info["reviews_cols"] = int(len(reviews_df.columns))
        info["listings_columns"] = list(listings_df.columns)
        info["reviews_columns"] = list(reviews_df.columns)
        info["missing_price_rows"] = int(listings_df["price"].isna().sum()) if "price" in listings_df.columns else -1

        print(
            f"  {city.title():8s} | snapshot={info['snapshot_date']} | "
            f"listings={info['listings_rows']:,} ({info['listings_cols']} cols, missing_price={info['missing_price_rows']:,}) | "
            f"reviews={info['reviews_rows']:,} ({info['reviews_cols']} cols)"
        )

    return manifest


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = find_latest_urls()

    for city, info in manifest.items():
        print(f"\nDownloading {city.title()} (snapshot {info['snapshot_date']})...")
        download_file(info["listings_url"], RAW_DIR / city / "listings.csv.gz")
        download_file(info["reviews_url"], RAW_DIR / city / "reviews.csv.gz")

    manifest = profile_raw_files(manifest)

    manifest_path = RAW_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone! Saved metadata manifest to {manifest_path}")


if __name__ == "__main__":
    main()