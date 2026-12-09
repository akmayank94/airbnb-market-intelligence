## Phase 0 — Environment & Setup Verification
- Status: Passed
- Python version: 3.10.11
- Virtual environment: `.venv` active (`pip 26.3`)
- GPU availability: NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB)
- PostgreSQL status: Installed locally (`airbnb_intelligence` database created)

## Phase 1 — ETL Ingestion & Data Quality Gate
- Status: Passed (8/8 `pytest` checks passed)
- Source: Inside Airbnb September 2026 snapshots (USD-only US markets)

| City | Snapshot Date | Total Listings | Valid Priced | Median Price (USD) | Avg Price (USD) | Superhost % | Avg Rating | Loaded Reviews |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Austin | 2026-09-17 | 11,111 | 9,984 | \$229.60 | \$337.13 | 49.6% | 4.83 | 652,079 |
| Chicago | 2026-09-19 | 8,695 | 7,446 | \$208.76 | \$287.86 | 47.6% | 4.77 | 561,604 |
| Seattle | 2026-09-20 | 7,657 | 6,519 | \$225.00 | \$269.51 | 54.2% | 4.81 | 632,933 |
| Boston | 2026-09-19 | 4,368 | 3,486 | \$253.33 | \$315.16 | 39.0% | 4.75 | 266,845 |
| **Total** | **Sep 2026** | **31,831** | **27,435** | **—** | **—** | **—** | **—** | **2,113,461** |

- Unique hosts loaded (`dim_host`): 14,488
- Data quality actions: 4,363 missing-price listings + 33 extreme price outliers flagged (`is_price_valid = FALSE`); 11,071 duplicate review IDs removed; 0 orphan reviews.
- Key EDA finding: Average price is substantially higher than median price in all 4 cities (e.g., Austin \$337.13 avg vs. \$229.60 median), confirming strong right-skew from luxury listings—meaning our Phase 3 price model should train on `log1p(price_usd)`.

## Phase 3 — Nightly Price Prediction & Fair-Value Engine
- Status: Passed (14/14 total `pytest` checks passed: 8 data quality + 6 ML)
- Validation: 5-fold `GroupKFold(host_id)` on 27,435 active listings (12,911 unique hosts)

| Model | MAE (USD) | MedAE (USD) | RMSE (USD) | MAPE (%) | Log $R^2$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hierarchical Median Baseline | \$152.04 | \$81.73 | \$313.68 | 54.64% | 0.2636 |
| **LightGBM (`log1p` target)** | **\$90.71** | **\$42.45** | **\$209.64** | **28.86%** | **0.7499** |
| **Improvement** | **-40.34%** | **-48.06%** | **-33.17%** | **-25.78 pts** | **+0.4863** |

- Fair-Value Pricing Tiers (`fact_listing_predictions`):
  - `Fairly Priced` (within ±20%): 13,599 listings (49.6%)
  - `Overpriced` (`>= +20%`): 6,951 listings (25.3%)
  - `Underpriced` (`<= -20%`): 6,885 listings (25.1%)
- Top 5 Global SHAP Price Drivers (`mean_abs_shap_log`):
  1. `accommodates` (0.18818)
  2. `minimum_nights` (0.17950)
  3. `neighbourhood_cleansed` (0.12918)
  4. `property_type_grouped` (0.12021)
  5. `bedrooms` (0.08826)


## Phase 4 — AI Copilot & Automated Evaluation Suite
- Status: Passed (20/20 automated eval cases)
- Embedding model: `BAAI/bge-small-en-v1.5` (384-dim, RTX 4050 CUDA)
- Vector store: 40,000 stratified recent reviews (10,000 per city; `58.6 MB` FAISS index + `7.2 MB` Parquet metadata = `65.8 MB` total)
- LLM model: `gemini-3.5-flash-lite` via `google-genai`

| Evaluation Category | Run 1 (Initial Prompt) | Run 2 (After Citation Prompt Fix) |
| :--- | ---: | ---: |
| SQL Safety Guardrail Block Rate | 8/8 (100.0%) | **8/8 (100.0%)** |
| Text-to-SQL Execution Accuracy (Attempt 1) | 8/8 (100.0%) | **8/8 (100.0%)** |
| Review RAG Grounded Citation Pass Rate | 2/4 (50.0%) | **4/4 (100.0%)** |
| **Overall Automated Eval Score** | **18/20 (90.0%)** | **20/20 (100.0%)** |

- RAG Retrieval Similarity (4 benchmark queries): `0.722` to `0.758` mean cosine similarity, with `8` to `14` verified inline `[Review N]` citations per answer.

## Phase 5A — FastAPI Backend & Dark-Mode Web UI
- Status: Passed (18/18 total `pytest` checks passed: 8 data quality + 6 ML + 4 FastAPI API)
- Live local app verified at `http://127.0.0.1:8000` (Swagger docs at `/docs`):
  - **Market Overview:** 27,435 active priced listings, 2.11M reviews, `$90.71` MAE (`-40.34%` vs. baseline), `20/20` AI Eval badge, interactive Plotly charts.
  - **Price Simulator:** Live LightGBM prediction + per-feature TreeSHAP percentage impact chart + Fair-Value Gap badge.
  - **AI SQL Analyst:** Verified read-only SQL execution + collapsible SQL inspector + result table.
  - **Guest Review RAG:** Metadata-filtered semantic search + formatted inline `[Review N]` citations + evidence cards.

## Phase 5B — Cloud Packaging & Live Deployment
- Status: Passed (Live & Running on Hugging Face Spaces)
- Cloud Warehouse Bundle (`data/cloud/airbnb_cloud.duckdb`): `4.51 MB` (`27,435` listings + `813` monthly review buckets covering `2,113,461` total reviews)
- Cloud-mode API validation (`DB_BACKEND=duckdb`): `4/4` FastAPI tests passed
- Live Demo URL: `https://mynkey-staysense-airbnb-intelligence.hf.space`
- Space Repo URL: `https://huggingface.co/spaces/mynkey/staysense-airbnb-intelligence`
