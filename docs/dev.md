# Developer & Architecture Guide

## 1. Project Overview
Airbnb Market Intelligence & AI Copilot is an end-to-end Data Science, BI, and AI Engineering platform built on fresh Inside Airbnb data for four US markets: Austin, Chicago, Seattle, and Boston.

## 2. Core Architecture Decisions
- **Cities (Austin, Chicago, Seattle, Boston):** Chosen for 100% USD currency consistency (fixing the mixed-currency flaw common in global static CSV tutorials) and English review text for RAG.
- **Database (PostgreSQL):** Local star schema (`dim_city`, `dim_host`, `dim_listing`, `fact_reviews`, `fact_listing_predictions`) serving Power BI, ML pipelines, and the Text-to-SQL AI agent from one source of truth.
- **ML Engine (LightGBM + SHAP):** Predicts fair nightly price using group-aware splits (preventing host-level data leakage) and explains price drivers per listing.
- **AI Copilot (Text-to-SQL + Review RAG):** Combines read-only SQL analytics with vector-retrieved guest reviews (embedded locally on RTX 4050) and an automated 20-question evaluation suite.

## 3. Repository Map
- `data/` — Raw `.csv.gz` snapshots (gitignored) and cleaned staging files.
- `sql/` — Star schema DDL (`schema/`), BI & AI views (`views/`), and reconciliation queries (`validation/`).
- `src/etl/` — Download, cleaning, and PostgreSQL loading scripts.
- `src/ml/` — Feature engineering, LightGBM training, and SHAP scoring.
- `src/ai/` — Read-only Text-to-SQL agent and Review RAG pipeline.
- `app/` — Deployable Streamlit web application.
- `tests/` — Automated `pytest` data quality and pipeline tests.
- `evals/` — Automated LLM evaluation scripts for SQL accuracy and RAG faithfulness.
- `docs/` — Living documentation (`dev.md`, `terms.md`, `output.md`).

## 4. Local Setup (Windows / VS Code)
1. Clone the repo and open in VS Code.
2. Run `python -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.
3. Copy `.env.example` to `.env` and fill in local PostgreSQL credentials.
4. Install dependencies with `pip install -r requirements.txt`.

## 5. Phase Changelog
### Phase 0 — Setup & Documentation Foundation
- Status: In Progress
- Created project directory layout, `.gitignore`, `.env.example`, and living docs (`dev.md`, `terms.md`, `output.md`).

### Phase 1 — Automated Ingestion, PostgreSQL Star Schema & Data Quality Gate
- Status: Completed
- Built `src/etl/download_data.py` to scrape the latest Inside Airbnb snapshot URLs automatically and save `data/raw/manifest.json`.
- Built star schema (`sql/schema/create_star_schema.sql`) with `dim_city`, `dim_host`, `dim_listing`, and `fact_reviews`, plus analytics views (`sql/views/create_views.sql`: `vw_active_listings`, `vw_city_summary`).
- Built `src/etl/clean_and_load.py` using PostgreSQL native `COPY` for fast bulk ingestion, nullable integer casting, null-byte stripping, `bathrooms_text` regex fallback, and explicit `is_price_valid` flagging (`0 < price_usd <= 5000`).
- Added 8 automated assertions in `tests/test_data_quality.py` (USD-only check, price validity, zero duplicate primary keys, zero orphan reviews, US coordinate bounds).

### Phase 3 — Nightly Price ML Model & TreeSHAP Explainability
- Status: Completed
- Built `src/ml/train_price_model.py` training a 5-fold `GroupKFold(host_id)` LightGBM regressor on `log1p(price_usd)` across 27,435 active listings (12,911 unique hosts) to prevent host-level data leakage.
- Engineered domain features: Haversine distance to city center, `guests_per_bedroom`, `is_long_term_stay`, host tenure, 12 binary amenity flags parsed from `amenities_json`, and grouped property types. Explicitly excluded `estimated_revenue_l365d` to prevent target leakage.
- Computed exact per-listing TreeSHAP contributions (`pred_contrib=True`) on unseen validation folds and saved out-of-fold fair-value scores and top 3 drivers to PostgreSQL (`fact_listing_predictions` and `vw_pricing_intelligence` via `sql/views/create_ml_views.sql`).
- Saved final model artifacts (`models/lgbm_price_model.joblib`, `models/ml_metrics.json`, `models/feature_importance.csv`) and passed 6 automated ML validation tests in `tests/test_ml_pipeline.py`.

### Phase 4 — AI Market Intelligence Copilot (Text-to-SQL + Review RAG + Eval)
- Status: Completed
- Built `src/ai/build_review_index.py` using local RTX 4050 CUDA (`BAAI/bge-small-en-v1.5`) to embed 40,000 stratified recent reviews (10,000 per city) into a deployable 65.8 MB FAISS + Parquet bundle (`data/processed/rag/`).
- Built `src/ai/review_rag.py` for metadata-filtered cosine-similarity retrieval by city and ML pricing tier.
- Built `src/ai/text_to_sql.py` powered by Gemini (`gemini-3.5-flash-lite`) with two-layer read-only SQL protection (regex keyword/multi-statement validation + PostgreSQL `SET TRANSACTION READ ONLY` and 10s `statement_timeout`), 1-step automatic SQL self-correction, and cited RAG synthesis.
- Built 20-case automated evaluation suite (`evals/eval_ai_copilot.py`); caught a 50% RAG citation-formatting drop on run 1 (18/20), tightened prompt citation rules, and verified 20/20 (100%) on run 2.

### Phase 5A — FastAPI Backend & Minimalist Dark-Mode Web UI (StaySense AI)
- Status: Completed
- Replaced the planned Streamlit prototype with a production-style FastAPI REST backend (`app/api.py`) serving a custom dark-mode single-page web app (`app/static/index.html`, `styles.css`, `app.js`) with auto-generated OpenAPI/Swagger docs at `/docs`.
- Exposed 6 endpoints: `/api/health`, `/api/overview`, `/api/meta/options`, `/api/predict` (live LightGBM + TreeSHAP), `/api/ai/sql`, and `/api/ai/reviews`.
- Fixed a Plotly shallow-copy axis mutation bug on horizontal SHAP charts via a fresh `plotLayout()` builder and added markdown/citation formatting in the frontend.
- Added 4 automated FastAPI `TestClient` tests in `tests/test_api.py` (18/18 total `pytest` suite passing).

### Phase 5B — Dual-Backend Cloud Packaging & Hugging Face Spaces Deployment
- Status: Completed
- Built `src/etl/export_cloud_bundle.py` to export a compact 4.51 MB read-only DuckDB analytical warehouse (`data/cloud/airbnb_cloud.duckdb`) covering 27,435 active listings, ML predictions, SHAP drivers, city summaries, and 813 monthly review buckets (representing all 2,113,461 reviews).
- Added a unified DB adapter (`src/db.py`) supporting `DB_BACKEND=postgres` locally and `DB_BACKEND=duckdb` in cloud deployment with native read-only enforcement.
- Added `Dockerfile`, `.dockerignore`, `requirements.cloud.txt`, `packages.txt`, `hf_app.py`, and `deploy_hf.py`; deployed live on Hugging Face Spaces (ZeroGPU free tier) with secrets isolated in Space Settings.
