# Project Glossary & Business Terms

## Domain & BI Metrics
- **Active Listing:** A property record in the current Inside Airbnb snapshot with a valid positive nightly price (`price_usd > 0`) and valid coordinates.
- **Superhost:** An Airbnb host meeting platform criteria for high ratings, low cancellations, and high response rate (`host_is_superhost = TRUE`).
- **Superhost Premium:** The percentage difference in median nightly price between Superhost listings and non-Superhost listings within the same city and room type.
- **Occupancy Proxy:** Estimated demand derived from review volume and availability fields (since Airbnb does not publish private booking logs).
- **Fair-Value Gap (`price_gap_pct`):** The percentage difference between a listing's actual nightly price and our ML model's predicted fair price. Positive means overpriced; negative means underpriced.

## Data Engineering Terms
- **Star Schema:** A database design separating measurable events/snapshots (`fact_*` tables) from descriptive attributes (`dim_*` tables) for fast BI queries and clean SQL joins.
- **Data Quality Gate:** Automated `pytest` assertions run after ETL to block bad data (mixed currencies, null keys, duplicate IDs, extreme price errors) from reaching Power BI or ML.
- **Valid Priced Listing (`is_price_valid = TRUE`):** A listing with a non-null nightly price strictly above `$0` and at or below `$5,000` USD. Missing prices (inactive/blocked calendars) and extreme placeholder outliers above `$5,000` are kept in `dim_listing` for auditability but excluded from `vw_active_listings`.
- **PostgreSQL `COPY` Ingestion:** Bulk-loading tabular data directly through PostgreSQL's native `COPY FROM STDIN` stream instead of row-by-row `INSERT` statements, allowing 2.1M+ reviews to load in under a minute.


## Machine Learning Terms
- **GroupKFold (Host-Level Split):** A cross-validation strategy that keeps all listings from the same host in either training or validation—never both—to prevent data leakage.
- **SHAP (SHapley Additive exPlanations):** A method that quantifies how much each feature (e.g., neighborhood, bedrooms, amenities) pushed a listing's predicted price up or down.
- **Pricing Tier (`pricing_tier`):** Business label derived from `price_gap_pct` (actual vs. predicted fair price): `Overpriced` (`>= +20%`), `Underpriced` (`<= -20%`), and `Fairly Priced` (within `±20%`).
- **Target Leakage:** Including a feature derived from the target variable (such as `estimated_revenue_l365d`, which is computed using `price_usd`). Explicitly blocked by an assertion in `train_price_model.py` and verified in `test_ml_pipeline.py`.
- **Log-Scale $R^2$ (`r2_log`):** Variance explained on `log1p(price_usd)`, used alongside USD MAE/MedAE/RMSE because nightly rental prices have a heavy right tail from luxury listings.


## AI Engineering Terms
- **Text-to-SQL:** An LLM workflow that translates a plain-English business question into a validated, read-only SQL query and executes it against PostgreSQL.
- **RAG (Retrieval-Augmented Generation):** Retrieving the most relevant real guest reviews from a vector database and passing them to an LLM so answers are grounded in real evidence.
- **Faithfulness / Groundedness:** An evaluation metric measuring whether every claim in an AI answer is directly supported by the retrieved SQL output or guest reviews.

- **Defense-in-Depth SQL Guardrails:** Protecting the database at two independent layers—application-level regex validation blocking unsafe keywords/multi-statements, plus PostgreSQL-enforced `SET TRANSACTION READ ONLY` and `statement_timeout`.
- **Cosine Similarity (FAISS `IndexFlatIP`):** Similarity score (0 to 1) between normalized query and review embeddings; higher scores indicate closer semantic meaning.
- **Prompt Regression Fix:** Using an automated eval suite to detect a prompt failure (such as missing inline `[Review N]` citations), updating the prompt, and re-running the eval to prove measurable improvement.
