DROP VIEW IF EXISTS vw_pricing_intelligence;
DROP TABLE IF EXISTS fact_listing_predictions;

CREATE TABLE fact_listing_predictions (
    listing_id           BIGINT PRIMARY KEY REFERENCES dim_listing(listing_id),
    actual_price_usd     NUMERIC(10,2) NOT NULL,
    predicted_price_usd  NUMERIC(10,2) NOT NULL,
    price_gap_usd        NUMERIC(10,2) NOT NULL,
    price_gap_pct        NUMERIC(8,2) NOT NULL,
    pricing_tier         VARCHAR(20) NOT NULL,
    top_price_drivers    TEXT NOT NULL
);

CREATE INDEX idx_pred_tier ON fact_listing_predictions(pricing_tier);

CREATE OR REPLACE VIEW vw_pricing_intelligence AS
SELECT
    a.*,
    p.predicted_price_usd,
    p.price_gap_usd,
    p.price_gap_pct,
    p.pricing_tier,
    p.top_price_drivers
FROM vw_active_listings a
JOIN fact_listing_predictions p ON a.listing_id = p.listing_id;
