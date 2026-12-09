DROP VIEW IF EXISTS vw_city_summary;
DROP VIEW IF EXISTS vw_active_listings;
DROP TABLE IF EXISTS fact_reviews;
DROP TABLE IF EXISTS dim_listing;
DROP TABLE IF EXISTS dim_host;
DROP TABLE IF EXISTS dim_city;

CREATE TABLE dim_city (
    city_id        SERIAL PRIMARY KEY,
    city_name      VARCHAR(50) UNIQUE NOT NULL,
    state_code     VARCHAR(10) NOT NULL,
    currency       VARCHAR(10) NOT NULL DEFAULT 'USD',
    snapshot_date  DATE NOT NULL
);

CREATE TABLE dim_host (
    host_id                 BIGINT PRIMARY KEY,
    host_name               TEXT,
    host_since              DATE,
    host_response_time      VARCHAR(50),
    host_response_rate      NUMERIC(5,2),
    host_acceptance_rate    NUMERIC(5,2),
    host_is_superhost       BOOLEAN,
    host_has_profile_pic    BOOLEAN,
    host_identity_verified  BOOLEAN,
    host_listings_count     INTEGER
);

CREATE TABLE dim_listing (
    listing_id                  BIGINT PRIMARY KEY,
    city_id                     INTEGER NOT NULL REFERENCES dim_city(city_id),
    host_id                     BIGINT NOT NULL REFERENCES dim_host(host_id),
    name                        TEXT,
    neighbourhood_cleansed      TEXT,
    latitude                    DOUBLE PRECISION,
    longitude                   DOUBLE PRECISION,
    property_type               TEXT,
    room_type                   VARCHAR(50),
    accommodates                INTEGER,
    bathrooms                   NUMERIC(4,1),
    bedrooms                    INTEGER,
    beds                        INTEGER,
    amenities_count             INTEGER,
    amenities_json              TEXT,
    price_usd                   NUMERIC(10,2),
    is_price_valid              BOOLEAN NOT NULL,
    minimum_nights              INTEGER,
    maximum_nights              INTEGER,
    availability_30             INTEGER,
    availability_365            INTEGER,
    number_of_reviews           INTEGER,
    reviews_per_month           NUMERIC(6,2),
    review_scores_rating        NUMERIC(4,2),
    review_scores_accuracy      NUMERIC(4,2),
    review_scores_cleanliness   NUMERIC(4,2),
    review_scores_checkin       NUMERIC(4,2),
    review_scores_communication NUMERIC(4,2),
    review_scores_location      NUMERIC(4,2),
    review_scores_value         NUMERIC(4,2),
    instant_bookable            BOOLEAN,
    estimated_occupancy_l365d   INTEGER,
    estimated_revenue_l365d     NUMERIC(12,2)
);

CREATE TABLE fact_reviews (
    review_id      BIGINT PRIMARY KEY,
    listing_id     BIGINT NOT NULL REFERENCES dim_listing(listing_id),
    city_id        INTEGER NOT NULL REFERENCES dim_city(city_id),
    review_date    DATE,
    reviewer_id    BIGINT,
    reviewer_name  TEXT,
    comments       TEXT
);

CREATE INDEX idx_listing_city ON dim_listing(city_id);
CREATE INDEX idx_listing_host ON dim_listing(host_id);
CREATE INDEX idx_listing_valid_price ON dim_listing(is_price_valid);
CREATE INDEX idx_reviews_listing ON fact_reviews(listing_id);
CREATE INDEX idx_reviews_city_date ON fact_reviews(city_id, review_date);