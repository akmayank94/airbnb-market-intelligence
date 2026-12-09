CREATE OR REPLACE VIEW vw_active_listings AS
SELECT
    l.listing_id,
    c.city_name,
    c.state_code,
    c.currency,
    c.snapshot_date,
    l.host_id,
    h.host_name,
    h.host_since,
    h.host_is_superhost,
    h.host_has_profile_pic,
    h.host_identity_verified,
    h.host_response_rate,
    h.host_acceptance_rate,
    h.host_listings_count,
    l.name AS listing_name,
    l.neighbourhood_cleansed,
    l.latitude,
    l.longitude,
    l.property_type,
    l.room_type,
    l.accommodates,
    l.bathrooms,
    l.bedrooms,
    l.beds,
    l.amenities_count,
    l.price_usd,
    l.minimum_nights,
    l.availability_30,
    l.availability_365,
    l.number_of_reviews,
    l.reviews_per_month,
    l.review_scores_rating,
    l.review_scores_accuracy,
    l.review_scores_cleanliness,
    l.review_scores_checkin,
    l.review_scores_communication,
    l.review_scores_location,
    l.review_scores_value,
    l.instant_bookable,
    l.estimated_occupancy_l365d,
    l.estimated_revenue_l365d
FROM dim_listing l
JOIN dim_city c ON l.city_id = c.city_id
JOIN dim_host h ON l.host_id = h.host_id
WHERE l.is_price_valid = TRUE;

CREATE OR REPLACE VIEW vw_city_summary AS
SELECT
    c.city_name,
    c.snapshot_date,
    COUNT(l.listing_id) AS total_listings,
    COUNT(*) FILTER (WHERE l.is_price_valid) AS priced_listings,
    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY l.price_usd)
          FILTER (WHERE l.is_price_valid)::numeric, 2) AS median_price_usd,
    ROUND(AVG(l.price_usd) FILTER (WHERE l.is_price_valid), 2) AS avg_price_usd,
    ROUND(100.0 * AVG(CASE WHEN h.host_is_superhost THEN 1.0 ELSE 0.0 END), 1) AS superhost_pct,
    ROUND(AVG(l.review_scores_rating), 2) AS avg_rating,
    COALESCE(SUM(l.number_of_reviews), 0) AS total_reported_reviews
FROM dim_listing l
JOIN dim_city c ON l.city_id = c.city_id
JOIN dim_host h ON l.host_id = h.host_id
GROUP BY c.city_name, c.snapshot_date
ORDER BY total_listings DESC;