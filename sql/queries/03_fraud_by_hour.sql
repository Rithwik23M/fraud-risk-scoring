-- Query 03: Fraud by Hour of Day
-- Business purpose: Identify peak fraud hours for operational staffing
-- hour_of_day is derived from step % 24 (each step = 1 hour)

SELECT
    hour_of_day,
    COUNT(*)                                    AS total_transactions,
    SUM(isFraud)                                AS fraud_count,
    ROUND(SUM(isFraud) * 100.0 / COUNT(*), 4)  AS fraud_rate_pct,
    ROUND(AVG(amount), 2)                       AS avg_amount
FROM transactions
GROUP BY hour_of_day
ORDER BY hour_of_day;
