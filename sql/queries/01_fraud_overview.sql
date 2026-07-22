-- Query 01: Fraud Overview
-- High-level summary of fraud in the modelling dataset
-- Business purpose: Executive dashboard headline figures

SELECT
    COUNT(*)                                            AS total_transactions,
    SUM(isFraud)                                        AS total_fraud,
    ROUND(SUM(isFraud) * 100.0 / COUNT(*), 4)          AS fraud_rate_pct,
    ROUND(SUM(amount), 2)                               AS total_transaction_value,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN amount END), 2) AS total_fraud_value,
    ROUND(
        SUM(CASE WHEN isFraud = 1 THEN amount END) * 100.0
        / SUM(amount), 4
    )                                                   AS fraud_value_pct,
    ROUND(AVG(CASE WHEN isFraud = 1 THEN amount END), 2) AS avg_fraud_amount,
    ROUND(AVG(CASE WHEN isFraud = 0 THEN amount END), 2) AS avg_legit_amount,
    MAX(CASE WHEN isFraud = 1 THEN amount END)          AS max_fraud_amount,
    MIN(CASE WHEN isFraud = 1 THEN amount END)          AS min_fraud_amount
FROM transactions;
