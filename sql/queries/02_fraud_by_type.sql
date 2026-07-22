-- Query 02: Fraud by Transaction Type
-- Business purpose: Understand which transaction types carry fraud risk
-- Key insight: In PaySim, fraud only occurs in CASH_OUT and TRANSFER

SELECT
    type,
    COUNT(*)                                            AS total_transactions,
    SUM(isFraud)                                        AS fraud_count,
    ROUND(SUM(isFraud) * 100.0 / COUNT(*), 4)          AS fraud_rate_pct,
    ROUND(AVG(amount), 2)                               AS avg_amount,
    ROUND(AVG(CASE WHEN isFraud = 1 THEN amount END), 2) AS avg_fraud_amount,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN amount END), 2) AS total_fraud_value
FROM transactions
GROUP BY type
ORDER BY fraud_count DESC;
