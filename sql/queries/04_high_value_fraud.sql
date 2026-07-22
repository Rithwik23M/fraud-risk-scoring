-- Query 04: High Value Fraud Analysis
-- Business purpose: Identify large fraud cases for priority investigation
-- Threshold: transactions above 1,000,000 in amount

SELECT
    type,
    amount,
    nameOrig,
    nameDest,
    oldbalanceOrg,
    newbalanceOrig,
    oldbalanceDest,
    newbalanceDest,
    orig_balance_zero_after,
    dest_balance_zero_before,
    balance_inconsistency,
    ROUND(amount_to_orig_balance_ratio, 4)      AS amount_to_balance_ratio
FROM fraud_cases
WHERE amount > 1000000
ORDER BY amount DESC
LIMIT 50;
