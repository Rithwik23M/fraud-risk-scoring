-- Query 07: Account Draining Patterns
-- Business purpose: Analyse transactions where sender balance is drained
-- Account draining is the strongest SHAP feature in the model

SELECT
    type,
    isFraud,
    COUNT(*)                                            AS transaction_count,
    ROUND(AVG(amount), 2)                               AS avg_amount,
    ROUND(AVG(oldbalanceOrg), 2)                        AS avg_orig_balance_before,
    ROUND(AVG(newbalanceOrig), 2)                       AS avg_orig_balance_after,
    ROUND(AVG(amount_to_orig_balance_ratio), 4)         AS avg_balance_ratio,
    SUM(orig_balance_zero_after)                        AS fully_drained_count,
    ROUND(
        SUM(orig_balance_zero_after) * 100.0 / COUNT(*), 2
    )                                                   AS pct_fully_drained
FROM transactions
WHERE orig_balance_zero_after = 1
GROUP BY type, isFraud
ORDER BY isFraud DESC, transaction_count DESC;
