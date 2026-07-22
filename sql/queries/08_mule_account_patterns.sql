-- Query 08: Mule Account Patterns
-- Business purpose: Identify recipient accounts with zero opening balance
-- Mule accounts are commonly used to receive and move fraud proceeds

SELECT
    type,
    isFraud,
    COUNT(*)                                            AS transaction_count,
    ROUND(AVG(amount), 2)                               AS avg_amount,
    ROUND(AVG(newbalanceDest), 2)                       AS avg_dest_balance_after,
    ROUND(
        SUM(CASE WHEN newbalanceDest = 0 THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    )                                                   AS pct_dest_also_zero_after
FROM transactions
WHERE dest_balance_zero_before = 1
GROUP BY type, isFraud
ORDER BY isFraud DESC, transaction_count DESC;
