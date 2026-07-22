-- Query 06: False Positive Analysis
-- Business purpose: Quantify analyst workload from unnecessary reviews
-- A false positive is a legitimate transaction that shares characteristics
-- with fraud — high balance drain, zero balance after, etc.

SELECT
    'Legitimate transactions with account draining flag'    AS pattern,
    COUNT(*)                                                AS transaction_count,
    ROUND(COUNT(*) * 100.0 / (
        SELECT COUNT(*) FROM transactions WHERE isFraud = 0
    ), 4)                                                   AS pct_of_legitimate
FROM transactions
WHERE isFraud = 0
  AND orig_balance_zero_after = 1

UNION ALL

SELECT
    'Legitimate transactions with mule account flag'        AS pattern,
    COUNT(*)                                                AS transaction_count,
    ROUND(COUNT(*) * 100.0 / (
        SELECT COUNT(*) FROM transactions WHERE isFraud = 0
    ), 4)                                                   AS pct_of_legitimate
FROM transactions
WHERE isFraud = 0
  AND dest_balance_zero_before = 1

UNION ALL

SELECT
    'Legitimate transactions with balance inconsistency'    AS pattern,
    COUNT(*)                                                AS transaction_count,
    ROUND(COUNT(*) * 100.0 / (
        SELECT COUNT(*) FROM transactions WHERE isFraud = 0
    ), 4)                                                   AS pct_of_legitimate
FROM transactions
WHERE isFraud = 0
  AND balance_inconsistency = 1

UNION ALL

SELECT
    'Legitimate with all three fraud flags'                 AS pattern,
    COUNT(*)                                                AS transaction_count,
    ROUND(COUNT(*) * 100.0 / (
        SELECT COUNT(*) FROM transactions WHERE isFraud = 0
    ), 4)                                                   AS pct_of_legitimate
FROM transactions
WHERE isFraud = 0
  AND orig_balance_zero_after = 1
  AND dest_balance_zero_before = 1
  AND balance_inconsistency = 1;
