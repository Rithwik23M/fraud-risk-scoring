-- Query 05: Alert Queue Summary
-- Business purpose: Summarise fraud detection coverage
-- Shows how many fraud cases are caught vs missed at different
-- risk score thresholds (approximated using model flags)

SELECT
    'All fraud cases'                           AS segment,
    COUNT(*)                                    AS fraud_count,
    ROUND(AVG(amount), 2)                       AS avg_amount,
    ROUND(MIN(amount), 2)                       AS min_amount,
    ROUND(MAX(amount), 2)                       AS max_amount,
    SUM(orig_balance_zero_after)                AS account_drained_count,
    SUM(dest_balance_zero_before)               AS mule_account_flag_count,
    SUM(balance_inconsistency)                  AS balance_inconsistency_count
FROM fraud_cases

UNION ALL

SELECT
    'CASH_OUT fraud'                            AS segment,
    COUNT(*)                                    AS fraud_count,
    ROUND(AVG(amount), 2)                       AS avg_amount,
    ROUND(MIN(amount), 2)                       AS min_amount,
    ROUND(MAX(amount), 2)                       AS max_amount,
    SUM(orig_balance_zero_after)                AS account_drained_count,
    SUM(dest_balance_zero_before)               AS mule_account_flag_count,
    SUM(balance_inconsistency)                  AS balance_inconsistency_count
FROM fraud_cases
WHERE type = 'CASH_OUT'

UNION ALL

SELECT
    'TRANSFER fraud'                            AS segment,
    COUNT(*)                                    AS fraud_count,
    ROUND(AVG(amount), 2)                       AS avg_amount,
    ROUND(MIN(amount), 2)                       AS min_amount,
    ROUND(MAX(amount), 2)                       AS max_amount,
    SUM(orig_balance_zero_after)                AS account_drained_count,
    SUM(dest_balance_zero_before)               AS mule_account_flag_count,
    SUM(balance_inconsistency)                  AS balance_inconsistency_count
FROM fraud_cases
WHERE type = 'TRANSFER';
