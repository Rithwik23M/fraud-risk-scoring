"""
Data transformation module for the fraud risk scoring pipeline.

Cleans the raw PaySim dataset and engineers features based on
known fraud typologies for mobile money transactions.

Key domain insight: In PaySim, fraud only occurs in CASH_OUT
and TRANSFER transaction types. This is verified from the data
and drives feature engineering decisions.
"""

import os
import sqlite3
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger(__name__)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows from the DataFrame.

    Args:
        df: Raw DataFrame.

    Returns:
        DataFrame with duplicates removed.
    """
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed > 0:
        logger.warning(f"Removed {removed:,} duplicate rows")
    else:
        logger.info("No duplicate rows found")
    return df


def validate_amounts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows with negative or zero transaction amounts.

    A transaction amount of zero or below is not meaningful
    and may indicate a data quality issue.

    Args:
        df: DataFrame to validate.

    Returns:
        DataFrame with invalid amounts removed.
    """
    before = len(df)
    df = df[df["amount"] > 0]
    removed = before - len(df)
    if removed > 0:
        logger.warning(f"Removed {removed:,} rows with non-positive amounts")
    else:
        logger.info("All transaction amounts are positive")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer fraud-relevant features from raw transaction fields.

    Features are derived from known mobile money fraud typologies:
    - Account draining: sender balance drops to zero
    - Mule accounts: recipient had zero balance before receiving funds
    - Balance inconsistencies: amount does not match balance change
    - Transaction type flags: fraud only occurs in CASH_OUT and TRANSFER

    Args:
        df: Cleaned DataFrame with raw PaySim columns.

    Returns:
        DataFrame with additional engineered feature columns.
    """
    logger.info("Engineering fraud-relevant features")

    # Balance movement features
    df["balance_diff_orig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    df["balance_diff_dest"] = df["newbalanceDest"] - df["oldbalanceDest"]

    # Account draining flags
    df["orig_balance_zero_after"] = (df["newbalanceOrig"] == 0).astype(int)
    df["dest_balance_zero_before"] = (df["oldbalanceDest"] == 0).astype(int)

    # Amount relative to sender balance
    df["amount_to_orig_balance_ratio"] = df["amount"] / (
        df["oldbalanceOrg"] + 1  # Add 1 to avoid division by zero
    )

    # Transaction type binary flags
    df["is_cash_out"] = (df["type"] == "CASH_OUT").astype(int)
    df["is_transfer"] = (df["type"] == "TRANSFER").astype(int)

    # Time feature — hour proxy from step
    # Each step represents 1 hour; 24 steps = 1 day
    df["hour_of_day"] = df["step"] % 24

    # Balance inconsistency flag
    # In legitimate transactions, balance_diff should equal amount
    df["balance_inconsistency"] = (
        abs(df["balance_diff_orig"] - df["amount"]) > 1
    ).astype(int)

    logger.info(f"Engineered 8 new features")
    logger.info(
        f"Account draining (orig zero after): "
        f"{df['orig_balance_zero_after'].sum():,} transactions"
    )
    logger.info(
        f"Mule account flag (dest zero before): "
        f"{df['dest_balance_zero_before'].sum():,} transactions"
    )

    return df


def filter_modelling_subset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to transaction types where fraud actually occurs.

    Domain insight: In PaySim, fraud is only present in CASH_OUT
    and TRANSFER transactions. Including other types adds noise
    without adding signal.

    Args:
        df: Full featured DataFrame.

    Returns:
        DataFrame filtered to CASH_OUT and TRANSFER only.
    """
    before = len(df)
    df_filtered = df[df["type"].isin(["CASH_OUT", "TRANSFER"])].copy()
    after = len(df_filtered)
    fraud_rate = df_filtered["isFraud"].sum() / len(df_filtered) * 100

    logger.info(
        f"Filtered to CASH_OUT and TRANSFER: {before:,} → {after:,} rows"
    )
    logger.info(f"Fraud rate in modelling subset: {fraud_rate:.4f}%")

    return df_filtered


def save_to_parquet(df: pd.DataFrame, output_path: str) -> None:
    """
    Save the processed DataFrame to Parquet format.

    Parquet is used because it preserves data types, is compressed,
    and loads significantly faster than CSV for large datasets.

    Args:
        df: Processed DataFrame to save.
        output_path: Path to save the Parquet file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info(f"Saved {len(df):,} rows to {output_path}")


def save_to_sqlite(df: pd.DataFrame, db_path: str) -> None:
    """
    Save the processed DataFrame to a SQLite database.

    Creates two tables:
    - transactions: all featured transactions
    - fraud_cases: fraud transactions only, for quick analysis

    Args:
        df: Processed DataFrame to save.
        db_path: Path to the SQLite database file.
    """
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        # Main transactions table
        df.to_sql("transactions", conn, if_exists="replace", index=False)
        logger.info(
            f"Saved {len(df):,} rows to SQLite table: transactions"
        )

        # Fraud cases table for quick analysis
        fraud_df = df[df["isFraud"] == 1]
        fraud_df.to_sql("fraud_cases", conn, if_exists="replace", index=False)
        logger.info(
            f"Saved {len(fraud_df):,} rows to SQLite table: fraud_cases"
        )

        # Log table sizes
        cursor = conn.cursor()
        for table in ["transactions", "fraud_cases"]:
            count = cursor.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            logger.info(f"Verified {table}: {count:,} rows in SQLite")


def run_transformation_pipeline(
    raw_filepath: str | None = None,
    parquet_path: str = "data/processed/transactions_featured.parquet",
    db_path: str = "data/processed/fraud_risk.db",
) -> pd.DataFrame:
    """
    Run the full transformation pipeline.

    Steps:
    1. Load raw data
    2. Remove duplicates
    3. Validate amounts
    4. Engineer features
    5. Filter to modelling subset
    6. Save to Parquet
    7. Save to SQLite

    Args:
        raw_filepath: Path to raw CSV. Defaults to environment variable.
        parquet_path: Output path for Parquet file.
        db_path: Output path for SQLite database.

    Returns:
        Transformed DataFrame.
    """
    from src.ingestion.load_data import load_raw_data

    logger.info("=== Starting transformation pipeline ===")

    df = load_raw_data(raw_filepath)
    df = remove_duplicates(df)
    df = validate_amounts(df)
    df = engineer_features(df)
    df = filter_modelling_subset(df)
    save_to_parquet(df, parquet_path)
    save_to_sqlite(df, db_path)

    logger.info("=== Transformation pipeline complete ===")
    logger.info(f"Final dataset: {len(df):,} rows, {len(df.columns)} columns")
    logger.info(
        f"Fraud cases: {df['isFraud'].sum():,} "
        f"({df['isFraud'].sum() / len(df) * 100:.4f}%)"
    )

    return df
