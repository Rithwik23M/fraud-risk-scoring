"""
Data ingestion module for the fraud risk scoring pipeline.

Loads the raw PaySim CSV file, validates its schema, and logs
key statistics. This is the entry point of the pipeline.

Dataset: PaySim synthetic mobile money transaction dataset
Source: https://www.kaggle.com/datasets/ealaxi/paysim1
"""

import os
import pandas as pd
from dotenv import load_dotenv
from src.utils.logger import get_logger

load_dotenv()
logger = get_logger(__name__)

# Expected columns based on PaySim dataset schema
EXPECTED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

# Expected data types for key columns
EXPECTED_DTYPES = {
    "step": "int64",
    "amount": "float64",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int64",
    "isFlaggedFraud": "int64",
}


def validate_schema(df: pd.DataFrame) -> None:
    """
    Validate that the DataFrame has the expected columns.

    Raises:
        ValueError: If any expected column is missing.
    """
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Schema validation failed. Missing columns: {missing}"
        )
    logger.info("Schema validation passed — all expected columns present")


def load_raw_data(filepath: str | None = None) -> pd.DataFrame:
    """
    Load the raw PaySim CSV file and validate its schema.

    Args:
        filepath: Path to the raw CSV file. Defaults to the
                  PAYSIM_RAW_PATH environment variable.

    Returns:
        pd.DataFrame: Validated raw DataFrame.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If schema validation fails.
    """
    if filepath is None:
        filepath = os.getenv(
            "PAYSIM_RAW_PATH",
            "data/raw/PS_20174392719_1491204439457_log.csv",
        )

    logger.info(f"Loading raw data from: {filepath}")

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Raw data file not found: {filepath}\n"
            "Download the PaySim dataset from Kaggle and place it in data/raw/"
        )

    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df):,} rows and {len(df.columns)} columns")

    validate_schema(df)

    # Log key statistics
    fraud_count = df["isFraud"].sum()
    fraud_rate = fraud_count / len(df) * 100

    logger.info(f"Fraud transactions : {fraud_count:,}")
    logger.info(f"Fraud rate         : {fraud_rate:.4f}%")
    logger.info(f"Transaction types  : {df['type'].value_counts().to_dict()}")
    logger.info(f"Time steps         : {df['step'].min()} to {df['step'].max()}")
    logger.info(f"Amount range       : {df['amount'].min():,.2f} to {df['amount'].max():,.2f}")

    return df
