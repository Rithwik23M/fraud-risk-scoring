"""
Scoring module for the fraud risk scoring pipeline.

Applies a trained model to produce a fraud risk score for every
transaction and outputs a ranked alert queue for analyst review.

The alert queue is sorted descending by fraud risk score so that
analysts review the highest-risk transactions first.
"""

import os
import pickle
import pandas as pd
from src.utils.logger import get_logger
from src.modelling.train import FEATURE_COLUMNS

logger = get_logger(__name__)


def load_model(model_path: str):
    """
    Load a trained model from disk.

    Args:
        model_path: Path to the saved model file.

    Returns:
        Trained sklearn model.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Run the training pipeline first."
        )
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Model loaded from {model_path}")
    return model


def generate_risk_scores(
    df: pd.DataFrame,
    model,
) -> pd.DataFrame:
    """
    Apply the trained model to generate fraud risk scores.

    Each transaction receives a score between 0 and 1 representing
    the estimated probability of fraud.

    Args:
        df: Featured DataFrame with all required columns.
        model: Trained sklearn model with predict_proba method.

    Returns:
        DataFrame with fraud_risk_score column added.
    """
    X = df[FEATURE_COLUMNS]
    df = df.copy()
    df["fraud_risk_score"] = model.predict_proba(X)[:, 1]
    logger.info(
        f"Risk scores generated for {len(df):,} transactions"
    )
    logger.info(
        f"Score distribution — "
        f"min: {df['fraud_risk_score'].min():.4f}, "
        f"max: {df['fraud_risk_score'].max():.4f}, "
        f"mean: {df['fraud_risk_score'].mean():.4f}"
    )
    return df


def build_alert_queue(
    df: pd.DataFrame,
    score_threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Build a ranked alert queue from risk scores.

    Filters to transactions above the score threshold and sorts
    descending by fraud risk score. Analysts review from the top.

    Args:
        df: DataFrame with fraud_risk_score column.
        score_threshold: Minimum score to include in alert queue.

    Returns:
        Ranked alert queue DataFrame.
    """
    alert_cols = [
        "type",
        "amount",
        "nameOrig",
        "nameDest",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "fraud_risk_score",
        "isFraud",
        "orig_balance_zero_after",
        "dest_balance_zero_before",
        "balance_inconsistency",
    ]

    alert_queue = (
        df[alert_cols]
        .loc[df["fraud_risk_score"] >= score_threshold]
        .sort_values("fraud_risk_score", ascending=False)
        .reset_index(drop=True)
    )

    total_alerts = len(alert_queue)
    true_fraud = alert_queue["isFraud"].sum()
    false_positives = total_alerts - true_fraud
    precision = true_fraud / total_alerts if total_alerts > 0 else 0

    logger.info(f"Alert queue threshold : {score_threshold}")
    logger.info(f"Total alerts          : {total_alerts:,}")
    logger.info(f"True fraud in queue   : {true_fraud:,}")
    logger.info(f"False positives       : {false_positives:,}")
    logger.info(f"Queue precision       : {precision:.4f}")
    logger.info(
        f"Analyst effort saved  : "
        f"{(1 - total_alerts / len(df)) * 100:.1f}% of transactions "
        f"do not require review"
    )

    return alert_queue


def save_alert_queue(
    alert_queue: pd.DataFrame,
    parquet_path: str = "data/processed/alert_queue.parquet",
    csv_path: str = "data/processed/alert_queue.csv",
) -> None:
    """
    Save the alert queue to Parquet and CSV.

    Parquet is used for pipeline consumption.
    CSV is used for Power BI import.

    Args:
        alert_queue: Ranked alert queue DataFrame.
        parquet_path: Output path for Parquet file.
        csv_path: Output path for CSV file.
    """
    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
    alert_queue.to_parquet(parquet_path, index=False)
    alert_queue.to_csv(csv_path, index=False)
    logger.info(f"Alert queue saved to {parquet_path}")
    logger.info(f"Alert queue saved to {csv_path}")


def run_scoring_pipeline(
    parquet_path: str = "data/processed/transactions_featured.parquet",
    model_path: str = "data/processed/model_random_forest.pkl",
    score_threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Run the full scoring pipeline.

    Steps:
    1. Load featured data
    2. Load trained model
    3. Generate risk scores
    4. Build ranked alert queue
    5. Save outputs

    Args:
        parquet_path: Path to featured Parquet file.
        model_path: Path to trained model file.
        score_threshold: Minimum score for alert queue inclusion.

    Returns:
        Ranked alert queue DataFrame.
    """
    logger.info("=== Starting scoring pipeline ===")

    df = pd.read_parquet(parquet_path)
    logger.info(f"Loaded {len(df):,} transactions for scoring")

    model = load_model(model_path)
    df = generate_risk_scores(df, model)
    alert_queue = build_alert_queue(df, score_threshold)
    save_alert_queue(alert_queue)

    logger.info("=== Scoring pipeline complete ===")
    return alert_queue
