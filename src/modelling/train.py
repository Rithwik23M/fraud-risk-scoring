"""
Model training and evaluation for the fraud risk scoring pipeline.

Trains two models:
1. Logistic Regression — interpretable baseline
2. Random Forest — stronger model for comparison

Primary evaluation metric: Precision-Recall AUC
Reason: Fraud rate is 0.2959% — accuracy is misleading on
severely imbalanced data.

Class imbalance handling: class_weight='balanced'
This adjusts weights inversely proportional to class frequency,
penalising misclassification of fraud more heavily.
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Features used for modelling
# Excludes raw identifiers and the target variable
FEATURE_COLUMNS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balance_diff_orig",
    "balance_diff_dest",
    "orig_balance_zero_after",
    "dest_balance_zero_before",
    "amount_to_orig_balance_ratio",
    "is_cash_out",
    "is_transfer",
    "hour_of_day",
    "balance_inconsistency",
]

TARGET_COLUMN = "isFraud"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_featured_data(
    parquet_path: str = "data/processed/transactions_featured.parquet",
) -> pd.DataFrame:
    """
    Load the feature-engineered dataset from Parquet.

    Args:
        parquet_path: Path to the Parquet file.

    Returns:
        pd.DataFrame: Featured dataset.

    Raises:
        FileNotFoundError: If the Parquet file does not exist.
    """
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(
            f"Featured data not found: {parquet_path}\n"
            "Run the transformation pipeline first."
        )
    df = pd.read_parquet(parquet_path)
    logger.info(f"Loaded {len(df):,} rows from {parquet_path}")
    return df


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and test sets with stratification.

    Stratification ensures both sets have the same fraud rate,
    which is critical when fraud cases are fewer than 0.3% of data.

    Args:
        df: Featured DataFrame.

    Returns:
        X_train, X_test, y_train, y_test
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    logger.info(f"Train set: {len(X_train):,} rows")
    logger.info(f"Test set : {len(X_test):,} rows")
    logger.info(
        f"Train fraud rate: {y_train.mean() * 100:.4f}%"
    )
    logger.info(
        f"Test fraud rate : {y_test.mean() * 100:.4f}%"
    )

    return X_train, X_test, y_train, y_test


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict:
    """
    Evaluate a trained model and log key metrics.

    Primary metric: Precision-Recall AUC (average_precision_score)
    Secondary metrics: ROC-AUC, confusion matrix, classification report

    Args:
        model: Trained sklearn model with predict_proba method.
        X_test: Test features.
        y_test: Test labels.
        model_name: Name for logging.

    Returns:
        dict: Evaluation metrics.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    pr_auc = average_precision_score(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = cm.ravel()

    logger.info(f"=== {model_name} Evaluation ===")
    logger.info(f"Precision-Recall AUC : {pr_auc:.4f}")
    logger.info(f"ROC-AUC              : {roc_auc:.4f}")
    logger.info(f"True Positives       : {tp:,}  (fraud caught)")
    logger.info(f"False Negatives      : {fn:,}  (fraud missed)")
    logger.info(f"False Positives      : {fp:,}  (unnecessary reviews)")
    logger.info(f"True Negatives       : {tn:,}  (correctly cleared)")
    logger.info(
        f"False Positive Rate  : {fp / (fp + tn) * 100:.2f}% of legitimate "
        f"transactions flagged unnecessarily"
    )

    return {
        "model_name": model_name,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "true_positives": int(tp),
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "true_negatives": int(tn),
    }


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> LogisticRegression:
    """
    Train a Logistic Regression baseline model.

    Uses class_weight='balanced' to handle class imbalance without
    resampling. max_iter=1000 ensures convergence on this dataset.

    Args:
        X_train: Training features.
        y_train: Training labels.

    Returns:
        Trained LogisticRegression model.
    """
    logger.info("Training Logistic Regression baseline")
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    logger.info("Logistic Regression training complete")
    return model


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestClassifier:
    """
    Train a Random Forest classifier.

    n_estimators=100 is a reliable default.
    class_weight='balanced' handles imbalance consistently.
    n_jobs=-1 uses all available CPU cores.

    Args:
        X_train: Training features.
        y_train: Training labels.

    Returns:
        Trained RandomForestClassifier model.
    """
    logger.info("Training Random Forest (this may take several minutes)")
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    logger.info("Random Forest training complete")
    return model


def save_model(model, path: str) -> None:
    """
    Save a trained model to disk using pickle.

    Args:
        model: Trained sklearn model.
        path: Output file path.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved to {path}")


def run_training_pipeline(
    parquet_path: str = "data/processed/transactions_featured.parquet",
    lr_model_path: str = "data/processed/model_logistic.pkl",
    rf_model_path: str = "data/processed/model_random_forest.pkl",
) -> dict:
    """
    Run the full training pipeline.

    Steps:
    1. Load featured data
    2. Split into train and test sets
    3. Train Logistic Regression baseline
    4. Train Random Forest
    5. Evaluate both models
    6. Save both models
    7. Return evaluation results

    Args:
        parquet_path: Path to featured Parquet file.
        lr_model_path: Output path for Logistic Regression model.
        rf_model_path: Output path for Random Forest model.

    Returns:
        dict: Evaluation results for both models.
    """
    logger.info("=== Starting training pipeline ===")

    df = load_featured_data(parquet_path)
    X_train, X_test, y_train, y_test = split_data(df)

    # Train and evaluate Logistic Regression
    lr_model = train_logistic_regression(X_train, y_train)
    lr_results = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    save_model(lr_model, lr_model_path)

    # Train and evaluate Random Forest
    rf_model = train_random_forest(X_train, y_train)
    rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    save_model(rf_model, rf_model_path)

    # Compare models
    logger.info("=== Model Comparison ===")
    logger.info(
        f"Logistic Regression PR-AUC : {lr_results['pr_auc']:.4f}"
    )
    logger.info(
        f"Random Forest PR-AUC       : {rf_results['pr_auc']:.4f}"
    )

    if rf_results["pr_auc"] > lr_results["pr_auc"]:
        logger.info("Selected model: Random Forest")
        selected = "random_forest"
    else:
        logger.info("Selected model: Logistic Regression")
        selected = "logistic_regression"

    logger.info("=== Training pipeline complete ===")

    return {
        "logistic_regression": lr_results,
        "random_forest": rf_results,
        "selected_model": selected,
    }
