"""
Explainability module for the fraud risk scoring pipeline.

Uses SHAP (SHapley Additive exPlanations) to explain model predictions.

SHAP assigns each feature a contribution value for each prediction,
showing how much each feature pushed the fraud score up or down.

Sampling note: SHAP computation on 2.7 million rows with a Random
Forest is computationally prohibitive. We compute SHAP values on a
stratified sample of 2,000 transactions (including all available
fraud cases up to the sample size). This is a standard and documented
approach for large datasets. Results are representative but should be
validated on the full dataset before production use.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import shap
from src.utils.logger import get_logger
from src.modelling.train import FEATURE_COLUMNS

logger = get_logger(__name__)

SAMPLE_SIZE = 2000
RANDOM_STATE = 42
SHAP_PLOT_PATH = "docs/shap_summary.png"
SHAP_BAR_PLOT_PATH = "docs/shap_bar.png"
SHAP_VALUES_PATH = "data/processed/shap_values.parquet"


def load_model_and_data(
    model_path: str = "data/processed/model_random_forest.pkl",
    parquet_path: str = "data/processed/transactions_featured.parquet",
) -> tuple:
    """
    Load the trained model and featured dataset.

    Args:
        model_path: Path to trained model file.
        parquet_path: Path to featured Parquet file.

    Returns:
        Tuple of (model, DataFrame)
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Run the training pipeline first."
        )
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(
            f"Featured data not found: {parquet_path}\n"
            "Run the transformation pipeline first."
        )

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Model loaded from {model_path}")

    df = pd.read_parquet(parquet_path)
    logger.info(f"Data loaded: {len(df):,} rows")

    return model, df


def create_stratified_sample(
    df: pd.DataFrame,
    sample_size: int = SAMPLE_SIZE,
) -> pd.DataFrame:
    """
    Create a stratified sample for SHAP computation.

    Includes all fraud cases first, then fills with legitimate
    transactions to reach the sample size. This ensures fraud
    patterns are represented in the SHAP analysis.

    Args:
        df: Full featured DataFrame.
        sample_size: Total number of rows to sample.

    Returns:
        Stratified sample DataFrame.
    """
    fraud_df = df[df["isFraud"] == 1]
    legit_df = df[df["isFraud"] == 0]

    n_fraud = min(len(fraud_df), sample_size // 2)
    n_legit = sample_size - n_fraud

    sample = pd.concat([
        fraud_df.sample(n=n_fraud, random_state=RANDOM_STATE),
        legit_df.sample(n=n_legit, random_state=RANDOM_STATE),
    ]).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    logger.info(
        f"Stratified sample: {len(sample):,} rows "
        f"({n_fraud} fraud, {n_legit} legitimate)"
    )
    return sample


def extract_fraud_shap_values(shap_values) -> np.ndarray:
    """
    Extract SHAP values for the fraud class from any output format.

    Different versions of SHAP return different formats:
    - List of two 2D arrays: take index 1
    - Single 3D array of shape (n, features, 2): take [:, :, 1]
    - Single 2D array: return as-is

    Args:
        shap_values: Raw SHAP output from TreeExplainer.

    Returns:
        2D array of shape (n_samples, n_features) for fraud class.
    """
    if isinstance(shap_values, list):
        # Older SHAP: list of [class_0_array, class_1_array]
        return shap_values[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        # Newer SHAP: single 3D array (n_samples, n_features, n_classes)
        return shap_values[:, :, 1]
    else:
        # Already 2D
        return shap_values


def compute_shap_values(
    model,
    X_sample: pd.DataFrame,
) -> np.ndarray:
    """
    Compute SHAP values using TreeExplainer.

    TreeExplainer is optimised for tree-based models including
    Random Forest. It is significantly faster than KernelExplainer
    and produces exact SHAP values rather than approximations.

    Args:
        model: Trained Random Forest model.
        X_sample: Feature DataFrame to explain.

    Returns:
        SHAP values array of shape (n_samples, n_features) for fraud class.
    """
    logger.info(
        f"Computing SHAP values for {len(X_sample):,} transactions"
    )
    logger.info(
        "Using TreeExplainer — optimised for Random Forest"
    )

    explainer = shap.TreeExplainer(model)
    raw_shap_values = explainer.shap_values(X_sample)

    logger.info(
        f"Raw SHAP output type: {type(raw_shap_values)}, "
        f"shape: {np.array(raw_shap_values).shape}"
    )

    shap_values_fraud = extract_fraud_shap_values(raw_shap_values)

    logger.info(
        f"SHAP values for fraud class: shape {shap_values_fraud.shape}"
    )
    return shap_values_fraud


def get_feature_importance(
    shap_values: np.ndarray,
    feature_names: list,
) -> pd.DataFrame:
    """
    Calculate mean absolute SHAP value per feature.

    Mean absolute SHAP value represents the average impact of
    each feature on the model output across all samples.

    Args:
        shap_values: 2D SHAP values array (n_samples, n_features).
        feature_names: List of feature column names.

    Returns:
        DataFrame sorted by importance descending.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)

    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    logger.info("=== Feature Importance (Mean Absolute SHAP) ===")
    for _, row in importance.iterrows():
        logger.info(
            f"{row['feature']:<40} {row['mean_abs_shap']:.4f}"
        )

    return importance


def save_shap_summary_plot(
    shap_values: np.ndarray,
    X_sample: pd.DataFrame,
    output_path: str = SHAP_PLOT_PATH,
) -> None:
    """
    Save a SHAP summary dot plot.

    Each dot represents one transaction. Position on x-axis shows
    whether the feature pushed the score up (positive) or down
    (negative). Colour shows the feature value (red = high, blue = low).

    Args:
        shap_values: 2D SHAP values array.
        X_sample: Feature DataFrame used for SHAP computation.
        output_path: Path to save the plot.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_values,
        X_sample,
        show=False,
        max_display=14,
    )
    plt.title(
        "SHAP Feature Impact on Fraud Risk Score\n"
        "Red = high feature value, Blue = low feature value",
        fontsize=12,
        pad=15,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"SHAP summary plot saved to {output_path}")


def save_shap_bar_plot(
    importance: pd.DataFrame,
    output_path: str = SHAP_BAR_PLOT_PATH,
) -> None:
    """
    Save a SHAP mean absolute value bar chart.

    Args:
        importance: Feature importance DataFrame.
        output_path: Path to save the plot.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        importance["feature"][::-1],
        importance["mean_abs_shap"][::-1],
        color="#E74C3C",
        alpha=0.8,
    )
    ax.set_xlabel("Mean Absolute SHAP Value", fontsize=11)
    ax.set_title(
        "Feature Importance — Mean Absolute SHAP Value\n"
        "Fraud Risk Scoring Model (Random Forest)",
        fontsize=12,
        pad=15,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"SHAP bar plot saved to {output_path}")


def explain_single_transaction(
    model,
    df: pd.DataFrame,
    transaction_index: int = 0,
) -> dict:
    """
    Explain a single transaction's fraud score.

    Args:
        model: Trained model.
        df: Featured DataFrame.
        transaction_index: Row index to explain.

    Returns:
        dict: Transaction details and top feature contributions.
    """
    X = df[FEATURE_COLUMNS].iloc[[transaction_index]]
    fraud_score = model.predict_proba(X)[0, 1]

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X)
    shap_vals_fraud = extract_fraud_shap_values(raw_shap)[0]

    contributions = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "value": X.values[0],
        "shap_contribution": shap_vals_fraud,
    }).sort_values("shap_contribution", ascending=False)

    logger.info(
        f"=== Single Transaction Explanation (index {transaction_index}) ==="
    )
    logger.info(f"Fraud risk score: {fraud_score:.4f}")
    logger.info(f"Actual label    : {df['isFraud'].iloc[transaction_index]}")
    logger.info("Top 5 features pushing score UP:")
    for _, row in contributions.head(5).iterrows():
        logger.info(
            f"  {row['feature']:<40} "
            f"value={row['value']:.2f}  "
            f"contribution=+{row['shap_contribution']:.4f}"
        )
    logger.info("Top 3 features pushing score DOWN:")
    for _, row in contributions.tail(3).iterrows():
        logger.info(
            f"  {row['feature']:<40} "
            f"value={row['value']:.2f}  "
            f"contribution={row['shap_contribution']:.4f}"
        )

    return {
        "transaction_index": transaction_index,
        "fraud_risk_score": float(fraud_score),
        "actual_label": int(df["isFraud"].iloc[transaction_index]),
        "top_contributions": contributions.to_dict("records"),
    }


def run_explainability_pipeline(
    model_path: str = "data/processed/model_random_forest.pkl",
    parquet_path: str = "data/processed/transactions_featured.parquet",
) -> pd.DataFrame:
    """
    Run the full explainability pipeline.

    Steps:
    1. Load model and data
    2. Create stratified sample
    3. Compute SHAP values
    4. Log feature importance
    5. Save summary and bar plots
    6. Explain a sample fraud transaction

    Args:
        model_path: Path to trained model.
        parquet_path: Path to featured data.

    Returns:
        Feature importance DataFrame.
    """
    logger.info("=== Starting explainability pipeline ===")

    model, df = load_model_and_data(model_path, parquet_path)
    sample = create_stratified_sample(df)
    X_sample = sample[FEATURE_COLUMNS]

    shap_values = compute_shap_values(model, X_sample)
    importance = get_feature_importance(shap_values, FEATURE_COLUMNS)

    save_shap_summary_plot(shap_values, X_sample)
    save_shap_bar_plot(importance)

    # Explain the first fraud transaction in the sample
    fraud_indices = sample[sample["isFraud"] == 1].index.tolist()
    if fraud_indices:
        explain_single_transaction(model, sample, fraud_indices[0])

    logger.info("=== Explainability pipeline complete ===")
    return importance
