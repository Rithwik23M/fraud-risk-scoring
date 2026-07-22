"""
Tests for the explainability module.

Uses small synthetic data and a real trained Logistic Regression
to test SHAP-related functions without requiring the full dataset
or the pre-trained Random Forest.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.modelling.train import FEATURE_COLUMNS
from src.explainability.shap_analysis import (
    create_stratified_sample,
    get_feature_importance,
    load_model_and_data,
)


def make_featured_df(n_rows: int = 200, fraud_rate: float = 0.1) -> pd.DataFrame:
    """Create a synthetic featured DataFrame for testing."""
    np.random.seed(42)
    n_fraud = max(2, int(n_rows * fraud_rate))
    n_legit = n_rows - n_fraud

    legit = pd.DataFrame({
        "amount": np.random.uniform(100, 5000, n_legit),
        "oldbalanceOrg": np.random.uniform(1000, 10000, n_legit),
        "newbalanceOrig": np.random.uniform(0, 9000, n_legit),
        "oldbalanceDest": np.random.uniform(0, 5000, n_legit),
        "newbalanceDest": np.random.uniform(100, 6000, n_legit),
        "balance_diff_orig": np.random.uniform(0, 5000, n_legit),
        "balance_diff_dest": np.random.uniform(0, 5000, n_legit),
        "orig_balance_zero_after": np.zeros(n_legit),
        "dest_balance_zero_before": np.zeros(n_legit),
        "amount_to_orig_balance_ratio": np.random.uniform(0, 0.5, n_legit),
        "is_cash_out": np.random.randint(0, 2, n_legit),
        "is_transfer": np.random.randint(0, 2, n_legit),
        "hour_of_day": np.random.randint(0, 24, n_legit),
        "balance_inconsistency": np.zeros(n_legit),
        "isFraud": np.zeros(n_legit),
        "type": ["CASH_OUT"] * n_legit,
        "nameOrig": [f"C{i}" for i in range(n_legit)],
        "nameDest": [f"D{i}" for i in range(n_legit)],
        "isFlaggedFraud": np.zeros(n_legit),
    })

    fraud = pd.DataFrame({
        "amount": np.random.uniform(5000, 50000, n_fraud),
        "oldbalanceOrg": np.random.uniform(5000, 50000, n_fraud),
        "newbalanceOrig": np.zeros(n_fraud),
        "oldbalanceDest": np.zeros(n_fraud),
        "newbalanceDest": np.random.uniform(5000, 50000, n_fraud),
        "balance_diff_orig": np.random.uniform(5000, 50000, n_fraud),
        "balance_diff_dest": np.random.uniform(5000, 50000, n_fraud),
        "orig_balance_zero_after": np.ones(n_fraud),
        "dest_balance_zero_before": np.ones(n_fraud),
        "amount_to_orig_balance_ratio": np.random.uniform(0.8, 1.0, n_fraud),
        "is_cash_out": np.ones(n_fraud),
        "is_transfer": np.zeros(n_fraud),
        "hour_of_day": np.random.randint(0, 24, n_fraud),
        "balance_inconsistency": np.ones(n_fraud),
        "isFraud": np.ones(n_fraud),
        "type": ["CASH_OUT"] * n_fraud,
        "nameOrig": [f"F{i}" for i in range(n_fraud)],
        "nameDest": [f"M{i}" for i in range(n_fraud)],
        "isFlaggedFraud": np.zeros(n_fraud),
    })

    return pd.concat([legit, fraud], ignore_index=True)


class TestCreateStratifiedSample:

    def test_sample_size_respected(self):
        """Sample should not exceed the requested size."""
        df = make_featured_df(n_rows=200)
        sample = create_stratified_sample(df, sample_size=100)
        assert len(sample) <= 100

    def test_sample_contains_fraud_cases(self):
        """Sample should contain fraud cases."""
        df = make_featured_df(n_rows=200, fraud_rate=0.1)
        sample = create_stratified_sample(df, sample_size=100)
        assert sample["isFraud"].sum() > 0

    def test_sample_contains_legitimate_cases(self):
        """Sample should contain legitimate transactions."""
        df = make_featured_df(n_rows=200)
        sample = create_stratified_sample(df, sample_size=100)
        assert (sample["isFraud"] == 0).sum() > 0

    def test_sample_has_all_feature_columns(self):
        """Sample should retain all feature columns."""
        df = make_featured_df(n_rows=200)
        sample = create_stratified_sample(df, sample_size=100)
        for col in FEATURE_COLUMNS:
            assert col in sample.columns


class TestGetFeatureImportance:

    def test_returns_dataframe_with_correct_columns(self):
        """Importance DataFrame should have feature and mean_abs_shap columns."""
        n_features = len(FEATURE_COLUMNS)
        fake_shap = np.random.uniform(-1, 1, (100, n_features))
        importance = get_feature_importance(fake_shap, FEATURE_COLUMNS)
        assert "feature" in importance.columns
        assert "mean_abs_shap" in importance.columns

    def test_all_features_present(self):
        """All feature columns should appear in importance output."""
        n_features = len(FEATURE_COLUMNS)
        fake_shap = np.random.uniform(-1, 1, (100, n_features))
        importance = get_feature_importance(fake_shap, FEATURE_COLUMNS)
        assert set(importance["feature"].tolist()) == set(FEATURE_COLUMNS)

    def test_sorted_descending(self):
        """Importance should be sorted by mean_abs_shap descending."""
        n_features = len(FEATURE_COLUMNS)
        fake_shap = np.random.uniform(-1, 1, (100, n_features))
        importance = get_feature_importance(fake_shap, FEATURE_COLUMNS)
        values = importance["mean_abs_shap"].values
        assert all(values[i] >= values[i + 1] for i in range(len(values) - 1))

    def test_shap_values_are_non_negative(self):
        """Mean absolute SHAP values should always be non-negative."""
        n_features = len(FEATURE_COLUMNS)
        fake_shap = np.random.uniform(-1, 1, (100, n_features))
        importance = get_feature_importance(fake_shap, FEATURE_COLUMNS)
        assert (importance["mean_abs_shap"] >= 0).all()


class TestLoadModelAndData:

    def test_raises_file_not_found_for_missing_model(self, tmp_path):
        """Missing model file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_model_and_data(
                model_path="data/processed/nonexistent.pkl",
                parquet_path="data/processed/transactions_featured.parquet",
            )

    def test_raises_file_not_found_for_missing_data(self, tmp_path):
        """Missing data file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_model_and_data(
                model_path="data/processed/model_random_forest.pkl",
                parquet_path="data/processed/nonexistent.parquet",
            )
