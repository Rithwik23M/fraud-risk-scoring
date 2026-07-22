"""
Tests for the modelling and scoring modules.

Uses small synthetic DataFrames to test each function
independently without requiring the full dataset or
a pre-trained model.
"""

import pytest
import pickle
import numpy as np
import pandas as pd
from unittest.mock import MagicMock
from sklearn.linear_model import LogisticRegression
from src.modelling.train import (
    split_data,
    evaluate_model,
    train_logistic_regression,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from src.modelling.score import (
    generate_risk_scores,
    build_alert_queue,
    load_model,
)


def make_featured_df(n_rows: int = 200, fraud_rate: float = 0.05) -> pd.DataFrame:
    """
    Create a synthetic featured DataFrame for testing.
    Includes all feature columns and the target column.
    """
    np.random.seed(42)
    n_fraud = max(1, int(n_rows * fraud_rate))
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


class TestSplitData:

    def test_split_produces_correct_sizes(self):
        """Test set should be approximately 20% of data."""
        df = make_featured_df(n_rows=200)
        X_train, X_test, y_train, y_test = split_data(df)
        assert len(X_test) == pytest.approx(40, abs=5)
        assert len(X_train) == pytest.approx(160, abs=5)

    def test_split_is_stratified(self):
        """Train and test fraud rates should be approximately equal."""
        df = make_featured_df(n_rows=200, fraud_rate=0.1)
        X_train, X_test, y_train, y_test = split_data(df)
        train_rate = y_train.mean()
        test_rate = y_test.mean()
        assert abs(train_rate - test_rate) < 0.05

    def test_feature_columns_present(self):
        """All feature columns should be present in X_train."""
        df = make_featured_df(n_rows=200)
        X_train, X_test, y_train, y_test = split_data(df)
        for col in FEATURE_COLUMNS:
            assert col in X_train.columns


class TestTrainLogisticRegression:

    def test_model_trains_without_error(self):
        """Logistic Regression should train without raising an error."""
        df = make_featured_df(n_rows=200)
        X_train, X_test, y_train, y_test = split_data(df)
        model = train_logistic_regression(X_train, y_train)
        assert model is not None

    def test_model_has_predict_proba(self):
        """Trained model should have predict_proba method."""
        df = make_featured_df(n_rows=200)
        X_train, X_test, y_train, y_test = split_data(df)
        model = train_logistic_regression(X_train, y_train)
        assert hasattr(model, "predict_proba")

    def test_model_probabilities_between_zero_and_one(self):
        """All predicted probabilities should be between 0 and 1."""
        df = make_featured_df(n_rows=200)
        X_train, X_test, y_train, y_test = split_data(df)
        model = train_logistic_regression(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0


class TestGenerateRiskScores:

    def test_risk_score_column_added(self):
        """fraud_risk_score column should be added to DataFrame."""
        df = make_featured_df(n_rows=200)
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.column_stack([
            np.random.uniform(0, 1, len(df)),
            np.random.uniform(0, 1, len(df)),
        ])
        result = generate_risk_scores(df, mock_model)
        assert "fraud_risk_score" in result.columns

    def test_risk_scores_between_zero_and_one(self):
        """All risk scores should be between 0 and 1."""
        df = make_featured_df(n_rows=200)
        mock_model = MagicMock()
        scores = np.random.uniform(0, 1, len(df))
        mock_model.predict_proba.return_value = np.column_stack([
            1 - scores, scores
        ])
        result = generate_risk_scores(df, mock_model)
        assert result["fraud_risk_score"].min() >= 0.0
        assert result["fraud_risk_score"].max() <= 1.0


class TestBuildAlertQueue:

    def test_alert_queue_sorted_descending(self):
        """Alert queue should be sorted by fraud_risk_score descending."""
        df = make_featured_df(n_rows=200)
        df["fraud_risk_score"] = np.random.uniform(0, 1, len(df))
        queue = build_alert_queue(df, score_threshold=0.0)
        scores = queue["fraud_risk_score"].values
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))

    def test_alert_queue_filters_by_threshold(self):
        """All alerts should be above the score threshold."""
        df = make_featured_df(n_rows=200)
        df["fraud_risk_score"] = np.random.uniform(0, 1, len(df))
        queue = build_alert_queue(df, score_threshold=0.7)
        assert (queue["fraud_risk_score"] >= 0.7).all()

    def test_alert_queue_contains_required_columns(self):
        """Alert queue should contain fraud_risk_score and isFraud columns."""
        df = make_featured_df(n_rows=200)
        df["fraud_risk_score"] = np.random.uniform(0, 1, len(df))
        queue = build_alert_queue(df, score_threshold=0.0)
        assert "fraud_risk_score" in queue.columns
        assert "isFraud" in queue.columns


class TestLoadModel:

    def test_load_model_raises_file_not_found(self):
        """Loading from non-existent path should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_model("data/processed/nonexistent_model.pkl")

    def test_load_model_returns_correct_object(self, tmp_path):
        """Loading a saved real model should return a valid sklearn model."""
        # Use a real trained model — MagicMock cannot be pickled in Python 3.14
        real_model = LogisticRegression()
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y = np.array([0, 1, 0, 1])
        real_model.fit(X, y)

        model_path = tmp_path / "test_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(real_model, f)

        loaded = load_model(str(model_path))
        assert loaded is not None
        assert hasattr(loaded, "predict_proba")
