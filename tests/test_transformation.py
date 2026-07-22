"""
Tests for the data transformation module.

Uses small synthetic DataFrames to test each transformation
function independently without requiring the full PaySim file.
"""

import pytest
import pandas as pd
import numpy as np
from src.transformation.clean_data import (
    remove_duplicates,
    validate_amounts,
    engineer_features,
    filter_modelling_subset,
)


def make_raw_df(n_rows: int = 20) -> pd.DataFrame:
    """Create a minimal raw DataFrame matching the PaySim schema."""
    # Build type column that scales with n_rows
    types = (
        ["CASH_OUT"] * (n_rows // 2)
        + ["TRANSFER"] * (n_rows // 4)
        + ["PAYMENT"] * (n_rows - n_rows // 2 - n_rows // 4)
    )
    return pd.DataFrame({
        "step": list(range(1, n_rows + 1)),
        "type": types,
        "amount": [1000.0] * n_rows,
        "nameOrig": [f"C{i}" for i in range(n_rows)],
        "oldbalanceOrg": [5000.0] * n_rows,
        "newbalanceOrig": [4000.0] * n_rows,
        "nameDest": [f"D{i}" for i in range(n_rows)],
        "oldbalanceDest": [0.0] * n_rows,
        "newbalanceDest": [1000.0] * n_rows,
        "isFraud": [0] * n_rows,
        "isFlaggedFraud": [0] * n_rows,
    })


class TestRemoveDuplicates:

    def test_removes_exact_duplicate_rows(self):
        """Duplicate rows should be removed."""
        df = make_raw_df(n_rows=10)
        df_with_dupes = pd.concat([df, df.iloc[:3]], ignore_index=True)
        result = remove_duplicates(df_with_dupes)
        assert len(result) == 10

    def test_no_duplicates_unchanged(self):
        """DataFrame with no duplicates should be unchanged."""
        df = make_raw_df(n_rows=10)
        result = remove_duplicates(df)
        assert len(result) == 10


class TestValidateAmounts:

    def test_removes_zero_amount_rows(self):
        """Rows with zero amount should be removed."""
        df = make_raw_df(n_rows=10)
        df.loc[0, "amount"] = 0.0
        result = validate_amounts(df)
        assert len(result) == 9

    def test_removes_negative_amount_rows(self):
        """Rows with negative amount should be removed."""
        df = make_raw_df(n_rows=10)
        df.loc[0, "amount"] = -500.0
        result = validate_amounts(df)
        assert len(result) == 9

    def test_valid_amounts_unchanged(self):
        """DataFrame with all positive amounts should be unchanged."""
        df = make_raw_df(n_rows=10)
        result = validate_amounts(df)
        assert len(result) == 10


class TestEngineerFeatures:

    def test_adds_expected_feature_columns(self):
        """All engineered features should be present after transformation."""
        df = make_raw_df(n_rows=20)
        result = engineer_features(df)
        expected_features = [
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
        for feature in expected_features:
            assert feature in result.columns, f"Missing feature: {feature}"

    def test_balance_diff_orig_calculated_correctly(self):
        """balance_diff_orig should equal oldbalanceOrg minus newbalanceOrig."""
        df = make_raw_df(n_rows=20)
        result = engineer_features(df)
        expected = df["oldbalanceOrg"] - df["newbalanceOrig"]
        pd.testing.assert_series_equal(
            result["balance_diff_orig"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_orig_balance_zero_after_flag(self):
        """orig_balance_zero_after should be 1 when newbalanceOrig is zero."""
        df = make_raw_df(n_rows=20)
        df.loc[0, "newbalanceOrig"] = 0.0
        result = engineer_features(df)
        assert result.loc[0, "orig_balance_zero_after"] == 1
        assert result.loc[1, "orig_balance_zero_after"] == 0

    def test_is_cash_out_flag(self):
        """is_cash_out should be 1 for CASH_OUT transactions only."""
        df = make_raw_df(n_rows=20)
        result = engineer_features(df)
        assert result.loc[0, "is_cash_out"] == 1
        assert result.loc[15, "is_cash_out"] == 0

    def test_hour_of_day_range(self):
        """hour_of_day should always be between 0 and 23."""
        df = make_raw_df(n_rows=20)
        result = engineer_features(df)
        assert result["hour_of_day"].min() >= 0
        assert result["hour_of_day"].max() <= 23


class TestFilterModellingSubset:

    def test_filters_to_cash_out_and_transfer_only(self):
        """Only CASH_OUT and TRANSFER rows should remain."""
        df = make_raw_df(n_rows=20)
        result = filter_modelling_subset(df)
        assert set(result["type"].unique()).issubset({"CASH_OUT", "TRANSFER"})

    def test_payment_rows_removed(self):
        """PAYMENT rows should not appear in the filtered subset."""
        df = make_raw_df(n_rows=20)
        result = filter_modelling_subset(df)
        assert "PAYMENT" not in result["type"].values

    def test_row_count_reduced(self):
        """Filtered subset should have fewer rows than the full DataFrame."""
        df = make_raw_df(n_rows=20)
        result = filter_modelling_subset(df)
        assert len(result) < len(df)
