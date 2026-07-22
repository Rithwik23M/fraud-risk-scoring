"""
Tests for the data ingestion module.

These tests validate schema checking and data loading behaviour.
They use a small synthetic DataFrame to avoid depending on the
full PaySim file during automated testing.
"""

import pytest
import pandas as pd
from src.ingestion.load_data import validate_schema, load_raw_data, EXPECTED_COLUMNS


def make_valid_df(n_rows: int = 10) -> pd.DataFrame:
    """Create a minimal valid DataFrame matching the PaySim schema."""
    return pd.DataFrame({
        "step": [1] * n_rows,
        "type": ["CASH_IN"] * n_rows,
        "amount": [1000.0] * n_rows,
        "nameOrig": [f"C{i}" for i in range(n_rows)],
        "oldbalanceOrg": [5000.0] * n_rows,
        "newbalanceOrig": [4000.0] * n_rows,
        "nameDest": [f"D{i}" for i in range(n_rows)],
        "oldbalanceDest": [2000.0] * n_rows,
        "newbalanceDest": [3000.0] * n_rows,
        "isFraud": [0] * n_rows,
        "isFlaggedFraud": [0] * n_rows,
    })


class TestValidateSchema:

    def test_validate_schema_passes_with_valid_dataframe(self):
        """Valid DataFrame with all expected columns should pass without error."""
        df = make_valid_df()
        validate_schema(df)  # Should not raise

    def test_validate_schema_fails_when_column_missing(self):
        """Missing a required column should raise ValueError."""
        df = make_valid_df()
        df = df.drop(columns=["isFraud"])
        with pytest.raises(ValueError, match="Missing columns"):
            validate_schema(df)

    def test_validate_schema_fails_when_multiple_columns_missing(self):
        """Missing multiple columns should raise ValueError listing all of them."""
        df = make_valid_df()
        df = df.drop(columns=["isFraud", "amount", "type"])
        with pytest.raises(ValueError, match="Missing columns"):
            validate_schema(df)

    def test_expected_columns_list_is_complete(self):
        """EXPECTED_COLUMNS should contain exactly 11 columns."""
        assert len(EXPECTED_COLUMNS) == 11


class TestLoadRawData:

    def test_load_raw_data_raises_file_not_found(self):
        """Loading from a non-existent path should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_raw_data(filepath="data/raw/nonexistent_file.csv")

    def test_load_raw_data_returns_dataframe(self, tmp_path):
        """Loading a valid CSV should return a DataFrame with correct columns."""
        df = make_valid_df(n_rows=100)
        csv_path = tmp_path / "test_paysim.csv"
        df.to_csv(csv_path, index=False)

        result = load_raw_data(filepath=str(csv_path))

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 100
        for col in EXPECTED_COLUMNS:
            assert col in result.columns

    def test_load_raw_data_fraud_rate_within_expected_range(self, tmp_path):
        """Fraud rate in loaded data should be calculable and between 0 and 100."""
        df = make_valid_df(n_rows=100)
        df.loc[0:4, "isFraud"] = 1  # 5% fraud rate
        csv_path = tmp_path / "test_paysim.csv"
        df.to_csv(csv_path, index=False)

        result = load_raw_data(filepath=str(csv_path))
        fraud_rate = result["isFraud"].sum() / len(result) * 100

        assert 0 < fraud_rate < 100
