"""Tests for leakage-safe numeric feature preparation."""

import unittest

import numpy as np
import pandas as pd

from prediction.data_preparation import prepare_data
from prediction.stock_features import FEATURE_COLUMNS, build_features


class FeatureTests(unittest.TestCase):
    def test_features_do_not_use_same_day_close(self):
        dates = pd.bdate_range("2020-01-01", periods=100)
        base = pd.DataFrame(
            {
                "Date": dates,
                "Ticker": "TEST",
                "Close": np.linspace(100, 150, len(dates)),
                "Volume": np.linspace(1_000_000, 1_500_000, len(dates)),
            }
        )
        changed = base.copy()
        changed.loc[70, "Close"] = 9999

        original_features = build_features(base).set_index("Date")
        changed_features = build_features(changed).set_index("Date")
        decision_date = dates[70]

        for column in FEATURE_COLUMNS:
            self.assertAlmostEqual(
                original_features.loc[decision_date, column],
                changed_features.loc[decision_date, column],
                places=12,
            )

    def test_forward_return_is_continuous(self):
        dates = pd.bdate_range("2020-01-01", periods=100)
        closes = np.arange(100.0, 200.0)
        frame = pd.DataFrame(
            {"Date": dates, "Ticker": "TEST", "Close": closes, "Volume": 1000}
        )
        features = build_features(frame)
        row = features[features["Forward_Return"].notna()].iloc[0]
        position = frame.index[frame["Date"] == row["Date"]][0]
        expected = closes[position + 20] / closes[position] - 1
        self.assertAlmostEqual(row["Forward_Return"], expected)


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates = pd.bdate_range("2020-01-01", periods=900)
        rows = []
        for offset, ticker in enumerate(["AAA", "BBB"]):
            close = 100 + offset * 10 + np.linspace(0, 80, len(dates))
            volume = 1_000_000 + np.arange(len(dates)) * 100
            rows.append(
                pd.DataFrame(
                    {"Date": dates, "Ticker": ticker, "Close": close, "Volume": volume}
                )
            )
        cls.features = build_features(pd.concat(rows, ignore_index=True))

    def test_embargo_keeps_labels_inside_boundaries(self):
        prepared = prepare_data(
            self.features,
            validation_start="2022-01-03",
            test_start="2023-01-03",
        )
        self.assertTrue(
            (prepared["train"]["Label_End_Date"] < pd.Timestamp("2022-01-03")).all()
        )
        self.assertTrue(
            (prepared["validation"]["Label_End_Date"] < pd.Timestamp("2023-01-03")).all()
        )
        self.assertTrue(
            (prepared["test"]["Date"] >= pd.Timestamp("2023-01-03")).all()
        )

    def test_scaler_is_fit_to_training_rows(self):
        prepared = prepare_data(
            self.features,
            validation_start="2022-01-03",
            test_start="2023-01-03",
        )
        np.testing.assert_allclose(prepared["X_train"].mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(prepared["X_train"].std(axis=0), 1.0, atol=1e-10)
        np.testing.assert_allclose(
            prepared["scaler"].mean_,
            prepared["train"][FEATURE_COLUMNS].mean().to_numpy(),
        )


if __name__ == "__main__":
    unittest.main()
