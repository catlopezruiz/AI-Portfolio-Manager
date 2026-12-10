"""Tests for sentiment-aware ranking and equal-dollar allocation."""

import unittest

import pandas as pd

from portfolio.allocation import allocate_equal_weight
from portfolio.ranking import rank_stocks


def predictions():
    return pd.DataFrame(
        {
            "Ticker": ["AAA", "BBB", "CCC"],
            "Date": pd.Timestamp("2026-10-30"),
            "Latest_Price": [100.0, 50.0, 25.0],
            "Predicted_Return": [0.03, 0.02, 0.01],
            "Predicted_Return_Percent": [3.0, 2.0, 1.0],
        }
    )


def sentiment(scores=(0.0, 0.0, 0.0)):
    return pd.DataFrame(
        {
            "Ticker": ["AAA", "BBB", "CCC"],
            "Sentiment_Score": scores,
            "Sentiment_Reason": ["a", "b", "c"],
        }
    )


class RankingTests(unittest.TestCase):
    def test_zero_weight_preserves_expected_return_order(self):
        ranked = rank_stocks(predictions(), sentiment((-.9, .9, .9)), 0.0, 2)
        self.assertEqual(ranked["Ticker"].tolist(), ["AAA", "BBB", "CCC"])
        self.assertTrue((ranked["Rank_Change"] == 0).all())

    def test_sentiment_can_change_rank_and_ablation_records_it(self):
        ranked = rank_stocks(predictions(), sentiment((-1.0, 1.0, 0.0)), 0.8, 2)
        self.assertEqual(ranked.iloc[0]["Ticker"], "BBB")
        row = ranked.set_index("Ticker").loc["BBB"]
        self.assertGreater(row["Rank_Change"], 0)
        self.assertEqual(row["Rank_Without_Sentiment"], 2)

    def test_weight_must_be_bounded(self):
        with self.assertRaises(ValueError):
            rank_stocks(predictions(), sentiment(), 1.1, 2)


class AllocationTests(unittest.TestCase):
    def test_allocation_uses_whole_shares_and_stays_within_cash(self):
        ranked = rank_stocks(predictions(), sentiment(), 0.2, 2)
        result = allocate_equal_weight(ranked, cash=10_000, fee_per_trade=5, top_n=2)
        portfolio = result["portfolio"]
        self.assertTrue((portfolio["Shares"] == portfolio["Shares"].astype(int)).all())
        self.assertLessEqual(result["total_spent"], 10_000)
        self.assertAlmostEqual(result["cash_left"], 10_000 - result["total_spent"])
        self.assertEqual(result["total_fee"], 10.0)

    def test_too_little_cash_for_every_pick_is_rejected(self):
        ranked = rank_stocks(predictions(), sentiment(), 0.2, 3)
        with self.assertRaises(ValueError):
            allocate_equal_weight(ranked, cash=100, fee_per_trade=5, top_n=3)


if __name__ == "__main__":
    unittest.main()
