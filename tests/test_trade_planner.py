"""Tests for the minimum-fee, cash-safe trade planner."""

import unittest

from planning.trade_planner import plan_trades


class TradePlannerTests(unittest.TestCase):
    def test_sale_funds_purchase_and_cash_never_goes_negative(self):
        result = plan_trades(
            current_holdings={"OLD": 10},
            target_holdings={"NEW": 5},
            prices={"OLD": 100.0, "NEW": 150.0},
            starting_cash=0,
            fee_per_trade=5,
        )
        trades = result["trades"]
        self.assertEqual(trades["Action"].tolist(), ["SELL", "BUY"])
        self.assertTrue((trades["Cash_After"] >= 0).all())
        self.assertEqual(result["total_fee"], 10.0)
        self.assertEqual(result["cash_left"], 240.0)

    def test_one_aggregated_trade_per_changed_ticker_is_fee_optimal(self):
        result = plan_trades(
            current_holdings={"AAA": 2},
            target_holdings={"AAA": 7, "BBB": 3},
            prices={"AAA": 10.0, "BBB": 20.0},
            starting_cash=200,
            fee_per_trade=4,
        )
        self.assertEqual(len(result["trades"]), 2)
        self.assertEqual(result["total_fee"], 8.0)
        self.assertEqual(result["trades"].groupby("Ticker").size().max(), 1)

    def test_infeasible_plan_is_rejected(self):
        with self.assertRaises(ValueError):
            plan_trades(
                current_holdings={},
                target_holdings={"AAA": 10},
                prices={"AAA": 100.0},
                starting_cash=100,
                fee_per_trade=5,
            )

    def test_no_changes_needs_no_trades(self):
        result = plan_trades(
            current_holdings={"AAA": 2},
            target_holdings={"AAA": 2},
            prices={"AAA": 10.0},
            starting_cash=50,
            fee_per_trade=5,
        )
        self.assertTrue(result["trades"].empty)
        self.assertEqual(result["total_fee"], 0.0)
        self.assertEqual(result["cash_left"], 50.0)


if __name__ == "__main__":
    unittest.main()
