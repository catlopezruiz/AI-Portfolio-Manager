"""Offline end-to-end integration test using the bundled project data."""

import unittest

from app.pipeline import run_full_pipeline


class FullPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = run_full_pipeline(
            epochs=2,
            patience=2,
            top_n=4,
            cash=25_000,
            fee=5,
            use_llm=False,
            verbose=False,
        )

    def test_all_required_outputs_exist(self):
        for key in [
            "prediction",
            "sentiment",
            "ranked_stocks",
            "sentiment_ablation",
            "portfolio",
            "trade_plan",
            "explanation",
        ]:
            self.assertIn(key, self.results)

    def test_portfolio_and_trade_plan_balance(self):
        self.assertEqual(len(self.results["portfolio"]), 4)
        plan = self.results["trade_plan"]
        self.assertEqual(len(plan["trades"]), 4)
        self.assertTrue((plan["trades"]["Cash_After"] >= 0).all())
        self.assertAlmostEqual(
            plan["cash_left"], self.results["allocation"]["cash_left"], places=2
        )

    def test_offline_explanation_and_sentiment_are_safe(self):
        self.assertTrue(
            (self.results["sentiment"]["sentiment"]["Sentiment_Score"] == 0.0).all()
        )
        self.assertEqual(self.results["explanation"]["mode"], "offline")
        self.assertEqual(self.results["explanation"]["invented_numbers"], [])
        self.assertTrue(self.results["explanation"]["text"])
        self.assertTrue(self.results["explanation"]["prompt"])


if __name__ == "__main__":
    unittest.main()
