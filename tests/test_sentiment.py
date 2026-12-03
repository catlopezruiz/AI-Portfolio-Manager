"""
Tests for Part 2. They never call the real API: the LLM is
replaced with a fake, so they run without a key or internet.

    py -m unittest discover tests
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from sentiment import sentiment_scorer, explainer
from sentiment.llm_client import LLMUnavailable
from sentiment.news_loader import (
    load_headlines,
    headlines_before,
    is_relevant
)
from sentiment.sentiment_scorer import (
    parse_sentiment_response,
    score_stock,
    sentiment_label
)

DECISION = "2026-10-30"


def make_news():
    rows = [
        ("KO", "2026-10-20 14:00:00", "Coca-Cola raises outlook"),
        ("KO", "2026-10-29 23:59:00", "Coca-Cola bottler strike continues"),
        ("KO", "2026-10-30 09:00:00", "Decision-day headline"),
        ("KO", "2026-11-02 10:00:00", "Future headline"),
        ("KO", "2026-09-01 10:00:00", "Too old headline"),
        ("KO", "2026-10-29 10:00:00", "Walmart blocks tokenized stock"),
        ("AAPL", "2026-10-28 12:00:00", "Apple beats estimates"),
    ]
    frame = pd.DataFrame(
        rows, columns=["Ticker", "Published", "Headline"]
    )
    folder = tempfile.mkdtemp()
    path = Path(folder) / "news.csv"
    frame.to_csv(path, index=False)
    return load_headlines(path)


class NewsLoaderTests(unittest.TestCase):

    def test_only_headlines_before_decision_date(self):
        news = make_news()
        rows = headlines_before(news, "KO", DECISION)
        headlines = rows["Headline"].tolist()

        self.assertEqual(
            headlines,
            ["Coca-Cola bottler strike continues", "Coca-Cola raises outlook"]
        )
        self.assertNotIn("Decision-day headline", headlines)
        self.assertNotIn("Future headline", headlines)
        self.assertNotIn("Too old headline", headlines)

    def test_unrelated_headlines_are_dropped(self):
        news = make_news()
        rows = headlines_before(news, "KO", DECISION)
        self.assertNotIn(
            "Walmart blocks tokenized stock", rows["Headline"].tolist()
        )

    def test_relevance_uses_whole_words(self):
        self.assertTrue(is_relevant("NVDA", "Nvidia shares jump"))
        self.assertFalse(is_relevant("META", "New metadata rules"))
        self.assertTrue(is_relevant("XYZ", "Anything at all"))

    def test_missing_source_column_is_allowed(self):
        news = make_news()
        self.assertIn("Source", news.columns)


class ParseTests(unittest.TestCase):

    def test_plain_json(self):
        score, reason = parse_sentiment_response(
            '{"score": 0.25, "reason": "Raised outlook offset by strike"}'
        )
        self.assertEqual(score, 0.25)
        self.assertEqual(reason, "Raised outlook offset by strike")

    def test_json_inside_text_and_clamped(self):
        score, _ = parse_sentiment_response(
            'Sure! {"score": 3, "reason": "great"} Hope that helps.'
        )
        self.assertEqual(score, 1.0)

    def test_bad_reply_raises(self):
        with self.assertRaises(ValueError):
            parse_sentiment_response("I think it is positive.")

    def test_labels(self):
        self.assertEqual(sentiment_label(0.5), "positive")
        self.assertEqual(sentiment_label(-0.5), "negative")
        self.assertEqual(sentiment_label(0.05), "neutral")


class ScoreStockTests(unittest.TestCase):

    def setUp(self):
        self.news = make_news()

    def test_llm_off_gives_offline_zero(self):
        result = score_stock("KO", self.news, DECISION, use_llm=False)
        self.assertEqual(result["Sentiment_Score"], 0.0)
        self.assertEqual(result["Sentiment_Reason"], "offline")
        self.assertIn("Coca-Cola bottler strike continues", result["Prompt"])
        self.assertNotIn("Future headline", result["Prompt"])

    def test_llm_reply_is_used(self):
        fake = '{"score": -0.4, "reason": "Strike hurts supply"}'
        with mock.patch.object(sentiment_scorer, "call_llm",
                               return_value=fake):
            result = score_stock("KO", self.news, DECISION)

        self.assertEqual(result["Sentiment_Score"], -0.4)
        self.assertEqual(result["Sentiment_Label"], "negative")
        self.assertEqual(result["Sentiment_Mode"], "llm")

    def test_llm_failure_falls_back(self):
        with mock.patch.object(sentiment_scorer, "call_llm",
                               side_effect=LLMUnavailable("no key")):
            result = score_stock("KO", self.news, DECISION)

        self.assertEqual(result["Sentiment_Score"], 0.0)
        self.assertEqual(result["Sentiment_Reason"], "offline")

    def test_unparseable_reply_falls_back(self):
        with mock.patch.object(sentiment_scorer, "call_llm",
                               return_value="positive!"):
            result = score_stock("KO", self.news, DECISION)

        self.assertEqual(result["Sentiment_Mode"], "offline")

    def test_no_headlines(self):
        result = score_stock("MSFT", self.news, DECISION)
        self.assertEqual(result["Sentiment_Mode"], "no news")
        self.assertEqual(result["Prompt"], "")


PLAN = {
    "decision_date": DECISION,
    "cash": 10000,
    "fee": 5,
    "holdings": [
        {"Ticker": "KO", "Shares": 50, "Price": 94.08,
         "Predicted_Return": 0.021, "Sentiment_Score": 0.25,
         "Sentiment_Reason": "Raised outlook offset by strike"},
        {"Ticker": "AAPL", "Shares": 18, "Price": 270.37,
         "Predicted_Return": 0.015, "Sentiment_Score": 0.6,
         "Sentiment_Reason": "Earnings beat"},
    ],
    "trades": [
        {"Action": "BUY", "Ticker": "KO", "Shares": 50,
         "Price": 94.08, "Fee": 5, "Cash_After": 5291.0},
        {"Action": "BUY", "Ticker": "AAPL", "Shares": 18,
         "Price": 270.37, "Fee": 5, "Cash_After": 419.34},
    ],
    "total_fee": 10,
    "cash_left": 419.34,
}


class ExplainerTests(unittest.TestCase):

    def test_offline_template_has_no_invented_numbers(self):
        result = explainer.explain_plan(PLAN, use_llm=False)
        self.assertEqual(result["mode"], "offline")
        self.assertIn("KO", result["text"])
        self.assertEqual(result["invented_numbers"], [])

    def test_prompt_contains_code_formatted_numbers(self):
        prompt = explainer.build_explanation_prompt(PLAN)
        self.assertIn("$10,000.00", prompt)
        self.assertIn("+2.10%", prompt)
        self.assertIn("Total fees: $10.00", prompt)

    def test_invented_number_is_flagged(self):
        fake = "Buy KO, which should return 7.5% next month."
        with mock.patch.object(explainer, "call_llm",
                               return_value=fake):
            result = explainer.explain_plan(PLAN)

        self.assertEqual(result["mode"], "llm")
        self.assertIn(7.5, result["invented_numbers"])

    def test_llm_failure_uses_template(self):
        with mock.patch.object(explainer, "call_llm",
                               side_effect=LLMUnavailable("down")):
            result = explainer.explain_plan(PLAN)

        self.assertEqual(result["mode"], "offline")
        self.assertTrue(result["text"])

    def test_dataframes_are_accepted(self):
        plan = dict(PLAN)
        plan["holdings"] = pd.DataFrame(PLAN["holdings"])
        plan["trades"] = pd.DataFrame(PLAN["trades"])
        result = explainer.explain_plan(plan, use_llm=False)
        self.assertIn("AAPL", result["text"])


if __name__ == "__main__":
    unittest.main()
