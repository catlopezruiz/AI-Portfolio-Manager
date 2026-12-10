import json
import math
import re

import pandas as pd

from sentiment.llm_client import LLMUnavailable, call_llm
from sentiment.news_loader import headlines_before

SYSTEM_PROMPT = (
    "You score financial news sentiment. You only read the "
    "headlines you are given. You never use prices, dates or "
    "outside knowledge. You reply with JSON only."
)

# Scores between these limits count as neutral.
NEUTRAL_BAND = 0.15

MAX_REASON_WORDS = 12

OFFLINE_REASON = "offline"
NO_NEWS_REASON = "no recent headlines"


def build_sentiment_prompt(ticker, headlines, decision_date):
    # The prompt holds only words: the stock symbol and its
    # headlines. No price, share count or calculation is asked for.
    date_text = pd.Timestamp(decision_date).strftime("%Y-%m-%d")

    lines = [
        "You score financial news sentiment.",
        f"Stock: {ticker}",
        f"Headlines (all published before {date_text}):"
    ]

    for number, headline in enumerate(headlines, start=1):
        clean = headline.replace('"', "'")
        lines.append(f' {number}. "{clean}"')

    lines.append("Return JSON only:")
    lines.append(
        '{"score": <-1.0 to 1.0>, '
        f'"reason": "<{MAX_REASON_WORDS} words max>"}}'
    )

    return "\n".join(lines)


def parse_sentiment_response(text):
    # Pull the first {...} block out of the reply, read it as JSON,
    # and clamp the score into [-1, 1]. Raises ValueError if the
    # reply cannot be used.
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("no JSON object in reply")

    data = json.loads(match.group(0))

    score = float(data["score"])
    if math.isnan(score):
        raise ValueError("score is not a number")

    score = max(-1.0, min(1.0, score))

    reason = str(data.get("reason", "")).strip()
    words = reason.split()
    if len(words) > MAX_REASON_WORDS:
        reason = " ".join(words[:MAX_REASON_WORDS]) + "..."

    return score, reason or "no reason given"


def sentiment_label(score):
    if score >= NEUTRAL_BAND:
        return "positive"
    if score <= -NEUTRAL_BAND:
        return "negative"
    return "neutral"


def score_stock(ticker, news, decision_date, use_llm=True):
    rows = headlines_before(news, ticker, decision_date)
    headlines = rows["Headline"].tolist()

    result = {
        "Ticker": ticker,
        "Sentiment_Score": 0.0,
        "Sentiment_Label": "neutral",
        "Sentiment_Reason": NO_NEWS_REASON,
        "Headline_Count": len(headlines),
        "Sentiment_Mode": "no news",
        "Note": "",
        "Headlines": headlines,
        "Prompt": "",
        "Raw_Response": ""
    }

    if not headlines:
        return result

    prompt = build_sentiment_prompt(ticker, headlines, decision_date)
    result["Prompt"] = prompt

    if not use_llm:
        result["Sentiment_Reason"] = OFFLINE_REASON
        result["Sentiment_Mode"] = "offline"
        result["Note"] = "LLM turned off"
        return result

    try:
        reply = call_llm(SYSTEM_PROMPT, prompt, max_tokens=100)
        result["Raw_Response"] = reply
        score, reason = parse_sentiment_response(reply)

    except (LLMUnavailable, ValueError, KeyError, TypeError) as error:
        # If the call fails, the parse fails, or the key is missing,
        # the score becomes 0.0 and the app keeps running.
        result["Sentiment_Reason"] = OFFLINE_REASON
        result["Sentiment_Mode"] = "offline"
        result["Note"] = str(error)[:200]
        return result

    result["Sentiment_Score"] = score
    result["Sentiment_Label"] = sentiment_label(score)
    result["Sentiment_Reason"] = reason
    result["Sentiment_Mode"] = "llm"

    return result


def score_all_stocks(tickers, news, decision_date,
                     use_llm=True, progress_callback=None):
    results = []

    for index, ticker in enumerate(tickers, start=1):
        result = score_stock(ticker, news, decision_date, use_llm)
        results.append(result)

        if progress_callback is not None:
            progress_callback(index, len(tickers), result)

    return pd.DataFrame(results)
