# AI Portfolio Manager

An AI-powered stock portfolio application that combines artificial neural networks, LLM-based news sentiment analysis, and optimized trade planning.

## Project Components

- Part 1: Neural Network & Stock Prediction
- Part 2: LLM & News Sentiment Analysis
- Part 3: Portfolio Management, Trade Planning & GUI

## Installation

Install the required Python libraries:

```bash
py -m pip install -r requirements.txt
```

## Part 1: Neural Network & Stock Prediction

This module analyzes historical stock data and predicts expected returns over the next 20 trading days.

### Features

- Historical stock data loading
- Feature engineering
- Continuous forward-return labels
- Chronological training, validation, and testing splits
- Boundary embargo to prevent data leakage
- Feature normalization
- Configurable neural network
- Training and validation loss tracking
- Best model selection
- Random Forest and baseline comparison
- Individual stock return predictions

### Running the Prediction Pipeline

```bash
py -m prediction.pipeline
```

### Integration

Other project modules can access the prediction pipeline using:

```python
from prediction.pipeline import run_prediction_pipeline

results = run_prediction_pipeline()

predictions = results["predictions"]
comparison = results["model_comparison"]
```

### Default Neural Network Settings

- Hidden layers: 32, 16
- Learning rate: 0.001
- Epochs: 100
- Validation start: January 1, 2025
- Testing start: January 1, 2026

### Prediction Output

The prediction module returns a Pandas DataFrame containing:

- Ticker
- Date
- Latest_Price
- Predicted_Return
- Predicted_Return_Percent

Predicted_Return is represented as a decimal. For example, 0.03 represents a predicted return of 3%.

## Part 2: LLM & News Sentiment Analysis

This module reads recent news headlines for each stock, asks an LLM for a
sentiment score from -1 (very negative) to +1 (very positive) plus a short
reason, and writes a plain-English explanation of the final plan.

The rule it follows: **the LLM handles words, the code handles numbers.**
The sentiment prompt contains only the stock symbol and its headlines, with
no prices and nothing to calculate. In the explanation prompt, every number
is already worked out and formatted by our code, and the app lists any
number in the explanation that was not in the prompt.

### Setup

1. Copy `.env.example` to `.env` in the project folder.
2. Get a free Gemini key at https://aistudio.google.com (sign in with a
   Google account, then **Get API key**) and paste it after
   `GEMINI_API_KEY=`.

A Groq key (`GROQ_API_KEY`) also works instead. The model can be changed
with `LLM_MODEL` (default `gemini-flash-latest`).

`.env` is ignored by git. Never commit API keys.

### News source

Headlines are stored in `data/news_headlines.csv` with these columns:
`Ticker, Published, Headline, Source`. `Published` is a UTC timestamp.

The file was downloaded from Finnhub. To refresh it, put a free
`FINNHUB_API_KEY` in `.env` and run:

```bash
py -m sentiment.fetch_news --days 30
```

Only headlines published **strictly before** the decision date (the last
date in the price history) and within the 14 days before it are used. The
code checks this with an assertion, so no news from the future can get in.

### Running the Sentiment Pipeline

```bash
py -m sentiment.pipeline
py -m sentiment.pipeline --offline
```

### Offline mode

The app works without an LLM. If the LLM is switched off, the key is
missing, the call fails, or the reply cannot be read, the stock gets
score `0.0` with reason `offline` and the app keeps running. The
explanation then comes from a fill-in-the-blanks template that uses
the same numbers.

### Integration

```python
from sentiment.pipeline import run_sentiment_pipeline
from sentiment.explainer import explain_plan

results = run_sentiment_pipeline(
    tickers=predictions["Ticker"],
    decision_date=predictions["Date"].max(),
    use_llm=True          # the GUI's LLM on/off toggle
)
sentiment = results["sentiment"]
combined = predictions.merge(sentiment, on="Ticker")

# After the portfolio and trades are planned (Part 3):
explanation = explain_plan(plan, use_llm=True)
explanation["text"]              # paragraph to show
explanation["prompt"]            # raw prompt to show next to it
explanation["invented_numbers"]  # numbers the LLM added (should be [])
```

`results["news_summary"]` has basic info about the news source (total
headlines, date range, count per stock) for display.

The sentiment DataFrame has one row per stock:

- Ticker
- Sentiment_Score (-1.0 to 1.0)
- Sentiment_Label (positive / neutral / negative)
- Sentiment_Reason (one short line)
- Headline_Count
- Sentiment_Mode (llm / offline / no news)
- Note (why it fell back to offline, if it did)
- Headlines (list of the headlines that were used)
- Prompt and Raw_Response (for display)

The `plan` passed to `explain_plan` is a dict. Its format is described
at the top of `sentiment/explainer.py`.

### Tests

```bash
py -m unittest discover tests
```

The tests use a fake LLM, so they run without a key or internet.

## Project Status

- Part 1: Completed and ready for integration
- Part 2: Completed and ready for integration (news file pending download)
- Part 3: Pending
