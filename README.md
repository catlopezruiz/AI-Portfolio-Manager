# AI Portfolio Manager

A complete CS 4200 stock-trader application that combines:

- leakage-safe price and volume features;
- a feed-forward neural network that predicts continuous 20-trading-day returns;
- the Assignment 2 random-forest classifier and two baselines for comparison;
- LLM news sentiment with a fully functional offline fallback;
- sentiment-aware ranking and equal-dollar, whole-share allocation;
- a uniform-cost trade planner with fixed transaction fees and nonnegative cash;
- an LLM or template explanation whose raw prompt is displayed beside it; and
- a Tkinter GUI that exposes every required setting and result stage.

The LLM handles words. Python handles every price, share count, date filter, score calculation, allocation, fee, and running cash balance.

## Requirements

- Windows, macOS, or Linux with Tkinter available
- Python 3.13 recommended and tested
- Internet access only when using an online LLM or downloading fresh headlines

## Install

Using a virtual environment avoids conflicts with system Python packages.

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3.13 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

## Run the GUI

Windows:

```powershell
.\.venv\Scripts\python.exe run_app.py
```

macOS or Linux:

```bash
./.venv/bin/python run_app.py
```

The GUI starts in offline-safe mode. Choose the input files, change any settings, and select **Run Complete Pipeline**.

The interface lets the user set:

- price-history and news CSV files;
- validation and test start dates;
- hidden-layer sizes;
- learning rate, maximum epochs, and early-stopping patience;
- sentiment weight and number of stocks;
- available cash and fee per trade; and
- whether the LLM is enabled.

The result tabs show:

- input summaries, date ranges, embargo gaps, and normalization statistics;
- live training and validation loss curves;
- baseline, Assignment 2 forest, and ANN test results;
- per-stock expected returns, sentiment scores, reasons, final scores, and sentiment ablation;
- the equal-dollar goal portfolio;
- the minimum-fee trade order with running cash;
- the explanation and its complete raw prompt; and
- a stage-by-stage run log.

## LLM setup

The default online provider is Google Gemini. Groq is also supported.

1. Copy `.env.example` to `.env` in the project root.
2. Put a Gemini key after `GEMINI_API_KEY=` or a Groq key after `GROQ_API_KEY=`.
3. Select **Use LLM** in the GUI.

Optional `.env` settings:

```text
LLM_PROVIDER=gemini
LLM_MODEL=gemini-flash-latest
```

`.env` is ignored by Git. Do not commit API keys.

### Offline mode

No API key is required. Leave **Use LLM** unchecked, or run the CLI without `--llm`.

In offline mode:

- every stock with recent headlines gets sentiment `0.0` and reason `offline`;
- stocks without eligible headlines get sentiment `0.0` and reason `no recent headlines`;
- ranking falls back to expected-return order; and
- the written explanation comes from a deterministic template.

If an online call fails or its JSON cannot be parsed, that stock falls back to the same offline behavior and the pipeline continues.

## Complete command-line run

The same integrated pipeline can run without the GUI:

```powershell
.\.venv\Scripts\python.exe -m app.pipeline --output output\latest_run
```

Enable the configured LLM with `--llm`:

```powershell
.\.venv\Scripts\python.exe -m app.pipeline --llm --output output\online_run
```

Useful options include:

```text
--validation-start 2025-01-01
--test-start 2026-01-01
--hidden-layers 32,16
--learning-rate 0.001
--epochs 100
--patience 15
--sentiment-weight 0.20
--top-n 4
--cash 25000
--fee 5
```

The export contains CSV files for the split ranges, normalization statistics, model comparison, predictions and sentiment, ablation, goal portfolio, and trades. It also contains the explanation, raw prompt, and a JSON run summary.

## Input files

### Price history

Default: `data/stock_history.csv`

Required columns:

```text
Date,Ticker,Close,Volume
```

Rules enforced by the loader:

- dates and numeric values must parse;
- prices must be positive;
- volume cannot be negative;
- ticker/date pairs must be unique; and
- each ticker must have enough rows for 50-day features and a 20-day label.

### News headlines

Default: `data/news_headlines.csv`

Required columns:

```text
Ticker,Published,Headline
```

`Source` is optional. `Published` is parsed as UTC. Only relevant headlines published strictly before the decision date and within the configured 14-day window can enter a prompt.

To download fresh Finnhub headlines, add `FINNHUB_API_KEY` to `.env` and run:

```powershell
.\.venv\Scripts\python.exe -m sentiment.fetch_news --days 30
```

## Numeric pipeline

### Features and label

Each feature window ends one trading day before its decision row:

1. 5-day return
2. 20-day return
3. price divided by 50-day moving average
4. 20-day moving average divided by 50-day moving average
5. volume divided by 20-day average volume
6. 20-day return volatility

The label is the continuous forward 20-trading-day return.

### Splits, embargo, and normalization

Rows are sorted and split by date. Training rows whose labels cross into validation are removed. Validation rows whose labels cross into test are also removed. The GUI displays feature and label-end ranges for all three sets.

`StandardScaler` is fit only on training rows. Those same means and standard deviations transform validation, test, and candidate rows. The GUI displays both the raw training statistics and the scaled training mean/std check.

### Neural network

The ANN uses `MLPRegressor` with:

- configurable hidden layers, default `32,16`;
- ReLU hidden activations;
- one linear continuous output;
- Adam with configurable learning rate;
- MSE loss; and
- validation-based early stopping that restores the best epoch.

The held-out test set is used only for final evaluation.

## Sentiment, ranking, and ablation

The bundled headline file covers the final decision window, not the historical training period. Sentiment is therefore combined at the ranking stage, as specified in the written project requirements. Injecting final-window headlines into historical ANN rows would leak future information.

Expected returns and sentiment use different natural scales. The program first min-max scales candidate expected returns to `[-1, 1]` without changing their order, then applies:

```text
Final_Score = (1 - sentiment_weight) * Return_Score
              + sentiment_weight * Sentiment_Score
```

The GUI displays ranks with sentiment and with sentiment zeroed out, plus each stock's rank change. This is the required sentiment ablation. When the LLM is offline, both rankings are identical.

## Portfolio and planner

The top N stocks receive equal dollar budgets after reserving one transaction fee per stock. Share counts are floored to whole shares. Leftover cash stays in cash rather than making the allocation unequal.

The planner supports arbitrary current and target whole-share holdings. The integrated GUI starts from the cash entered by the user, as required by the project interface. It aggregates each ticker's required change into one transaction, then uses uniform-cost search to find a legal order. With a fixed fee per transaction, one transaction per changed ticker is fee-optimal. Every intermediate cash balance must remain nonnegative.

## Explanation safety

All numbers are calculated and formatted before the explanation prompt is constructed. The LLM is told to copy those facts and not calculate. The application displays:

- the complete raw prompt;
- the generated or offline explanation; and
- any numeric token found in the explanation that was absent from the prompt.

## Tests

Run the complete suite offline:

```powershell
.\.venv\Scripts\python.exe -m unittest discover tests -v
```

The tests cover feature timing, continuous labels, embargoes, training-only normalization, sentiment filtering and parsing, ranking and ablation, whole-share allocation, fee-optimal cash-safe planning, explanation number checks, and a complete offline integration run.


## Project layout

```text
app/          integrated pipeline and GUI
planning/     uniform-cost trade planner
portfolio/    ranking and equal-dollar allocation
prediction/   features, splitting, ANN, forest, evaluation, predictions
sentiment/    news loading, LLM client, scoring, and explanation
tests/        unit and end-to-end tests
data/         bundled price and headline sources
```
