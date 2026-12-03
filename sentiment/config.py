import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

NEWS_PATH = PROJECT_DIR / "data" / "news_headlines.csv"
STOCK_HISTORY_PATH = PROJECT_DIR / "data" / "stock_history.csv"

# Only headlines from this many days before the decision date are used.
LOOKBACK_DAYS = 14

# Most headlines sent to the LLM for one stock.
MAX_HEADLINES = 10

# Words that show a headline is really about the company. News feeds
# tag many unrelated stories with a ticker; a headline is only used if
# it mentions one of these. Tickers not listed here keep every headline.
COMPANY_NAMES = {
    "AAPL": ["AAPL", "Apple", "iPhone"],
    "AMZN": ["AMZN", "Amazon", "AWS"],
    "GOOGL": ["GOOGL", "GOOG", "Google", "Alphabet", "YouTube"],
    "JPM": ["JPM", "JPMorgan", "JP Morgan", "Chase", "Dimon"],
    "KO": ["Coca-Cola", "Coca Cola", "Coke"],
    "META": ["Meta", "Facebook", "Instagram", "WhatsApp",
             "Zuckerberg"],
    "MSFT": ["MSFT", "Microsoft", "Azure"],
    "NVDA": ["NVDA", "Nvidia"],
    "TSLA": ["TSLA", "Tesla"],
    "WMT": ["WMT", "Walmart"],
}


def load_env_file(path=PROJECT_DIR / ".env"):
    # Read KEY=VALUE lines from a local .env file (ignored by git),
    # so API keys never have to be written into the code.
    if not path.exists():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")

        # Values already set in the environment win.
        os.environ.setdefault(key, value)


def get_setting(name, default=None):
    load_env_file()
    value = os.environ.get(name, "").strip()
    return value or default
