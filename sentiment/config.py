import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

NEWS_PATH = PROJECT_DIR / "data" / "news_headlines.csv"
STOCK_HISTORY_PATH = PROJECT_DIR / "data" / "stock_history.csv"

# Groq offers a free API with an OpenAI-style chat endpoint.
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"

# Only headlines from this many days before the decision date are used.
LOOKBACK_DAYS = 14

# Most headlines sent to the LLM for one stock.
MAX_HEADLINES = 10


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
