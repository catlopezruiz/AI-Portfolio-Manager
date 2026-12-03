"""
Talk to an LLM through an OpenAI-style chat endpoint.

Google Gemini is the default (free key from https://aistudio.google.com,
sign in with a Google account). Groq also works. The app uses whichever
key is in the .env file; set LLM_PROVIDER to force one.
"""

import time

import requests

from sentiment.config import get_setting

PROVIDERS = {
    "gemini": {
        "url": "https://generativelanguage.googleapis.com"
               "/v1beta/openai/chat/completions",
        "key": "GEMINI_API_KEY",
        # "latest" always points at Google's current models. The
        # lighter ones are backups for when the main one is busy.
        "models": [
            "gemini-flash-latest",
            "gemini-flash-lite-latest",
            "gemini-2.5-flash"
        ]
    },
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "key": "GROQ_API_KEY",
        "models": ["llama-3.1-8b-instant"]
    }
}


class LLMUnavailable(Exception):
    # Raised when the LLM cannot be used: no key, no internet,
    # a server error, or an empty reply. Callers catch this and
    # switch to offline mode so the app keeps running.
    pass


def provider_name():
    # LLM_PROVIDER wins if set, otherwise the first provider that
    # has a key. None means no key at all (offline).
    chosen = (get_setting("LLM_PROVIDER") or "").lower()
    if chosen in PROVIDERS:
        return chosen

    for name, info in PROVIDERS.items():
        if get_setting(info["key"]):
            return name

    return None


def llm_available():
    # True when an API key is configured. It does not prove the
    # network is up; a failed call still falls back to offline.
    name = provider_name()
    return name is not None and bool(
        get_setting(PROVIDERS[name]["key"])
    )


def model_name():
    # The first model that will be tried.
    models = models_to_try()
    return models[0] if models else None


def models_to_try():
    # LLM_MODEL in .env pins one model. Otherwise Gemini tries its
    # main Flash model first, then lighter backups if it is busy.
    name = provider_name()
    if name is None:
        return []

    chosen = get_setting("LLM_MODEL")
    if chosen:
        return [chosen]

    return PROVIDERS[name]["models"]


# Answers that mean "busy, try again soon" rather than "you did
# something wrong".
RETRY_CODES = {429, 500, 502, 503, 504}

ATTEMPTS_PER_MODEL = 2
WAIT_SECONDS = 2

_last_model = None


def last_model_used():
    # The model that answered the most recent successful call.
    return _last_model


def _post(url, api_key, body, timeout):
    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json=body,
        timeout=timeout
    )

    if response.status_code != 200:
        return response.status_code, response.text[:200]

    try:
        text = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None, "unexpected API response format"

    if not text or not text.strip():
        return None, "empty reply"

    return 200, text.strip()


def call_llm(system_prompt, user_prompt,
             temperature=0.0, max_tokens=300, timeout=30):
    global _last_model

    name = provider_name()
    if name is None:
        raise LLMUnavailable(
            "no API key set (GEMINI_API_KEY or GROQ_API_KEY)"
        )

    info = PROVIDERS[name]
    api_key = get_setting(info["key"])
    if not api_key:
        raise LLMUnavailable(f"{info['key']} is not set")

    last_error = "no models to try"

    for model in models_to_try():
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        if name == "gemini":
            # Newer Gemini models "think" before answering, and that
            # thinking counts toward max_tokens. Keep thinking short
            # and leave room so the answer is not cut off.
            body["reasoning_effort"] = "low"
            body["max_tokens"] = max(max_tokens, 2048)

        for attempt in range(ATTEMPTS_PER_MODEL):
            try:
                status, text = _post(info["url"], api_key, body, timeout)
            except requests.RequestException as error:
                status, text = None, f"connection failed: {error}"

            if status == 200:
                _last_model = model
                return text

            last_error = f"{model}: {status or ''} {text}".strip()

            # A bad key will not fix itself: stop right away.
            if status in (400, 401, 403):
                raise LLMUnavailable(last_error)

            # Unknown model: move on to the next one.
            if status == 404:
                break

            if attempt < ATTEMPTS_PER_MODEL - 1:
                time.sleep(WAIT_SECONDS * (attempt + 1))

    raise LLMUnavailable(last_error)
