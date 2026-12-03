"""
Talk to an LLM through an OpenAI-style chat endpoint.

Google Gemini is the default (free key from https://aistudio.google.com,
sign in with a Google account). Groq also works. The app uses whichever
key is in the .env file; set LLM_PROVIDER to force one.
"""

import requests

from sentiment.config import get_setting

PROVIDERS = {
    "gemini": {
        "url": "https://generativelanguage.googleapis.com"
               "/v1beta/openai/chat/completions",
        "key": "GEMINI_API_KEY",
        # "latest" always points at Google's current Flash model.
        "model": "gemini-flash-latest"
    },
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "key": "GROQ_API_KEY",
        "model": "llama-3.1-8b-instant"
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
    name = provider_name()
    if name is None:
        return None
    return get_setting("LLM_MODEL", PROVIDERS[name]["model"])


def call_llm(system_prompt, user_prompt,
             temperature=0.0, max_tokens=300, timeout=60):
    name = provider_name()
    if name is None:
        raise LLMUnavailable(
            "no API key set (GEMINI_API_KEY or GROQ_API_KEY)"
        )

    info = PROVIDERS[name]
    api_key = get_setting(info["key"])
    if not api_key:
        raise LLMUnavailable(f"{info['key']} is not set")

    body = {
        "model": model_name(),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    if name == "gemini":
        # Newer Gemini models "think" before answering, and that
        # thinking counts toward max_tokens. Keep thinking short and
        # leave enough room so the answer is not cut off.
        body["reasoning_effort"] = "low"
        body["max_tokens"] = max(max_tokens, 2048)

    try:
        response = requests.post(
            info["url"],
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json=body,
            timeout=timeout
        )
    except requests.RequestException as error:
        raise LLMUnavailable(f"connection failed: {error}")

    if response.status_code != 200:
        raise LLMUnavailable(
            f"{name} returned {response.status_code}: "
            f"{response.text[:200]}"
        )

    try:
        text = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise LLMUnavailable("unexpected API response format")

    if not text or not text.strip():
        raise LLMUnavailable("empty reply")

    return text.strip()
