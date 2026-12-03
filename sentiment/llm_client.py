import requests

from sentiment.config import (
    GROQ_URL,
    DEFAULT_GROQ_MODEL,
    get_setting
)


class LLMUnavailable(Exception):
    # Raised when the LLM cannot be used: no key, no internet,
    # a server error, or an empty reply. Callers catch this and
    # switch to offline mode so the app keeps running.
    pass


def llm_available():
    # True when an API key is configured. It does not prove the
    # network is up; a failed call still falls back to offline.
    return bool(get_setting("GROQ_API_KEY"))


def model_name():
    return get_setting("GROQ_MODEL", DEFAULT_GROQ_MODEL)


def call_llm(system_prompt, user_prompt,
             temperature=0.0, max_tokens=300, timeout=30):
    api_key = get_setting("GROQ_API_KEY")
    if not api_key:
        raise LLMUnavailable("GROQ_API_KEY is not set")

    try:
        response = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": model_name(),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": temperature,
                "max_tokens": max_tokens
            },
            timeout=timeout
        )
    except requests.RequestException as error:
        raise LLMUnavailable(f"connection failed: {error}")

    if response.status_code != 200:
        raise LLMUnavailable(
            f"API returned {response.status_code}: "
            f"{response.text[:200]}"
        )

    try:
        text = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise LLMUnavailable("unexpected API response format")

    if not text or not text.strip():
        raise LLMUnavailable("empty reply")

    return text.strip()
