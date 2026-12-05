"""llm_client.py -- one reliable client for the chat-completion API used throughout Part D.

Default mode (no configuration): every call goes to the offline mock, mock_llm.post(mock_llm.URL, ...).
Live mode: set LLM_MODE=live and LLM_API_KEY (or OPENROUTER_API_KEY) in the environment (e.g. from a
git-ignored .env file); optionally LLM_URL and LLM_MODEL. The same call_llm() then uses requests.post
against the real endpoint. No key is ever written in this code.
"""
import logging
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
NON_RETRYABLE = {400, 401, 404}

log = logging.getLogger("llm_client")
STATS = {"posts": 0, "rate_limited": 0, "length": 0}


class LLMError(RuntimeError):
    """Raised for a non-retryable HTTP status, or when the retry budget for 429 is exhausted."""

    def __init__(self, status_code, message):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


def reset_stats():
    """Zero the counters of posts, recovered rate limits and length-truncated replies."""
    STATS.update(posts=0, rate_limited=0, length=0)


def load_dotenv(path=".env"):
    """Copy KEY=VALUE lines of a git-ignored .env file into os.environ (existing variables win). Stdlib only."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()


def _live():
    """True when LLM_MODE=live is set in the environment."""
    return os.environ.get("LLM_MODE", "").lower() == "live"


def _endpoint():
    """Return (url, post_function, api_key) for the active mode."""
    if _live():
        import requests                                  # only needed in live mode
        key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise LLMError(401, "LLM_MODE=live but no LLM_API_KEY / OPENROUTER_API_KEY in the environment")
        return os.environ.get("LLM_URL", mock_llm.URL), requests.post, key
    return mock_llm.URL, mock_llm.post, "mock-key"


def build_headers(api_key):
    """Build the Authorization and Content-Type headers."""
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def build_payload(messages, temperature=0.0, max_tokens=300):
    """Build the chat-completion payload."""
    return {"model": os.environ.get("LLM_MODEL", MODEL) if _live() else MODEL, "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens}


def call_llm(messages, temperature=0.0, max_tokens=300, return_meta=False, url=None, headers=None):
    """Send one chat request and return the assistant text.

    - Returns the text only on HTTP 200.
    - Retries on 429 only, at most MAX_RETRIES times, sleeping BASE_DELAY * 2**n before retry n (n = 0, 1, 2).
    - Raises LLMError immediately (no retry) for 400, 401 and 404, and for any other non-200 status.
    - Logs a warning (and counts it in STATS["length"]) when finish_reason is "length".
    url / headers override the defaults (used only by the error demonstrations).
    With return_meta=True returns (text, {"finish_reason", "retries", "usage"}).
    """
    default_url, post, key = _endpoint()
    url = url or default_url
    headers = build_headers(key) if headers is None else headers
    payload = build_payload(messages, temperature, max_tokens)
    for attempt in range(MAX_RETRIES + 1):
        STATS["posts"] += 1
        resp = post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            body = resp.json()
            choice = body["choices"][0]
            text, finish = choice["message"]["content"], choice.get("finish_reason")
            if finish == "length":
                STATS["length"] += 1
                log.warning("reply truncated: finish_reason='length' (max_tokens=%s)", max_tokens)
            if return_meta:
                return text, {"finish_reason": finish, "retries": attempt, "usage": body.get("usage")}
            return text
        message = (resp.json().get("error") or {}).get("message", "") if resp.text else ""
        if resp.status_code == 429:
            if attempt == MAX_RETRIES:
                raise LLMError(429, f"rate limited after {MAX_RETRIES} retries")
            STATS["rate_limited"] += 1
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue
        raise LLMError(resp.status_code, message or "request failed")   # 400 / 401 / 404 / other: no retry
    raise LLMError(429, "unreachable")


def lc_messages_to_dicts(prompt_value):
    """Convert a LangChain prompt value (or list of messages) to the API's role/content dictionaries."""
    msgs = prompt_value.to_messages() if hasattr(prompt_value, "to_messages") else prompt_value
    role = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role[m.type], "content": m.content} for m in msgs]


def llm_from_prompt(prompt_value):
    """Plain function used inside LangChain chains: prompt value -> call_llm -> text."""
    return call_llm(lc_messages_to_dicts(prompt_value))
