"""Thin OpenAI-compatible chat client driven by environment variables."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv()

_DEFAULT_BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
}


class EnvLLMClient:
    """Chat completions via ``GA_LLM_*`` env vars, with provider fallbacks.

    Resolution order for the API key:
      ``GA_LLM_API_KEY``, ``OPENROUTER_API_KEY``, ``GROQ_API_KEY``, ``OPENAI_API_KEY``.
    Override URL / model with ``GA_LLM_BASE_URL`` and ``GA_LLM_MODEL``.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.api_key = api_key or _resolve_api_key()
        self.base_url = base_url or os.environ.get("GA_LLM_BASE_URL") or _resolve_base_url()
        self.model = model or os.environ.get("GA_LLM_MODEL") or _resolve_model()
        self.timeout_s = timeout_s
        if not self.api_key:
            raise RuntimeError(
                "No LLM API key found. Set GA_LLM_API_KEY, OPENROUTER_API_KEY, "
                "GROQ_API_KEY, or OPENAI_API_KEY."
            )

    def complete(
        self,
        prompt: str,
        *,
        temperature: float = 1.0,
        max_tokens: int = 800,
    ) -> str:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            self.base_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LLM response shape: {data!r}") from exc


def _resolve_api_key() -> str:
    for name in ("GA_LLM_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def _resolve_base_url() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return _DEFAULT_BASE_URLS["openrouter"]
    if os.environ.get("GROQ_API_KEY"):
        return _DEFAULT_BASE_URLS["groq"]
    return _DEFAULT_BASE_URLS["openai"]


def _resolve_model() -> str:
    if os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("GA_LLM_MODEL"):
        return "google/gemini-2.5-flash-lite"
    if os.environ.get("GROQ_API_KEY") and not os.environ.get("GA_LLM_MODEL"):
        return "llama-3.1-8b-instant"
    return os.environ.get("GA_LLM_MODEL") or "gpt-4o-mini"
