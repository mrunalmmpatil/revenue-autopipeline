"""Thin LLM chat client over the OpenAI SDK.

OpenRouter and Groq both expose OpenAI-compatible APIs, so provider choice is
just a base_url + key (resolved by LLMConfig). Temperature is pinned to 0 and
max_tokens is bounded by config — the planner budget is ≤3 calls per run plus
≤1 corrective retry each (NFR-4).

The ``openai`` package is an optional extra; it is imported lazily so the
offline pipeline never needs it.
"""

from __future__ import annotations

import logging

from autopipeline.config import LLMConfig

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Transport-level failure: connection, HTTP error, malformed response."""


class LLMTimeoutError(LLMError):
    """The request exceeded llm.timeout_s."""


class LLMClient:
    def __init__(self, config: LLMConfig):
        api_key = config.resolve_api_key()
        if not api_key:
            raise ValueError(
                f"No API key for provider '{config.provider}' "
                "(set the provider env var or AUTOPIPELINE_LLM__API_KEY)."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMError(
                "The 'openai' package is not installed. Install with: "
                'pip install "autopipeline[llm]"'
            ) from exc
        self._config = config
        # OpenRouter app-attribution headers (optional but recommended by their docs)
        default_headers = (
            {"X-Title": "revenue-autopipeline"} if config.provider == "openrouter" else None
        )
        self._client = OpenAI(
            base_url=config.resolved_base_url(),
            api_key=api_key,
            timeout=config.timeout_s,
            max_retries=0,
            default_headers=default_headers,
        )

    @property
    def model_id(self) -> str:
        return self._config.model

    def complete(self, system: str, user: str, model: str | None = None) -> str:
        """One chat completion; returns the assistant text or raises LLMError."""
        import openai

        try:
            response = self._client.chat.completions.create(
                model=model or self._config.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.0,
                max_tokens=self._config.max_tokens,
            )
        except openai.APITimeoutError as exc:
            raise LLMTimeoutError(f"LLM request timed out after {self._config.timeout_s}s") from exc
        except Exception as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        if not response.choices or response.choices[0].message.content is None:
            raise LLMError("LLM returned an empty response.")
        return response.choices[0].message.content
