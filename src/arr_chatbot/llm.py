"""Minimal OpenRouter chat-completions client."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

log = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai/api/v1"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
ATTEMPTS = 3


class LLMError(Exception):
    pass


class _Retryable(LLMError):
    pass


class OpenRouter:
    def __init__(self, api_key: str, model: str, effort: str, *,
                 transport: httpx.AsyncBaseTransport | None = None, retry_delay: float = 2.0) -> None:
        self.model = model
        self.effort = effort
        self._retry_delay = retry_delay
        self._http = httpx.AsyncClient(
            base_url=BASE_URL, transport=transport, timeout=httpx.Timeout(300, connect=15),
            headers={"Authorization": f"Bearer {api_key}"},
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def check_key(self) -> None:
        try:
            r = await self._http.get("/key")
        except httpx.HTTPError as e:
            raise LLMError(f"OpenRouter unreachable: {type(e).__name__}") from e
        if r.status_code != 200:
            raise LLMError(f"OpenRouter rejected the API key (HTTP {r.status_code})")

    async def complete(self, messages: list[dict], tools: list[dict], *, allow_tools: bool = True) -> dict[str, Any]:
        """Return the assistant message, ready to be appended to the history."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "reasoning": {"effort": self.effort},
            "max_tokens": 32000,  # includes reasoning tokens
            "provider": {"sort": "price"},
        }
        if tools:
            payload |= {"tools": tools, "tool_choice": "auto" if allow_tools else "none"}
        for attempt in range(1, ATTEMPTS + 1):
            try:
                return await self._once(payload)
            except _Retryable as e:
                if attempt == ATTEMPTS:
                    raise
                log.warning("attempt %d failed: %s", attempt, e)
                await asyncio.sleep(self._retry_delay * 2 ** (attempt - 1))
        raise AssertionError("unreachable")

    async def _once(self, payload: dict) -> dict[str, Any]:
        try:
            r = await self._http.post("/chat/completions", json=payload)
        except httpx.HTTPError as e:
            raise _Retryable(f"OpenRouter unreachable: {type(e).__name__}") from e
        try:
            body = r.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        choice = (body.get("choices") or [{}])[0]
        # OpenRouter can report a provider failure in the body of an HTTP 200
        error = body.get("error") or choice.get("error")
        if r.status_code != 200 or error:
            error = error if isinstance(error, dict) else {}
            code = error.get("code") or r.status_code
            provider = (error.get("metadata") or {}).get("provider_name")
            if provider and code == 404:  # the model exists, but the provider's own API is failing
                raise _Retryable(f"{provider} is currently unavailable (seen through OpenRouter), try again later")
            cls = _Retryable if code in RETRY_STATUS else LLMError
            raise cls(f"OpenRouter error {code}: {str(error.get('message') or 'no details')[:300]}")
        raw = choice.get("message")
        if not raw:
            raise _Retryable("OpenRouter returned an empty response")

        usage = body.get("usage") or {}
        # With the user's own provider key, the real cost is the upstream one and `cost` is 0
        cost = usage.get("cost") or (usage.get("cost_details") or {}).get("upstream_inference_cost") or 0
        log.info("llm: %s prompt tokens (%s from cache) + %s completion tokens, $%.5f", usage.get("prompt_tokens"),
                 (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, usage.get("completion_tokens"), cost)

        message: dict[str, Any] = {"role": "assistant", "content": raw.get("content") or ""}
        # Reasoning must be sent back as is for the model to keep its train of thought between tool calls
        for key in ("tool_calls", "reasoning_details"):
            if raw.get(key):
                message[key] = raw[key]
        if not message["content"].strip() and not message.get("tool_calls"):
            if choice.get("finish_reason") == "length":
                raise LLMError("the answer exceeded the output token limit")
            raise _Retryable("the model returned an empty answer")
        return message
