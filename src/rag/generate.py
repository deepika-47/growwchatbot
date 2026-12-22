"""Groq-backed generation. The model emits citation IDs, never URLs."""

from __future__ import annotations

import asyncio
import inspect
import json
import random
from collections.abc import AsyncIterator
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncGroq,
)

from src.config import Settings, get_settings
from src.errors import LLMTimeoutError, LLMUnavailableError
from src.rag.context import PromptContext
from src.rag.types import GeneratedAnswer

RETRY_JITTER_S = 0.25


def _retryable(exc: Exception) -> bool:
    """Retry transient provider faults only (timeouts, connections, 5xx/429)."""
    if isinstance(exc, (TimeoutError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code >= 500 or exc.status_code == 429
    return False


def _value(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)


def _content(response: Any) -> str:
    choices = _value(response, "choices") or []
    if not choices:
        return ""
    message = _value(choices[0], "message")
    return str(_value(message, "content") or "")


def _delta(chunk: Any) -> str:
    choices = _value(chunk, "choices") or []
    if not choices:
        return ""
    delta = _value(choices[0], "delta")
    return str(_value(delta, "content") or "")


def _parse_answer(payload: Any) -> GeneratedAnswer:
    if not isinstance(payload, dict):
        raise LLMTimeoutError("Generation response was not a JSON object.")
    answer = payload.get("answer")
    citation_id = payload.get("citation_id")
    refused = payload.get("refused")
    confidence = payload.get("confidence", 0.0)
    if not isinstance(answer, str) or not answer.strip():
        raise LLMTimeoutError("Generation response had no answer text.")
    if isinstance(citation_id, bool) or not isinstance(citation_id, int):
        raise LLMTimeoutError("Generation response had an invalid citation_id.")
    if not isinstance(refused, bool):
        raise LLMTimeoutError("Generation response had an invalid refused flag.")
    try:
        score = float(confidence)
    except (TypeError, ValueError) as exc:
        raise LLMTimeoutError("Generation response had an invalid confidence.") from exc
    reason = payload.get("refusal_reason")
    return GeneratedAnswer(
        answer=answer.strip(),
        citation_id=citation_id,
        refused=refused,
        confidence=score,
        refusal_reason=str(reason) if reason is not None else None,
    )


class GroqGenerator:
    """Async Groq client with retries, JSON mode and plain-text streaming."""

    def __init__(self, settings: Settings | None = None, *, client: Any | None = None):
        self.settings = settings if settings is not None else get_settings()
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = AsyncGroq(
                api_key=self.settings.groq_api_key,
                timeout=self.settings.llm_timeout_s,
                max_retries=0,
            )
        return self._client

    async def aclose(self) -> None:
        closer = getattr(self._client, "close", None)
        if closer is None:
            return
        result = closer()
        if inspect.isawaitable(result):
            await result

    async def _request(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool,
        json_mode: bool,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.settings.groq_model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "top_p": self.settings.top_p,
            "max_tokens": self.settings.max_answer_tokens,
            "timeout": self.settings.llm_timeout_s,
            "stream": stream,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_exc: Exception | None = None
        for attempt in range(self.settings.llm_retries + 1):
            try:
                return await asyncio.wait_for(
                    self.client.chat.completions.create(**kwargs),
                    timeout=self.settings.llm_timeout_s,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - provider errors vary by SDK
                last_exc = exc
                if attempt < self.settings.llm_retries and _retryable(exc):
                    await asyncio.sleep(random.uniform(0, RETRY_JITTER_S))
                    continue
                break
        if isinstance(last_exc, (TimeoutError, APITimeoutError)):
            raise LLMTimeoutError("The language model timed out.") from last_exc
        raise LLMUnavailableError("The language model is unavailable.") from last_exc

    async def generate(self, prompt: PromptContext) -> GeneratedAnswer:
        messages = prompt.messages()
        payload: Any = None
        for attempt in range(2):
            response = await self._request(messages, stream=False, json_mode=True)
            try:
                payload = json.loads(_content(response))
                break
            except (TypeError, ValueError) as exc:
                if attempt == 1:
                    raise LLMTimeoutError(
                        "The language model returned invalid JSON."
                    ) from exc
                messages = [
                    *messages,
                    {"role": "user", "content": "Return valid JSON only."},
                ]
        return _parse_answer(payload)

    async def stream(self, prompt: PromptContext) -> AsyncIterator[str]:
        response = await self._request(prompt.messages(), stream=True, json_mode=False)
        try:
            async with asyncio.timeout(self.settings.llm_timeout_s):
                async for chunk in response:
                    token = _delta(chunk)
                    if token:
                        yield token
        except TimeoutError as exc:
            raise LLMTimeoutError("The language model stream timed out.") from exc
        finally:
            closer = getattr(response, "aclose", None)
            if closer is not None:
                result = closer()
                if inspect.isawaitable(result):
                    await result
