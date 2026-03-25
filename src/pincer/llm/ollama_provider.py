"""
Ollama provider implementation.

Uses OpenAI-compatible API at localhost:11434/v1 with AsyncOpenAI.
Supports: function calling (tool use), streaming, vision.
Runs locally — no API key required, no cloud costs.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

import openai
from openai import AsyncOpenAI

from pincer.exceptions import LLMError, LLMRateLimitError
from pincer.llm._openai_common import (
    convert_messages_to_openai,
    convert_tools_to_openai,
    parse_openai_response,
)
from pincer.llm.base import BaseLLMProvider, LLMMessage, LLMResponse

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from openai.types.chat import ChatCompletion

    from pincer.config import Settings

logger = logging.getLogger(__name__)


class OllamaProvider(BaseLLMProvider):
    """Ollama local LLM provider via OpenAI-compatible API."""

    MODEL_MAP: dict[str, str] = {
        "claude-sonnet-4-5-20250929": "mistral",
        "claude-haiku-4-5-20251001": "mistral",
        "gpt-4o": "mistral",
        "gpt-4o-mini": "mistral",
    }

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = AsyncOpenAI(
            api_key="ollama",  # Ollama doesn't require an API key
            base_url=settings.ollama_base_url,
            max_retries=0,  # _call_with_retry handles retries; avoid compounding
        )
        self._default_model = settings.ollama_model
        self._default_max_tokens = settings.max_tokens
        self._default_temperature = settings.temperature
        logger.info(
            "OllamaProvider initialised — base_url=%s, model=%s",
            settings.ollama_base_url,
            self._default_model,
        )

    def _resolve_model(self, model: str) -> str:
        """Resolve model name, mapping cloud model names to local Ollama models."""
        mapped = self.MODEL_MAP.get(model)
        if mapped:
            logger.debug("Model mapped: %s -> %s", model, mapped)
            return mapped
        # If the model isn't in the map, use it as-is (user specified an Ollama model directly)
        return model

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        system: str | None = None,
    ) -> LLMResponse:
        resolved_model = self._resolve_model(model) if model else self._default_model
        tool_count = len(tools) if tools else 0
        logger.debug(
            "Ollama complete() — model=%s, messages=%d, tools=%d, max_tokens=%s, temperature=%s",
            resolved_model,
            len(messages),
            tool_count,
            max_tokens or self._default_max_tokens,
            temperature if temperature is not None else self._default_temperature,
        )

        api_messages = convert_messages_to_openai(messages, system)
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "max_tokens": max_tokens or self._default_max_tokens,
            "temperature": temperature if temperature is not None else self._default_temperature,
            "messages": api_messages,
        }
        if tools:
            kwargs["tools"] = convert_tools_to_openai(tools)

        try:
            response = await self._call_with_retry(kwargs)
        except openai.APIConnectionError as e:
            logger.error(
                "Ollama connection failed — url=%s, error=%s",
                self._settings.ollama_base_url,
                e,
            )
            raise LLMError(
                f"Cannot connect to Ollama at {self._settings.ollama_base_url}. "
                "Is 'ollama serve' running? "
                f"Details: {e}"
            ) from e
        except openai.APIStatusError as e:
            logger.error("Ollama API error — status=%d, message=%s", e.status_code, e.message)
            raise LLMError(f"Ollama API error: {e.status_code} {e.message}") from e

        parsed = parse_openai_response(response)
        logger.debug(
            "Ollama complete() finished — model=%s, tokens=%d/%d (in/out), tool_calls=%d",
            parsed.model,
            parsed.input_tokens,
            parsed.output_tokens,
            len(parsed.tool_calls),
        )
        return parsed

    async def stream(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        system: str | None = None,
    ) -> AsyncIterator[str]:
        resolved_model = self._resolve_model(model) if model else self._default_model
        logger.debug(
            "Ollama stream() — model=%s, messages=%d",
            resolved_model,
            len(messages),
        )

        api_messages = convert_messages_to_openai(messages, system)
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "max_tokens": max_tokens or self._default_max_tokens,
            "temperature": temperature if temperature is not None else self._default_temperature,
            "messages": api_messages,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = convert_tools_to_openai(tools)

        chunk_count = 0
        try:
            stream = await self._client.chat.completions.create(**kwargs)
            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    chunk_count += 1
                    yield delta.content
        except openai.APIConnectionError as e:
            logger.error(
                "Ollama stream connection failed — url=%s, error=%s",
                self._settings.ollama_base_url,
                e,
            )
            raise LLMError(
                f"Cannot connect to Ollama at {self._settings.ollama_base_url}. "
                "Is 'ollama serve' running? "
                f"Details: {e}"
            ) from e
        except openai.RateLimitError as e:
            logger.warning("Ollama stream rate limited after %d chunks", chunk_count)
            raise LLMRateLimitError(retry_after=5.0) from e
        except openai.APIStatusError as e:
            logger.error("Ollama stream error — status=%d after %d chunks", e.status_code, chunk_count)
            raise LLMError(f"Ollama stream error: {e.status_code}") from e

        logger.debug("Ollama stream() finished — %d chunks yielded", chunk_count)

    async def close(self) -> None:
        await self._client.close()

    # ── Internal ─────────────────────────────────────────

    async def _call_with_retry(
        self,
        kwargs: dict[str, Any],
        max_retries: int = 3,
    ) -> ChatCompletion:
        for attempt in range(max_retries):
            try:
                return await self._client.chat.completions.create(**kwargs)
            except openai.APIConnectionError:
                if attempt == max_retries - 1:
                    raise
                wait = min(2.0 * (2**attempt), 15)
                logger.warning(
                    "Ollama connection failed, retrying in %.1fs (attempt %d/%d)",
                    wait,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(wait)
            except openai.RateLimitError as e:
                if attempt == max_retries - 1:
                    raise LLMRateLimitError(retry_after=5.0) from e
                wait = min(5.0 * (2**attempt), 60)
                logger.warning("Ollama rate limited, retrying in %.1fs", wait)
                await asyncio.sleep(wait)
        raise LLMError("Exhausted retries")
