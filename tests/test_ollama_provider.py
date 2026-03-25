"""Tests for the Ollama LLM provider."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pincer.config import Settings
from pincer.exceptions import LLMError
from pincer.llm.base import LLMMessage, LLMResponse, MessageRole, ToolCall
from pincer.llm.cost_tracker import calculate_cost


# ── Fixtures ─────────────────────────────────────────


@pytest.fixture
def ollama_settings(tmp_path: Path) -> Settings:
    """Settings configured for Ollama provider."""
    return Settings(
        default_provider="ollama",  # type: ignore[arg-type]
        data_dir=tmp_path / ".pincer",
        daily_budget_usd=100.0,
        ollama_base_url="http://localhost:11434/v1",
        ollama_model="mistral",
    )


@pytest.fixture
def mock_chat_completion() -> MagicMock:
    """A mock OpenAI ChatCompletion response."""
    message = MagicMock()
    message.content = "Hello from Ollama!"
    message.tool_calls = None

    choice = MagicMock()
    choice.message = message
    choice.finish_reason = "stop"

    usage = MagicMock()
    usage.prompt_tokens = 20
    usage.completion_tokens = 10

    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    response.model = "mistral"
    return response


@pytest.fixture
def mock_tool_call_completion() -> MagicMock:
    """A mock ChatCompletion with a tool call."""
    func = MagicMock()
    func.name = "web_search"
    func.arguments = json.dumps({"query": "weather today"})

    tool_call = MagicMock()
    tool_call.id = "call_123"
    tool_call.type = "function"
    tool_call.function = func

    message = MagicMock()
    message.content = ""
    message.tool_calls = [tool_call]

    choice = MagicMock()
    choice.message = message
    choice.finish_reason = "tool_calls"

    usage = MagicMock()
    usage.prompt_tokens = 30
    usage.completion_tokens = 15

    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    response.model = "mistral"
    return response


# ── Provider instantiation ───────────────────────────


def test_ollama_provider_init(ollama_settings: Settings) -> None:
    """OllamaProvider initialises with correct defaults."""
    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(ollama_settings)
    assert provider._default_model == "mistral"
    assert provider._default_max_tokens == ollama_settings.max_tokens
    assert provider._default_temperature == ollama_settings.temperature


def test_ollama_provider_custom_model(tmp_path: Path) -> None:
    """OllamaProvider respects a custom ollama_model setting."""
    settings = Settings(
        default_provider="ollama",  # type: ignore[arg-type]
        data_dir=tmp_path / ".pincer",
        daily_budget_usd=100.0,
        ollama_model="llama3.1",
    )
    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(settings)
    assert provider._default_model == "llama3.1"


# ── Model mapping ───────────────────────────────────


def test_model_map_resolves_cloud_models(ollama_settings: Settings) -> None:
    """Cloud model names are mapped to Ollama equivalents."""
    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(ollama_settings)
    assert provider._resolve_model("claude-sonnet-4-5-20250929") == "mistral"
    assert provider._resolve_model("gpt-4o") == "mistral"
    assert provider._resolve_model("gpt-4o-mini") == "mistral"


def test_model_map_passes_through_ollama_models(ollama_settings: Settings) -> None:
    """Ollama-native model names are passed through as-is."""
    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(ollama_settings)
    assert provider._resolve_model("codellama") == "codellama"
    assert provider._resolve_model("llama3.2:70b") == "llama3.2:70b"
    assert provider._resolve_model("phi3") == "phi3"


# ── Complete ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_complete_basic(
    ollama_settings: Settings,
    mock_chat_completion: MagicMock,
) -> None:
    """complete() returns a valid LLMResponse."""
    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(ollama_settings)
    provider._client = AsyncMock()
    provider._client.chat.completions.create = AsyncMock(return_value=mock_chat_completion)

    messages = [LLMMessage(role=MessageRole.USER, content="Hi")]
    response = await provider.complete(messages)

    assert isinstance(response, LLMResponse)
    assert response.content == "Hello from Ollama!"
    assert response.model == "mistral"
    assert response.input_tokens == 20
    assert response.output_tokens == 10
    assert response.stop_reason == "stop"
    assert not response.has_tool_calls


@pytest.mark.asyncio
async def test_complete_with_tools(
    ollama_settings: Settings,
    mock_tool_call_completion: MagicMock,
) -> None:
    """complete() parses tool calls correctly."""
    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(ollama_settings)
    provider._client = AsyncMock()
    provider._client.chat.completions.create = AsyncMock(return_value=mock_tool_call_completion)

    tools = [
        {
            "name": "web_search",
            "description": "Search the web",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        }
    ]
    messages = [LLMMessage(role=MessageRole.USER, content="What's the weather?")]
    response = await provider.complete(messages, tools=tools)

    assert response.has_tool_calls
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "web_search"
    assert response.tool_calls[0].arguments == {"query": "weather today"}
    assert response.tool_calls[0].id == "call_123"


@pytest.mark.asyncio
async def test_complete_with_system_prompt(
    ollama_settings: Settings,
    mock_chat_completion: MagicMock,
) -> None:
    """complete() passes system prompt to API."""
    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(ollama_settings)
    provider._client = AsyncMock()
    provider._client.chat.completions.create = AsyncMock(return_value=mock_chat_completion)

    messages = [LLMMessage(role=MessageRole.USER, content="Hi")]
    await provider.complete(messages, system="You are helpful.")

    call_kwargs = provider._client.chat.completions.create.call_args[1]
    assert call_kwargs["messages"][0]["role"] == "system"
    assert call_kwargs["messages"][0]["content"] == "You are helpful."


@pytest.mark.asyncio
async def test_complete_uses_default_model(
    ollama_settings: Settings,
    mock_chat_completion: MagicMock,
) -> None:
    """complete() uses ollama_model from settings when no model is specified."""
    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(ollama_settings)
    provider._client = AsyncMock()
    provider._client.chat.completions.create = AsyncMock(return_value=mock_chat_completion)

    messages = [LLMMessage(role=MessageRole.USER, content="Hi")]
    await provider.complete(messages)

    call_kwargs = provider._client.chat.completions.create.call_args[1]
    assert call_kwargs["model"] == "mistral"


@pytest.mark.asyncio
async def test_complete_resolves_explicit_model(
    ollama_settings: Settings,
    mock_chat_completion: MagicMock,
) -> None:
    """complete() resolves an explicit model through the MODEL_MAP."""
    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(ollama_settings)
    provider._client = AsyncMock()
    provider._client.chat.completions.create = AsyncMock(return_value=mock_chat_completion)

    messages = [LLMMessage(role=MessageRole.USER, content="Hi")]
    await provider.complete(messages, model="codellama")

    call_kwargs = provider._client.chat.completions.create.call_args[1]
    assert call_kwargs["model"] == "codellama"


# ── Connection error handling ────────────────────────


@pytest.mark.asyncio
async def test_complete_connection_error(ollama_settings: Settings) -> None:
    """complete() raises LLMError with helpful message on connection failure."""
    import openai

    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(ollama_settings)
    provider._client = AsyncMock()
    provider._client.chat.completions.create = AsyncMock(
        side_effect=openai.APIConnectionError(request=MagicMock())
    )

    messages = [LLMMessage(role=MessageRole.USER, content="Hi")]
    with pytest.raises(LLMError, match="ollama serve"):
        await provider.complete(messages)


@pytest.mark.asyncio
async def test_stream_connection_error(ollama_settings: Settings) -> None:
    """stream() raises LLMError with helpful message on connection failure."""
    import openai

    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(ollama_settings)
    provider._client = AsyncMock()
    provider._client.chat.completions.create = AsyncMock(
        side_effect=openai.APIConnectionError(request=MagicMock())
    )

    messages = [LLMMessage(role=MessageRole.USER, content="Hi")]
    with pytest.raises(LLMError, match="ollama serve"):
        async for _ in provider.stream(messages):
            pass


# ── Close ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_close(ollama_settings: Settings) -> None:
    """close() calls the underlying client close."""
    from pincer.llm.ollama_provider import OllamaProvider

    provider = OllamaProvider(ollama_settings)
    provider._client = AsyncMock()

    await provider.close()
    provider._client.close.assert_awaited_once()


# ── Cost tracking ────────────────────────────────────


def test_ollama_models_are_free() -> None:
    """Ollama models have zero cost in the pricing table."""
    for model in ["mistral", "llama3.1", "llama3.1:8b", "codellama", "gemma2", "phi3", "qwen2.5"]:
        cost = calculate_cost(model, input_tokens=10000, output_tokens=5000)
        assert cost == 0.0, f"Expected $0 for {model}, got ${cost}"


# ── Config validation ───────────────────────────────


def test_ollama_config_no_api_key_required(tmp_path: Path) -> None:
    """Ollama provider doesn't require any API key."""
    settings = Settings(
        default_provider="ollama",  # type: ignore[arg-type]
        data_dir=tmp_path / ".pincer",
    )
    assert settings.default_provider.value == "ollama"


def test_ollama_config_custom_base_url(tmp_path: Path) -> None:
    """Ollama base URL can be customised for remote instances."""
    settings = Settings(
        default_provider="ollama",  # type: ignore[arg-type]
        data_dir=tmp_path / ".pincer",
        ollama_base_url="http://gpu-server:11434/v1",
    )
    assert settings.ollama_base_url == "http://gpu-server:11434/v1"
