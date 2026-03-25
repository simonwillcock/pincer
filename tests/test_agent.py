"""Tests for the ReAct agent loop."""

import pytest

from pincer.core.agent import Agent, AgentResponse, StreamChunk, StreamEventType
from pincer.exceptions import LLMError
from pincer.llm.base import LLMResponse, ToolCall


@pytest.mark.asyncio
async def test_simple_response(settings, mock_llm, session_manager, cost_tracker, tool_registry):
    agent = Agent(settings, mock_llm, session_manager, cost_tracker, tool_registry)
    result = await agent.handle_message("user1", "test", "Hello!")
    assert isinstance(result, AgentResponse)
    assert result.text == "Hello! I'm Pincer."
    assert result.tool_calls_made == 0


@pytest.mark.asyncio
async def test_tool_call_loop(settings, mock_llm, session_manager, cost_tracker, tool_registry):
    # First call: LLM wants to use a tool
    mock_llm.complete.side_effect = [
        LLMResponse(
            content="",
            tool_calls=[ToolCall(id="tc1", name="greet", arguments={"name": "World"})],
            model="test",
            input_tokens=50,
            output_tokens=30,
            stop_reason="tool_use",
        ),
        # Second call: LLM produces final text after seeing tool result
        LLMResponse(
            content="The greeting is: Hello, World!",
            model="test",
            input_tokens=80,
            output_tokens=20,
            stop_reason="end_turn",
        ),
    ]

    agent = Agent(settings, mock_llm, session_manager, cost_tracker, tool_registry)
    result = await agent.handle_message("user1", "test", "Greet the world")

    assert "Hello, World!" in result.text
    assert result.tool_calls_made == 1
    assert mock_llm.complete.call_count == 2


@pytest.mark.asyncio
async def test_tool_not_found(settings, mock_llm, session_manager, cost_tracker, tool_registry):
    mock_llm.complete.side_effect = [
        LLMResponse(
            content="",
            tool_calls=[ToolCall(id="tc1", name="nonexistent", arguments={})],
            model="test",
            input_tokens=50,
            output_tokens=30,
            stop_reason="tool_use",
        ),
        LLMResponse(
            content="Sorry, that tool isn't available.",
            model="test",
            input_tokens=80,
            output_tokens=20,
            stop_reason="end_turn",
        ),
    ]

    agent = Agent(settings, mock_llm, session_manager, cost_tracker, tool_registry)
    result = await agent.handle_message("user1", "test", "Use nonexistent tool")
    # Agent should handle gracefully — the LLM gets an error and responds
    assert result.text == "Sorry, that tool isn't available."


@pytest.mark.asyncio
async def test_handle_message_connection_error(settings, mock_llm, session_manager, cost_tracker, tool_registry):
    """handle_message returns a friendly message when the LLM provider is unreachable."""
    mock_llm.complete.side_effect = LLMError(
        "Cannot connect to Ollama at http://localhost:11434/v1. Is 'ollama serve' running?"
    )

    agent = Agent(settings, mock_llm, session_manager, cost_tracker, tool_registry)
    result = await agent.handle_message("user1", "test", "Hello!")

    assert isinstance(result, AgentResponse)
    assert "couldn't reach the language model" in result.text
    assert "ollama serve" in result.text


@pytest.mark.asyncio
async def test_handle_message_stream_connection_error(settings, mock_llm, session_manager, cost_tracker, tool_registry):
    """handle_message_stream yields a DONE chunk with friendly message on connection failure."""
    mock_llm.complete.side_effect = LLMError(
        "Cannot connect to Ollama at http://localhost:11434/v1. Is 'ollama serve' running?"
    )

    agent = Agent(settings, mock_llm, session_manager, cost_tracker, tool_registry)
    chunks = []
    async for chunk in agent.handle_message_stream("user1", "test", "Hello!"):
        chunks.append(chunk)

    assert len(chunks) == 1
    assert chunks[0].type == StreamEventType.DONE
    assert "couldn't reach the language model" in chunks[0].content
    assert "ollama serve" in chunks[0].content
