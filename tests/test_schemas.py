"""Unit tests for OpenAI-compatible Pydantic schemas and cost math."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_serving_benchmark.cost import RTX_4090_HOURLY_USD, cost_per_1m_tokens_usd
from llm_serving_benchmark.schemas import ChatCompletionRequest, ChatMessage


def test_chat_completion_request_defaults() -> None:
    req = ChatCompletionRequest(
        model="qwen2.5:7b-instruct-q4_K_M",
        messages=[ChatMessage(role="user", content="Hello")],
    )
    assert req.temperature == 0.0
    assert req.max_tokens == 128
    assert req.stream is False


def test_chat_completion_request_rejects_empty_messages() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest(model="qwen2.5:7b-instruct-q4_K_M", messages=[])


def test_chat_completion_request_rejects_invalid_temperature() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            model="qwen2.5:7b-instruct-q4_K_M",
            messages=[ChatMessage(role="user", content="Hi")],
            temperature=3.5,
        )


def test_cost_per_1m_tokens_formula() -> None:
    # At 100 tok/s, 1M tokens takes 10,000 s = 2.777... hr -> * $0.74/hr = $2.0555...
    cost = cost_per_1m_tokens_usd(100.0, hourly_rate_usd=RTX_4090_HOURLY_USD)
    assert cost is not None
    assert cost == pytest.approx((1_000_000.0 / 100.0 / 3600.0) * 0.74, rel=1e-6)


def test_cost_per_1m_tokens_zero_throughput() -> None:
    assert cost_per_1m_tokens_usd(0.0) is None
    assert cost_per_1m_tokens_usd(-5.0) is None
