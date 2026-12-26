"""Unit tests for Ollama NDJSON -> OpenAI SSE chunk translation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from llm_serving_benchmark.streaming import ollama_to_openai_sse


async def _iter_frames(frames: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
    for frame in frames:
        yield frame


def test_sse_emits_role_content_usage_and_done() -> None:
    frames = [
        {"message": {"role": "assistant", "content": "Hello"}, "done": False},
        {"message": {"role": "assistant", "content": " world"}, "done": False},
        {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 12,
            "eval_count": 2,
        },
    ]

    async def collect() -> list[str]:
        return [
            line
            async for line in ollama_to_openai_sse(
                _iter_frames(frames),
                model="qwen2.5:7b-instruct-q4_K_M",
                completion_id="chatcmpl-test123",
                include_usage=True,
            )
        ]

    lines = asyncio.run(collect())
    assert len(lines) == 4
    assert lines[-1] == "data: [DONE]\n\n"

    first = json.loads(lines[0].removeprefix("data: ").strip())
    assert first["id"] == "chatcmpl-test123"
    assert first["object"] == "chat.completion.chunk"
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": "Hello"}

    second = json.loads(lines[1].removeprefix("data: ").strip())
    assert second["choices"][0]["delta"] == {"content": " world"}

    final = json.loads(lines[2].removeprefix("data: ").strip())
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["usage"] == {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}


def test_sse_maps_length_finish_reason() -> None:
    frames = [
        {"message": {"role": "assistant", "content": "Truncated"}, "done": False},
        {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": 5,
            "eval_count": 1,
        },
    ]

    async def collect() -> list[str]:
        return [
            line
            async for line in ollama_to_openai_sse(
                _iter_frames(frames),
                model="llama3.1:8b-instruct-q4_K_M",
                include_usage=False,
            )
        ]

    lines = asyncio.run(collect())
    final = json.loads(lines[-2].removeprefix("data: ").strip())
    assert final["choices"][0]["finish_reason"] == "length"
    assert "usage" not in final
    assert lines[-1] == "data: [DONE]\n\n"
