"""Integration tests for FastAPI endpoints using a mocked OllamaClient."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi.testclient import TestClient

from llm_serving_benchmark.api import create_app
from llm_serving_benchmark.config import Settings
from llm_serving_benchmark.ollama_client import OllamaClient, OllamaClientError
from llm_serving_benchmark.schemas import ChatCompletionRequest


class FakeOllamaClient(OllamaClient):
    """In-memory stub avoiding live network calls during unit tests."""

    def __init__(self, fail_upstream: bool = False) -> None:
        self._fail_upstream = fail_upstream

    async def close(self) -> None:
        return None

    async def list_models(self) -> list[dict[str, Any]]:
        if self._fail_upstream:
            raise OllamaClientError("upstream down", status_code=502)
        return [
            {
                "name": "qwen2.5:7b-instruct-q4_K_M",
                "size": 4683087332,
                "details": {"quantization_level": "Q4_K_M"},
            }
        ]

    async def list_running_models(self) -> list[dict[str, Any]]:
        if self._fail_upstream:
            raise OllamaClientError("upstream down", status_code=502)
        return [{"name": "qwen2.5:7b-instruct-q4_K_M"}]

    async def chat(self, request: ChatCompletionRequest) -> dict[str, Any]:
        if self._fail_upstream:
            raise OllamaClientError("timeout", status_code=504)
        return {
            "model": request.model,
            "message": {"role": "assistant", "content": "Paris is the capital of France."},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 7,
        }

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[dict[str, Any]]:
        if self._fail_upstream:
            raise OllamaClientError("stream timeout", status_code=504)
        yield {"message": {"role": "assistant", "content": "Paris"}, "done": False}
        yield {"message": {"role": "assistant", "content": "."}, "done": False}
        yield {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 2,
        }


def test_health_ok() -> None:
    app = create_app(settings=Settings(), ollama_client=FakeOllamaClient())
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["ollama_reachable"] is True
    assert body["loaded_models"] == ["qwen2.5:7b-instruct-q4_K_M"]


def test_health_degraded_when_ollama_unreachable() -> None:
    app = create_app(settings=Settings(), ollama_client=FakeOllamaClient(fail_upstream=True))
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "degraded"
    assert resp.json()["ollama_reachable"] is False


def test_list_models() -> None:
    app = create_app(settings=Settings(), ollama_client=FakeOllamaClient())
    with TestClient(app) as client:
        resp = client.get("/v1/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == "qwen2.5:7b-instruct-q4_K_M"
    assert body["data"][0]["quantization"] == "Q4_K_M"


def test_chat_completions_non_streaming() -> None:
    app = create_app(settings=Settings(), ollama_client=FakeOllamaClient())
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen2.5:7b-instruct-q4_K_M",
                "messages": [{"role": "user", "content": "Capital of France?"}],
                "stream": False,
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "Paris is the capital of France."
    assert body["usage"]["total_tokens"] == 17


def test_chat_completions_streaming_sse() -> None:
    app = create_app(settings=Settings(), ollama_client=FakeOllamaClient())
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "qwen2.5:7b-instruct-q4_K_M",
                "messages": [{"role": "user", "content": "Capital of France?"}],
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            data_lines = [line for line in resp.iter_lines() if line.startswith("data: ")]

    assert data_lines[-1] == "data: [DONE]"
    chunks = [json.loads(line.removeprefix("data: ")) for line in data_lines[:-1]]
    combined = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert combined == "Paris."
    assert chunks[-1]["usage"]["completion_tokens"] == 2


def test_chat_completions_upstream_error_propagates_status() -> None:
    app = create_app(settings=Settings(), ollama_client=FakeOllamaClient(fail_upstream=True))
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen2.5:7b-instruct-q4_K_M",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": False,
            },
        )
    assert resp.status_code == 504
