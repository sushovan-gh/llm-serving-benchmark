"""Async HTTP client wrapping Ollama's native REST API.

Using a shared httpx.AsyncClient with an explicit connection pool prevents
ephemeral-port exhaustion under 50-user concurrency and keeps timeout behavior
predictable instead of relying on library defaults.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from llm_serving_benchmark.config import Settings
from llm_serving_benchmark.schemas import ChatCompletionRequest


class OllamaClientError(RuntimeError):
    """Raised when Ollama returns a non-2xx response or cannot be reached."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def build_ollama_chat_payload(request: ChatCompletionRequest, keep_alive: str) -> dict[str, Any]:
    """Translate an OpenAI ChatCompletionRequest into Ollama's /api/chat JSON body.

    Mapping max_tokens -> options.num_predict and temperature/top_p/seed explicitly
    ensures deterministic generation across load-test runs.
    """
    options: dict[str, Any] = {
        "temperature": request.temperature,
        "top_p": request.top_p,
    }
    if request.max_tokens is not None:
        options["num_predict"] = request.max_tokens
    if request.seed is not None:
        options["seed"] = request.seed
    if request.stop is not None:
        options["stop"] = [request.stop] if isinstance(request.stop, str) else request.stop

    return {
        "model": request.model,
        "messages": [{"role": m.role, "content": m.content} for m in request.messages],
        "stream": request.stream,
        "keep_alive": keep_alive,
        "options": options,
    }


class OllamaClient:
    """Thin async adapter over Ollama's /api/chat, /api/tags, and /api/ps endpoints."""

    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=settings.ollama_base_url,
            timeout=httpx.Timeout(
                connect=settings.connect_timeout_s,
                read=settings.request_timeout_s,
                write=30.0,
                pool=settings.request_timeout_s,
            ),
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
        )

    async def close(self) -> None:
        """Release pooled sockets only when this wrapper created the client."""
        if self._owns_client:
            await self._client.aclose()

    async def list_models(self) -> list[dict[str, Any]]:
        """Return installed models from Ollama's /api/tags endpoint."""
        try:
            resp = await self._client.get("/api/tags", timeout=10.0)
            resp.raise_for_status()
            return list(resp.json().get("models", []))
        except httpx.HTTPError as exc:
            raise OllamaClientError(f"Failed to list models from Ollama: {exc}") from exc

    async def list_running_models(self) -> list[dict[str, Any]]:
        """Return currently loaded models from /api/ps for health and memory checks."""
        try:
            resp = await self._client.get("/api/ps", timeout=10.0)
            resp.raise_for_status()
            return list(resp.json().get("models", []))
        except httpx.HTTPError as exc:
            raise OllamaClientError(f"Failed to query running models: {exc}") from exc

    async def chat(self, request: ChatCompletionRequest) -> dict[str, Any]:
        """Execute a non-streaming /api/chat call and return the parsed JSON body."""
        payload = build_ollama_chat_payload(request, self._settings.default_keep_alive)
        payload["stream"] = False
        try:
            resp = await self._client.post("/api/chat", json=payload)
            if resp.status_code >= 400:
                detail = resp.text.strip() or f"Ollama HTTP {resp.status_code}"
                raise OllamaClientError(detail, status_code=resp.status_code)
            return dict(resp.json())
        except httpx.TimeoutException as exc:
            raise OllamaClientError(f"Ollama timed out after {self._settings.request_timeout_s}s", status_code=504) from exc
        except httpx.HTTPError as exc:
            raise OllamaClientError(f"Ollama request failed: {exc}", status_code=502) from exc

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[dict[str, Any]]:
        """Stream NDJSON frames from Ollama's /api/chat endpoint as dicts.

        Using aiter_lines keeps memory flat even when 50 concurrent streams are open.
        """
        payload = build_ollama_chat_payload(request, self._settings.default_keep_alive)
        payload["stream"] = True
        try:
            async with self._client.stream("POST", "/api/chat", json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace").strip()
                    raise OllamaClientError(body or f"Ollama HTTP {resp.status_code}", status_code=resp.status_code)
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    yield dict(json.loads(line))
        except httpx.TimeoutException as exc:
            raise OllamaClientError(f"Ollama stream timed out after {self._settings.request_timeout_s}s", status_code=504) from exc
        except httpx.HTTPError as exc:
            raise OllamaClientError(f"Ollama stream failed: {exc}", status_code=502) from exc

    async def unload_model(self, model: str) -> None:
        """Evict a model from RAM immediately using keep_alive=0.

        On a 15 GB RAM host, unloading between model sweeps prevents OOM kills
        when switching from Q4 (~4.7 GB) to Q8 (~8.1 GB) or Llama 3.1 (~4.9 GB).
        """
        try:
            await self._client.post(
                "/api/generate",
                json={"model": model, "keep_alive": 0},
                timeout=30.0,
            )
        except httpx.HTTPError:
            # Best-effort eviction; callers continue even if the model was not loaded.
            pass
