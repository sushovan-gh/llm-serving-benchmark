"""FastAPI application exposing an OpenAI-compatible serving layer over Ollama.

Using a factory (create_app) lets tests inject a mocked OllamaClient without
monkey-patching module globals, while still exposing a default app instance
for uvicorn llm_serving_benchmark.api:app.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from llm_serving_benchmark.config import Settings
from llm_serving_benchmark.ollama_client import OllamaClient, OllamaClientError
from llm_serving_benchmark.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    HealthResponse,
    ModelCard,
    ModelListResponse,
)
from llm_serving_benchmark.streaming import (
    extract_usage,
    map_finish_reason,
    ollama_to_openai_sse,
)


def create_app(
    settings: Settings | None = None,
    ollama_client: OllamaClient | None = None,
) -> FastAPI:
    """Build and wire the FastAPI application with managed OllamaClient lifecycle."""
    cfg = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        client = ollama_client or OllamaClient(cfg)
        application.state.settings = cfg
        application.state.ollama = client
        try:
            yield
        finally:
            if ollama_client is None:
                await client.close()

    application = FastAPI(
        title="Local LLM Serving Wrapper (OpenAI-Compatible)",
        version="0.1.0",
        description="Thin FastAPI proxy over Ollama supporting streaming SSE and non-streaming chat completions.",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        client: OllamaClient = request.app.state.ollama
        try:
            running = await client.list_running_models()
            loaded = [str(m.get("name", "")) for m in running if m.get("name")]
            return HealthResponse(
                status="ok",
                ollama_reachable=True,
                ollama_base_url=cfg.ollama_base_url,
                loaded_models=loaded,
            )
        except OllamaClientError:
            return HealthResponse(
                status="degraded",
                ollama_reachable=False,
                ollama_base_url=cfg.ollama_base_url,
                loaded_models=[],
            )

    @application.get("/v1/models", response_model=ModelListResponse)
    async def list_models(request: Request) -> ModelListResponse:
        client: OllamaClient = request.app.state.ollama
        try:
            raw_models = await client.list_models()
        except OllamaClientError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        cards = [
            ModelCard(
                id=str(m.get("name", "")),
                size_bytes=int(m["size"]) if m.get("size") is not None else None,
                quantization=(m.get("details") or {}).get("quantization_level"),
            )
            for m in raw_models
            if m.get("name")
        ]
        return ModelListResponse(data=cards)

    @application.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        body: ChatCompletionRequest,
        request: Request,
    ) -> ChatCompletionResponse | StreamingResponse:
        client: OllamaClient = request.app.state.ollama
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

        if body.stream:
            include_usage = body.stream_options.include_usage if body.stream_options else True
            frames = client.stream_chat(body)

            async def event_stream() -> AsyncIterator[str]:
                try:
                    async for sse_line in ollama_to_openai_sse(
                        frames=frames,
                        model=body.model,
                        completion_id=completion_id,
                        include_usage=include_usage,
                    ):
                        yield sse_line
                except OllamaClientError as exc:
                    # Once HTTP 200 SSE headers are sent, surface upstream failures as an SSE error event.
                    yield f"event: error\ndata: {exc}\n\n"

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        try:
            raw = await client.chat(body)
        except OllamaClientError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        content = str((raw.get("message") or {}).get("content") or "")
        return ChatCompletionResponse(
            id=completion_id,
            created=int(time.time()),
            model=body.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason=map_finish_reason(raw.get("done_reason")),
                )
            ],
            usage=extract_usage(raw),
        )

    return application


app = create_app()
