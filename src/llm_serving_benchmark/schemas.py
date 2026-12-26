"""OpenAI-compatible Pydantic v2 schemas for chat completions, models, and health.

Matching the OpenAI wire format lets standard clients and our asyncio load tester
swap between local Ollama and any OpenAI-compatible inference server without
rewriting request/response parsing.
"""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single message in an OpenAI chat conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


class StreamOptions(BaseModel):
    """Optional streaming flags supported by OpenAI clients."""

    include_usage: bool = True


class ChatCompletionRequest(BaseModel):
    """Subset of OpenAI /v1/chat/completions parameters relevant to local benchmarking."""

    model: str = Field(..., min_length=1, description="Ollama model tag, e.g. qwen2.5:7b-instruct-q4_K_M")
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=128, ge=1, le=8192)
    stream: bool = False
    stream_options: StreamOptions | None = None
    seed: int | None = None
    stop: list[str] | str | None = None


class UsageInfo(BaseModel):
    """Token counts reported by Ollama's eval_count / prompt_eval_count fields."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ChatCompletionChoice(BaseModel):
    """Non-streaming completion choice."""

    index: int = 0
    message: ChatMessage
    finish_reason: Literal["stop", "length"] = "stop"


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible non-streaming response payload."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo


class DeltaMessage(BaseModel):
    """Incremental message delta emitted inside an SSE chunk."""

    role: Literal["assistant"] | None = None
    content: str | None = None


class ChatCompletionChunkChoice(BaseModel):
    """Single choice inside a streaming ChatCompletionChunk."""

    index: int = 0
    delta: DeltaMessage
    finish_reason: Literal["stop", "length"] | None = None


class ChatCompletionChunk(BaseModel):
    """OpenAI-compatible SSE chunk payload."""

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: UsageInfo | None = None


class ModelCard(BaseModel):
    """Entry in GET /v1/models."""

    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "ollama-local"
    size_bytes: int | None = None
    quantization: str | None = None


class ModelListResponse(BaseModel):
    """OpenAI-compatible GET /v1/models response."""

    object: Literal["list"] = "list"
    data: list[ModelCard]


class HealthResponse(BaseModel):
    """Service liveness and upstream Ollama reachability check."""

    status: Literal["ok", "degraded"]
    ollama_reachable: bool
    ollama_base_url: str
    loaded_models: list[str] = Field(default_factory=list)
