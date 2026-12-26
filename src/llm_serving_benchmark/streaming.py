"""Server-Sent Events (SSE) formatting from Ollama NDJSON frames to OpenAI chunks.

Keeping SSE translation as a pure async generator decoupled from FastAPI lets us
unit-test every edge case (role prelude, empty deltas, finish_reason mapping,
final usage chunk, and [DONE] sentinel) without spinning up an HTTP server.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

from llm_serving_benchmark.schemas import (
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    DeltaMessage,
    UsageInfo,
)


def map_finish_reason(done_reason: str | None) -> Literal["stop", "length"]:
    """Map Ollama's done_reason onto OpenAI's finish_reason vocabulary."""
    if done_reason == "length":
        return "length"
    return "stop"


def format_sse_data(payload: str) -> str:
    """Wrap a single JSON payload or sentinel in an SSE data frame."""
    return f"data: {payload}\n\n"


def extract_usage(ollama_frame: dict[str, Any]) -> UsageInfo:
    """Extract token counts from Ollama's final frame."""
    prompt_tokens = int(ollama_frame.get("prompt_eval_count") or 0)
    completion_tokens = int(ollama_frame.get("eval_count") or 0)
    return UsageInfo(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


async def ollama_to_openai_sse(
    frames: AsyncIterator[dict[str, Any]],
    model: str,
    completion_id: str | None = None,
    include_usage: bool = True,
) -> AsyncIterator[str]:
    """Convert Ollama NDJSON chat frames into OpenAI-compatible SSE lines.

    Emits:
      1. First delta with role="assistant" (and first token content if present)
         so clients measuring TTFT see the exact arrival of the first generated token.
      2. Subsequent content deltas.
      3. Final chunk with finish_reason (and optional usage) followed by data: [DONE].
    """
    cid = completion_id or f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    sent_role = False

    async for frame in frames:
        done = bool(frame.get("done", False))
        message = frame.get("message") or {}
        content = message.get("content") or ""

        if content:
            delta = DeltaMessage(
                role="assistant" if not sent_role else None,
                content=content,
            )
            sent_role = True
            chunk = ChatCompletionChunk(
                id=cid,
                created=created,
                model=model,
                choices=[ChatCompletionChunkChoice(index=0, delta=delta, finish_reason=None)],
            )
            yield format_sse_data(chunk.model_dump_json(exclude_none=True))

        if done:
            finish_reason = map_finish_reason(frame.get("done_reason"))
            final_chunk = ChatCompletionChunk(
                id=cid,
                created=created,
                model=model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta=DeltaMessage(role="assistant" if not sent_role else None),
                        finish_reason=finish_reason,
                    )
                ],
                usage=extract_usage(frame) if include_usage else None,
            )
            yield format_sse_data(final_chunk.model_dump_json(exclude_none=True))
            yield format_sse_data("[DONE]")
            return

    # Guard against upstream closing cleanly without a done=True frame.
    yield format_sse_data("[DONE]")
