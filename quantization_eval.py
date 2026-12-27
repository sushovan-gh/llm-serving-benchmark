"""Quantization trade-off benchmark: qwen2.5:7b-instruct-q4_K_M vs qwen2.5:7b-instruct-q8_0.

Evaluates both quantizations on 10 fixed prompts spanning factual recall,
step-by-step reasoning, and strict output formatting. For every prompt we record:
  - TTFT (s), end-to-end latency (s), and decode speed (tokens/s)
  - Deterministic keyword / exact-match pass check against a reference answer
  - Local LLM-as-a-judge score (1-10) using qwen2.5:7b-instruct-q4_K_M by default (configurable via --judge-model)

Keeping generation and judging in separate passes ensures only one model is
loaded in the 15 GB host RAM at any moment.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

Q4_MODEL = "qwen2.5:7b-instruct-q4_K_M"
Q8_MODEL = "qwen2.5:7b-instruct-q8_0"


@dataclass(frozen=True)
class EvalPrompt:
    """Fixed evaluation prompt with reference answer and deterministic check."""

    prompt_id: str
    category: str
    prompt: str
    reference_answer: str
    required_keywords: tuple[str, ...]
    check_mode: str = "all_keywords"  # "all_keywords" or "json_keys"


EVAL_PROMPTS: list[EvalPrompt] = [
    EvalPrompt(
        prompt_id="q01_factual_http",
        category="factual",
        prompt="What HTTP status code means 'Too Many Requests' and what response header tells a client how long to wait? Answer in one concise sentence.",
        reference_answer="HTTP 429 (Too Many Requests), paired with the Retry-After header.",
        required_keywords=("429", "retry-after"),
    ),
    EvalPrompt(
        prompt_id="q02_factual_kvcache",
        category="factual",
        prompt="In transformer inference, which two tensors are cached per layer to avoid recomputing past tokens? Answer in one sentence.",
        reference_answer="The Key (K) and Value (V) tensors.",
        required_keywords=("key", "value"),
    ),
    EvalPrompt(
        prompt_id="q03_factual_tcp",
        category="factual",
        prompt="Name the three packets exchanged during a standard TCP handshake in exact order.",
        reference_answer="SYN, SYN-ACK, ACK.",
        required_keywords=("syn", "syn-ack", "ack"),
    ),
    EvalPrompt(
        prompt_id="q04_reasoning_batch",
        category="reasoning",
        prompt="A server processes 1 request at a time and each request takes 18 seconds. If 5 requests arrive at t=0 in FIFO order, what is the median (p50) completion time in seconds? Show the number clearly.",
        reference_answer="Completion times are 18, 36, 54, 72, 90 seconds, so the median (3rd request) is 54 seconds.",
        required_keywords=("54",),
    ),
    EvalPrompt(
        prompt_id="q05_reasoning_cost",
        category="reasoning",
        prompt="If a GPU costs $0.72 per hour and generates 100 tokens per second, how many dollars does it cost to generate 360,000 tokens? Show the calculation and final dollar amount.",
        reference_answer="360,000 tokens at 100 tok/s takes 3,600 seconds (1 hour), which costs $0.72.",
        required_keywords=("0.72",),
    ),
    EvalPrompt(
        prompt_id="q06_reasoning_vram",
        category="reasoning",
        prompt="Roughly how many gigabytes of weight memory does a 7-billion-parameter model need in FP16 (2 bytes per parameter) vs 4-bit quantization (0.5 bytes per parameter)? Give both numbers in GB.",
        reference_answer="About 14 GB in FP16 and about 3.5 GB in 4-bit quantization.",
        required_keywords=("14", "3.5"),
    ),
    EvalPrompt(
        prompt_id="q07_reasoning_logic",
        category="reasoning",
        prompt="All microservices in Cluster A use gRPC. Service X does not use gRPC. Can Service X be in Cluster A? Answer Yes or No and explain in one sentence.",
        reference_answer="No; by contrapositive, if Service X were in Cluster A it would use gRPC.",
        required_keywords=("no",),
    ),
    EvalPrompt(
        prompt_id="q08_format_json",
        category="format",
        prompt='Return ONLY a valid JSON object (no markdown fences, no extra text) with exact keys "language", "year", and "typed" for Python (year 1991, typed false).',
        reference_answer='{"language": "Python", "year": 1991, "typed": false}',
        required_keywords=("language", "year", "typed"),
        check_mode="json_keys",
    ),
    EvalPrompt(
        prompt_id="q09_format_csv",
        category="format",
        prompt="Output exactly 3 lines in CSV format with header 'metric,unit' followed by two rows: ttft in seconds and throughput in tokens_per_second. No markdown fences or extra text.",
        reference_answer="metric,unit\nttft,seconds\nthroughput,tokens_per_second",
        required_keywords=("metric,unit", "ttft", "throughput"),
    ),
    EvalPrompt(
        prompt_id="q10_format_code",
        category="format",
        prompt="Write a single Python function named clamp(x, lo, hi) that returns lo if x < lo, hi if x > hi, else x. Output only valid Python code.",
        reference_answer="def clamp(x, lo, hi):\n    return max(lo, min(x, hi))",
        required_keywords=("def clamp(", "return"),
    ),
]


def deterministic_match(prompt: EvalPrompt, response_text: str) -> bool:
    """Check whether the model response satisfies the prompt's objective check."""
    cleaned = response_text.strip()
    if prompt.check_mode == "json_keys":
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            return False
        if not isinstance(obj, dict):
            return False
        return all(k in obj for k in prompt.required_keywords)

    lowered = cleaned.lower()
    return all(kw.lower() in lowered for kw in prompt.required_keywords)


async def unload_model(ollama_url: str, model: str) -> None:
    """Evict model from RAM between passes."""
    async with httpx.AsyncClient(base_url=ollama_url, timeout=30.0) as client:
        try:
            await client.post("/api/generate", json={"model": model, "keep_alive": 0})
        except httpx.HTTPError:
            pass


async def unload_all_other_models(ollama_url: str, keep_model: str | None = None) -> None:
    """Evict every loaded model except keep_model and wait until Ollama releases RAM.

    On a 15 GB RAM host with zero swap, loading an 8.1 GB Q8 model while a 4.7 GB
    Q4 model is still unloading causes Ollama to return HTTP 500. Polling /api/ps
    ensures the eviction completes before warmup starts.
    """
    async with httpx.AsyncClient(base_url=ollama_url, timeout=30.0) as client:
        try:
            ps_resp = await client.get("/api/ps")
            ps_resp.raise_for_status()
            loaded = [str(m.get("name", "")) for m in ps_resp.json().get("models", []) if m.get("name")]
            to_evict = [name for name in loaded if name != keep_model]
            for name in to_evict:
                await client.post("/api/generate", json={"model": name, "keep_alive": 0})
            if to_evict:
                for _ in range(15):
                    await asyncio.sleep(1.0)
                    check = await client.get("/api/ps")
                    if check.status_code != 200:
                        break
                    still = [str(m.get("name", "")) for m in check.json().get("models", []) if m.get("name")]
                    if not any(name in still for name in to_evict):
                        break
        except httpx.HTTPError:
            pass


async def stream_generate(
    client: httpx.AsyncClient,
    model: str,
    prompt_text: str,
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    """Call POST /v1/chat/completions with stream=True and collect text + timing."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft_s: float | None = None
    parts: list[str] = []
    completion_tokens = 0

    async with client.stream("POST", "/v1/chat/completions", json=payload, timeout=timeout_s) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data_str = line.removeprefix("data: ").strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            choices = chunk.get("choices") or []
            if choices:
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    parts.append(content)
            if chunk.get("usage"):
                completion_tokens = int(chunk["usage"].get("completion_tokens") or 0)

    total_s = time.perf_counter() - t0
    tokens = completion_tokens if completion_tokens > 0 else len(parts)
    decode_s = max(total_s - (ttft_s or 0.0), 1e-6)
    return {
        "response": "".join(parts).strip(),
        "ttft_s": round(ttft_s or total_s, 4),
        "total_s": round(total_s, 4),
        "completion_tokens": tokens,
        "tok_per_s": round(tokens / decode_s, 3) if tokens > 0 else 0.0,
    }


async def judge_answer(
    client: httpx.AsyncClient,
    judge_model: str,
    prompt: EvalPrompt,
    candidate_answer: str,
    timeout_s: float,
) -> tuple[int, str]:
    """Score a candidate answer 1-10 against the reference using a local Qwen judge."""
    judge_prompt = (
        "You are a strict technical grader. Score the candidate answer from 1 to 10 "
        "(10 = fully correct and follows all formatting constraints; 1 = wrong or off-topic).\n"
        f"Question: {prompt.prompt}\n"
        f"Reference answer: {prompt.reference_answer}\n"
        f"Candidate answer: {candidate_answer}\n\n"
        'Return ONLY JSON with keys "score" (integer 1-10) and "reason" (one short sentence).'
    )
    payload = {
        "model": judge_model,
        "messages": [{"role": "user", "content": judge_prompt}],
        "max_tokens": 96,
        "temperature": 0.0,
        "seed": 42,
        "stream": False,
    }
    resp = await client.post("/v1/chat/completions", json=payload, timeout=timeout_s)
    resp.raise_for_status()
    raw_text = str(resp.json()["choices"][0]["message"]["content"]).strip()

    # Parse JSON robustly even if wrapped in markdown fences.
    json_match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            score = max(1, min(10, int(parsed.get("score", 5))))
            reason = str(parsed.get("reason", ""))[:200]
            return score, reason
        except (ValueError, json.JSONDecodeError):
            pass

    num_match = re.search(r"\b(10|[1-9])\b", raw_text)
    score = int(num_match.group(1)) if num_match else 5
    return score, raw_text[:200]


async def main_async(args: argparse.Namespace) -> None:
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    raw_path = results_dir / "quantization_raw.json"
    csv_path = results_dir / "quantization_eval.csv"

    state: dict[str, Any] = {}
    if args.resume and raw_path.exists():
        state = json.loads(raw_path.read_text(encoding="utf-8"))
    records: dict[str, dict[str, Any]] = state.get("records", {})

    models = [Q4_MODEL, Q8_MODEL]

    async with httpx.AsyncClient(base_url=args.api_url, timeout=args.timeout_s) as client:
        # Pass 1: Generate responses for each quantization one model at a time.
        for model in models:
            pending = [p for p in EVAL_PROMPTS if f"{model}::{p.prompt_id}" not in records]
            if not pending:
                print(f"[quant_eval] Generations already complete for {model}", flush=True)
                continue

            await unload_all_other_models(args.ollama_url, keep_model=model)
            print(f"[quant_eval] Warming up {model} ...", flush=True)
            await stream_generate(client, model, "Say OK.", max_tokens=8, timeout_s=args.timeout_s)

            for p in pending:
                key = f"{model}::{p.prompt_id}"
                gen = await stream_generate(client, model, p.prompt, max_tokens=args.max_tokens, timeout_s=args.timeout_s)
                matched = deterministic_match(p, gen["response"])
                records[key] = {
                    "model": model,
                    "prompt_id": p.prompt_id,
                    "category": p.category,
                    "reference_answer": p.reference_answer,
                    "response": gen["response"],
                    "ttft_s": gen["ttft_s"],
                    "total_s": gen["total_s"],
                    "completion_tokens": gen["completion_tokens"],
                    "tok_per_s": gen["tok_per_s"],
                    "exact_keyword_match": int(matched),
                    "judge_score": None,
                    "judge_reason": None,
                    "judge_model": args.judge_model,
                }
                raw_path.write_text(json.dumps({"records": records}, indent=2), encoding="utf-8")
                print(
                    f"[quant_eval] {model} {p.prompt_id}: match={matched} "
                    f"ttft={gen['ttft_s']}s tps={gen['tok_per_s']} tok/s",
                    flush=True,
                )

            if model != args.judge_model:
                await unload_model(args.ollama_url, model)

        # Pass 2: Local LLM-as-judge scoring (uses q4_K_M by default for tractable CPU runtime; override with --judge-model).
        prompt_by_id = {p.prompt_id: p for p in EVAL_PROMPTS}
        unjudged = [k for k, v in records.items() if v.get("judge_score") is None]
        if unjudged:
            await unload_all_other_models(args.ollama_url, keep_model=args.judge_model)
            print(f"[quant_eval] Judging {len(unjudged)} responses with {args.judge_model} ...", flush=True)
            for key in unjudged:
                rec = records[key]
                p = prompt_by_id[rec["prompt_id"]]
                score, reason = await judge_answer(client, args.judge_model, p, rec["response"], args.timeout_s)
                rec["judge_score"] = score
                rec["judge_reason"] = reason
                raw_path.write_text(json.dumps({"records": records}, indent=2), encoding="utf-8")
                print(f"[quant_eval] JUDGE {key}: {score}/10 ({reason})", flush=True)

        await unload_model(args.ollama_url, args.judge_model)

    # Write flat CSV sorted by (prompt_id, model).
    cols = [
        "prompt_id",
        "category",
        "model",
        "ttft_s",
        "total_s",
        "completion_tokens",
        "tok_per_s",
        "exact_keyword_match",
        "judge_score",
        "judge_model",
    ]
    sorted_recs = sorted(records.values(), key=lambda r: (r["prompt_id"], r["model"]))
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for r in sorted_recs:
            writer.writerow({c: r.get(c, "") for c in cols})

    print(f"[quant_eval] Saved {len(sorted_recs)} rows to {csv_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Q4_K_M vs Q8_0 speed and quality on 10 prompts.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--judge-model", default=Q4_MODEL, help="Local judge model (default: qwen2.5:7b-instruct-q4_K_M)")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
