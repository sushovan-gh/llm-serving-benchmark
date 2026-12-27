"""Asyncio streaming load tester for the OpenAI-compatible FastAPI serving wrapper.

Fires 1, 5, 10, 25, and 50 concurrent users sending an identical prompt through
POST /v1/chat/completions with stream=True, measuring:
  - TTFT p50 / p95 (seconds from request dispatch to first non-empty content delta)
  - Per-user decode tokens/sec (completion_tokens / (total_time - ttft))
  - Aggregate throughput (sum of completion_tokens / wall-clock sweep duration)
  - Error / timeout rate (%)
  - Reference RTX 4090 ($0.74/hr) simulated cost per 1M tokens at measured throughput

Results are persisted incrementally after each (model, concurrency) point so
long CPU runs can safely stop and resume with --resume.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from llm_serving_benchmark.cost import RTX_4090_HOURLY_USD, cost_per_1m_tokens_usd

DEFAULT_MODELS = [
    "qwen2.5:7b-instruct-q4_K_M",
    "qwen2.5:7b-instruct-q8_0",
    "llama3.1:8b-instruct-q4_K_M",
]
DEFAULT_CONCURRENCIES = [1, 5, 10, 25, 50]
DEFAULT_PROMPT = (
    "In one concise sentence, explain why KV-cache memory grows with context length "
    "during transformer inference."
)

CSV_COLUMNS = [
    "model",
    "concurrency",
    "max_tokens",
    "timeout_s",
    "ollama_num_parallel",
    "completed_requests",
    "error_requests",
    "timeout_requests",
    "error_rate_pct",
    "ttft_p50_s",
    "ttft_p95_s",
    "e2e_p50_s",
    "e2e_p95_s",
    "user_tok_per_s_mean",
    "user_tok_per_s_p50",
    "total_completion_tokens",
    "wall_time_s",
    "total_throughput_tok_per_s",
    "cost_per_1m_tokens_usd_at_4090_rate",
    "warmup_s",
    "timestamp_utc",
]


@dataclass
class RequestResult:
    """Per-user streaming outcome recorded in raw JSON for full auditability."""

    user_id: int
    ok: bool
    timed_out: bool
    status_code: int | None
    error: str | None
    ttft_s: float | None
    total_s: float
    completion_tokens: int
    prompt_tokens: int
    user_tok_per_s: float | None
    finish_reason: str | None


def slugify_model(model: str) -> str:
    """Convert an Ollama tag into a filesystem-safe filename prefix."""
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model)


def detect_ollama_num_parallel() -> str:
    """Read OLLAMA_NUM_PARALLEL from env or running ollama serve /proc environ."""
    if os.getenv("OLLAMA_NUM_PARALLEL"):
        return os.environ["OLLAMA_NUM_PARALLEL"]
    proc_root = Path("/proc")
    if proc_root.exists():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                cmdline = (entry / "cmdline").read_text(errors="ignore")
                if "ollama" in cmdline and "serve" in cmdline:
                    env_raw = (entry / "environ").read_bytes().decode("utf-8", errors="ignore")
                    for kv in env_raw.split("\0"):
                        if kv.startswith("OLLAMA_NUM_PARALLEL="):
                            return kv.split("=", 1)[1]
            except OSError:
                continue
    return "unknown"


async def unload_model(ollama_url: str, model: str) -> None:
    """Evict model from Ollama RAM so only one 7B/8B model occupies the 15 GB host."""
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


async def warmup_model(api_url: str, model: str, timeout_s: float) -> float:
    """Run a tiny 8-token warmup request so cold disk-to-RAM load time is separated from TTFT."""
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": False,
    }
    async with httpx.AsyncClient(base_url=api_url, timeout=timeout_s) as client:
        resp = await client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
    return time.perf_counter() - t0


async def send_one_streaming_request(
    client: httpx.AsyncClient,
    user_id: int,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float,
) -> RequestResult:
    """Send one streaming OpenAI chat completion request and record TTFT and token rate."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t_start = time.perf_counter()
    ttft_s: float | None = None
    completion_tokens = 0
    prompt_tokens = 0
    chunk_token_fallback = 0
    finish_reason: str | None = None
    status_code: int | None = None

    try:
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json=payload,
            timeout=httpx.Timeout(connect=10.0, read=timeout_s, write=30.0, pool=timeout_s),
        ) as resp:
            status_code = resp.status_code
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace").strip()
                return RequestResult(
                    user_id=user_id,
                    ok=False,
                    timed_out=resp.status_code == 504,
                    status_code=status_code,
                    error=body[:300] or f"HTTP {resp.status_code}",
                    ttft_s=None,
                    total_s=time.perf_counter() - t_start,
                    completion_tokens=0,
                    prompt_tokens=0,
                    user_tok_per_s=None,
                    finish_reason=None,
                )

            sse_error: str | None = None
            async for line in resp.aiter_lines():
                # Enforce total wall-clock timeout per request even if tokens trickle slowly.
                if (time.perf_counter() - t_start) > timeout_s:
                    raise asyncio.TimeoutError(f"Request exceeded total timeout of {timeout_s}s")

                if not line:
                    continue
                if line.startswith("event: error"):
                    sse_error = "upstream SSE error"
                    continue
                if sse_error is not None and line.startswith("data: "):
                    err_msg = line.removeprefix("data: ").strip()
                    return RequestResult(
                        user_id=user_id,
                        ok=False,
                        timed_out="timed out" in err_msg.lower(),
                        status_code=status_code,
                        error=err_msg[:300],
                        ttft_s=ttft_s,
                        total_s=time.perf_counter() - t_start,
                        completion_tokens=completion_tokens or chunk_token_fallback,
                        prompt_tokens=prompt_tokens,
                        user_tok_per_s=None,
                        finish_reason=None,
                    )
                if not line.startswith("data: "):
                    continue

                data_str = line.removeprefix("data: ").strip()
                if data_str == "[DONE]":
                    break

                chunk = json.loads(data_str)
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t_start
                        chunk_token_fallback += 1
                    if choices[0].get("finish_reason"):
                        finish_reason = str(choices[0]["finish_reason"])
                usage = chunk.get("usage")
                if usage:
                    prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    completion_tokens = int(usage.get("completion_tokens") or 0)

        total_s = time.perf_counter() - t_start
        tokens = completion_tokens if completion_tokens > 0 else chunk_token_fallback
        decode_s = max(total_s - (ttft_s or 0.0), 1e-6)
        user_tps = (tokens / decode_s) if tokens > 0 else None
        return RequestResult(
            user_id=user_id,
            ok=tokens > 0,
            timed_out=False,
            status_code=status_code,
            error=None if tokens > 0 else "empty completion",
            ttft_s=ttft_s,
            total_s=total_s,
            completion_tokens=tokens,
            prompt_tokens=prompt_tokens,
            user_tok_per_s=user_tps,
            finish_reason=finish_reason,
        )
    except (httpx.TimeoutException, asyncio.TimeoutError) as exc:
        return RequestResult(
            user_id=user_id,
            ok=False,
            timed_out=True,
            status_code=status_code,
            error=f"timeout: {exc}",
            ttft_s=ttft_s,
            total_s=time.perf_counter() - t_start,
            completion_tokens=completion_tokens or chunk_token_fallback,
            prompt_tokens=prompt_tokens,
            user_tok_per_s=None,
            finish_reason=None,
        )
    except Exception as exc:  # noqa: BLE001
        return RequestResult(
            user_id=user_id,
            ok=False,
            timed_out=False,
            status_code=status_code,
            error=f"{type(exc).__name__}: {exc}"[:300],
            ttft_s=ttft_s,
            total_s=time.perf_counter() - t_start,
            completion_tokens=completion_tokens or chunk_token_fallback,
            prompt_tokens=prompt_tokens,
            user_tok_per_s=None,
            finish_reason=None,
        )


async def run_concurrency_level(
    api_url: str,
    model: str,
    concurrency: int,
    prompt: str,
    max_tokens: int,
    timeout_s: float,
    ollama_num_parallel: str,
    warmup_s: float,
) -> tuple[dict[str, Any], list[RequestResult]]:
    """Launch concurrency simultaneous streaming users and aggregate latency/throughput metrics."""
    limits = httpx.Limits(
        max_connections=max(concurrency * 2, 64),
        max_keepalive_connections=max(concurrency, 32),
    )
    async with httpx.AsyncClient(base_url=api_url, limits=limits) as client:
        t_wall_start = time.perf_counter()
        tasks = [
            asyncio.create_task(
                send_one_streaming_request(
                    client=client,
                    user_id=i,
                    model=model,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                )
            )
            for i in range(concurrency)
        ]
        results = await asyncio.gather(*tasks)
        wall_time_s = time.perf_counter() - t_wall_start

    ok_results = [r for r in results if r.ok]
    err_results = [r for r in results if not r.ok]
    timeout_results = [r for r in results if r.timed_out]

    ttfts = [r.ttft_s for r in ok_results if r.ttft_s is not None]
    e2es = [r.total_s for r in ok_results]
    user_tps_list = [r.user_tok_per_s for r in ok_results if r.user_tok_per_s is not None]
    total_tokens = sum(r.completion_tokens for r in ok_results)
    throughput = total_tokens / wall_time_s if wall_time_s > 0 else 0.0
    cost_1m = cost_per_1m_tokens_usd(throughput, hourly_rate_usd=RTX_4090_HOURLY_USD)

    summary: dict[str, Any] = {
        "model": model,
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "timeout_s": timeout_s,
        "ollama_num_parallel": ollama_num_parallel,
        "completed_requests": len(ok_results),
        "error_requests": len(err_results),
        "timeout_requests": len(timeout_results),
        "error_rate_pct": round(100.0 * len(err_results) / concurrency, 2),
        "ttft_p50_s": round(float(np.percentile(ttfts, 50)), 4) if ttfts else "",
        "ttft_p95_s": round(float(np.percentile(ttfts, 95)), 4) if ttfts else "",
        "e2e_p50_s": round(float(np.percentile(e2es, 50)), 4) if e2es else "",
        "e2e_p95_s": round(float(np.percentile(e2es, 95)), 4) if e2es else "",
        "user_tok_per_s_mean": round(float(np.mean(user_tps_list)), 3) if user_tps_list else "",
        "user_tok_per_s_p50": round(float(np.percentile(user_tps_list, 50)), 3) if user_tps_list else "",
        "total_completion_tokens": total_tokens,
        "wall_time_s": round(wall_time_s, 3),
        "total_throughput_tok_per_s": round(throughput, 3),
        "cost_per_1m_tokens_usd_at_4090_rate": round(cost_1m, 2) if cost_1m is not None else "",
        "warmup_s": round(warmup_s, 3),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    return summary, results


def load_existing_csv(csv_path: Path) -> list[dict[str, str]]:
    """Read existing summary rows when running with --resume."""
    if not csv_path.exists():
        return []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_summary_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    """Persist summary rows deterministically sorted by (model, concurrency)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(rows, key=lambda r: (str(r["model"]), int(r["concurrency"])))
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in sorted_rows:
            writer.writerow({k: row.get(k, "") for k in CSV_COLUMNS})


async def main_async(args: argparse.Namespace) -> None:
    results_dir = Path(args.results_dir)
    raw_dir = results_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "load_test.csv"

    rows: list[dict[str, Any]] = load_existing_csv(csv_path) if args.resume else []
    done_keys = {(str(r["model"]), int(r["concurrency"])) for r in rows}
    ollama_num_parallel = detect_ollama_num_parallel()

    print(
        f"[load_test] api={args.api_url} ollama={args.ollama_url} "
        f"OLLAMA_NUM_PARALLEL={ollama_num_parallel} max_tokens={args.max_tokens} timeout_s={args.timeout_s}",
        flush=True,
    )

    for model in args.models:
        pending_levels = [c for c in args.concurrencies if (model, c) not in done_keys]
        if not pending_levels:
            print(f"[load_test] Skipping {model} (all concurrency levels already completed)", flush=True)
            continue

        await unload_all_other_models(args.ollama_url, keep_model=model)
        print(f"[load_test] Warming up {model} ...", flush=True)
        warmup_s = await warmup_model(args.api_url, model, timeout_s=args.timeout_s)
        print(f"[load_test] Warmup {model} finished in {warmup_s:.2f}s", flush=True)

        for concurrency in pending_levels:
            print(f"[load_test] Running model={model} concurrency={concurrency} ...", flush=True)
            summary, req_results = await run_concurrency_level(
                api_url=args.api_url,
                model=model,
                concurrency=concurrency,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout_s,
                ollama_num_parallel=ollama_num_parallel,
                warmup_s=warmup_s,
            )

            raw_path = raw_dir / f"{slugify_model(model)}_c{concurrency}.json"
            raw_payload = {
                "summary": summary,
                "prompt": args.prompt,
                "requests": [asdict(r) for r in req_results],
            }
            raw_path.write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")

            # Replace any prior row for the same (model, concurrency) and flush immediately.
            rows = [r for r in rows if not (str(r["model"]) == model and int(r["concurrency"]) == concurrency)]
            rows.append(summary)
            write_summary_csv(csv_path, rows)
            done_keys.add((model, concurrency))
            # Give Ollama a brief window to cancel disconnected queued requests before the next level.
            await asyncio.sleep(2.0)

            print(
                f"[load_test] DONE model={model} c={concurrency} "
                f"ok={summary['completed_requests']}/{concurrency} err={summary['error_rate_pct']}% "
                f"ttft_p50={summary['ttft_p50_s']}s ttft_p95={summary['ttft_p95_s']}s "
                f"throughput={summary['total_throughput_tok_per_s']} tok/s "
                f"cost_1m=${summary['cost_per_1m_tokens_usd_at_4090_rate']} wall={summary['wall_time_s']}s",
                flush=True,
            )

        if not args.keep_loaded:
            print(f"[load_test] Unloading {model} from RAM ...", flush=True)
            await unload_model(args.ollama_url, model)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Asyncio streaming load test for local LLM serving wrapper.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="FastAPI wrapper base URL")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama URL for model unload")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Ollama model tags to benchmark")
    parser.add_argument(
        "--concurrencies",
        nargs="+",
        type=int,
        default=DEFAULT_CONCURRENCIES,
        help="Concurrent user levels to test",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Fixed prompt sent by every user")
    parser.add_argument("--max-tokens", type=int, default=32, help="Fixed max_tokens per completion")
    parser.add_argument("--timeout-s", type=float, default=120.0, help="Per-request timeout in seconds")
    parser.add_argument("--results-dir", default="results", help="Directory for CSV and raw JSON outputs")
    parser.add_argument("--resume", action="store_true", help="Skip (model, concurrency) pairs already in CSV")
    parser.add_argument("--keep-loaded", action="store_true", help="Do not unload model after its sweep")
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
