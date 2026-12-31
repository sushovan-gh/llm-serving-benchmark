# LLM Serving Benchmark

[![CI](https://github.com/sushovan-gh/llm-serving-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/sushovan-gh/llm-serving-benchmark/actions/workflows/ci.yml)

![LLM serving benchmark on CPU: error and timeout rates across 1 to 50 concurrent users for three models. Qwen Q4 failed 92% of requests at 50 users. On ten prompts, Qwen Q8 decoded at 1.62 tokens per second versus 0.98 for Q4 on CPU.](docs/assets/hero.png)

> Part of my [AI engineering portfolio](https://github.com/sushovan-gh).

A local, open-source LLM serving stack and load-testing harness built to benchmark how an Ollama-backed inference service behaves under concurrency, how quantization trades speed for quality, and how serving throughput maps to dollar cost per 1M tokens.

## Architecture

```mermaid
flowchart LR
    Client["Asyncio Load Tester<br/>(1 / 5 / 10 / 25 / 50 users)<br/>& Quantization Eval"] -->|POST /v1/chat/completions<br/>SSE stream=true| API["FastAPI OpenAI Wrapper<br/>/v1/chat/completions<br/>/v1/models · /health"]
    API -->|POST /api/chat<br/>NDJSON stream| Ollama["Ollama Runtime<br/>OLLAMA_NUM_PARALLEL=1"]
    Ollama --> M1["qwen2.5:7b-instruct-q4_K_M"]
    Ollama --> M2["qwen2.5:7b-instruct-q8_0"]
    Ollama --> M3["llama3.1:8b-instruct-q4_K_M"]
    Client --> CSV["results/load_test.csv<br/>results/quantization_eval.csv<br/>results/raw/*.json"]
    CSV --> Plots["plot_results.py &<br/>scripts/make_tables.py"]
```

### Key Components
- **OpenAI-compatible FastAPI wrapper (`src/llm_serving_benchmark/`)**: Implements `POST /v1/chat/completions` (both non-streaming and Server-Sent Events streaming with `stream_options.include_usage`), `GET /v1/models`, and `GET /health`. Translates Ollama's NDJSON stream into OpenAI SSE chunks and maps `done_reason` cleanly to `stop` / `length`.
- **Asyncio concurrency load tester (`load_test.py`)**: Fires 1, 5, 10, 25, and 50 simultaneous streaming users with identical deterministic settings, measuring TTFT p50/p95, end-to-end latency, per-user decode speed, aggregate throughput, error/timeout rate, and simulated cost per 1M tokens. Evicts prior models via `/api/ps` polling before warming up the next model.
- **Quantization evaluator (`quantization_eval.py`)**: Evaluates `qwen2.5:7b-instruct-q4_K_M` vs `qwen2.5:7b-instruct-q8_0` on 10 deterministic prompts across factual, reasoning, and strict formatting categories using both exact keyword/format checks and a local LLM judge (1–10).
- **Reproducible reporting (`plot_results.py`, `scripts/make_tables.py`)**: Generates all PNG charts and Markdown tables directly from `results/*.csv`.

---

## Hardware & Experimental Setup (CPU-Only)

> **Important:** All benchmark numbers below were measured **on CPU only** (no GPU). They reflect real measurements on this host and are **not** GPU numbers.

- **Host:** 8-core Intel Xeon CPU (1 thread/core), 15 GB RAM, 0 B swap, no GPU.
- **Ollama config:** `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`.
- **Load-test parameters (identical across all 3 models):** `max_tokens=32`, `timeout_s=120.0`, `temperature=0.0`, `seed=42`, streaming enabled, 8-token warmup before each model sweep.
- **Shared-host note:** All benchmark sweeps were serialized with `flock` so no two LLM benchmarks overlapped (`qwen2.5:7b-instruct-q4_K_M` ran Dec 26, 2026, 3:52–4:01 PM PST). An unrelated background process on the host used approximately 1 CPU core during the runs.
- **Cost simulation formula:** Assumes a cloud RTX 4090 rate of `$0.74/hr`:
  ```text
  cost_per_1m_tokens = (0.74 / 3600) * (1,000,000 / total_throughput_tok_per_s)
  ```
  Because `total_throughput_tok_per_s` here is **CPU-measured** (~1.0–1.7 tok/s), the dollar figures below demonstrate the cost-modeling method and are far higher than what a real RTX 4090 would produce.

---

## Concurrency Load-Test Results

All tables below are generated directly from `results/load_test.csv` via `python scripts/make_tables.py`.

#### Qwen2.5 7B Instruct (Q4_K_M) (`qwen2.5:7b-instruct-q4_K_M`)

| Concurrency | Completed / Total | TTFT p50 (s) | TTFT p95 (s) | User tok/s (mean) | Total Throughput (tok/s) | Error / Timeout (%) | Cost / 1M Tokens (@ $0.74/hr) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 / 1 | 1.31 | 1.31 | 1.280 | 1.216 | 0.0% | $169.07 |
| 5 | 4 / 5 | 39.47 | 72.82 | 1.418 | 1.052 | 20.0% | $195.37 |
| 10 | 5 / 10 | 44.92 | 84.63 | 1.470 | 1.319 | 50.0% | $155.78 |
| 25 | 4 / 25 | 37.86 | 67.86 | 1.420 | 1.055 | 84.0% | $194.76 |
| 50 | 4 / 50 | 41.92 | 79.00 | 1.246 | 1.050 | 92.0% | $195.84 |

#### Qwen2.5 7B Instruct (Q8_0) (`qwen2.5:7b-instruct-q8_0`)

| Concurrency | Completed / Total | TTFT p50 (s) | TTFT p95 (s) | User tok/s (mean) | Total Throughput (tok/s) | Error / Timeout (%) | Cost / 1M Tokens (@ $0.74/hr) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 / 1 | 1.34 | 1.34 | 1.840 | 1.708 | 0.0% | $120.34 |
| 5 | 5 / 5 | 35.97 | 72.70 | 1.822 | 1.690 | 0.0% | $121.61 |
| 10 | 6 / 10 | 44.40 | 87.71 | 1.901 | 1.598 | 40.0% | $128.60 |
| 25 | 6 / 25 | 45.94 | 88.75 | 1.784 | 1.592 | 76.0% | $129.10 |
| 50 | 6 / 50 | 47.74 | 90.04 | 1.774 | 1.587 | 88.0% | $129.51 |

#### Llama 3.1 8B Instruct (Q4_K_M) (`llama3.1:8b-instruct-q4_K_M`)

| Concurrency | Completed / Total | TTFT p50 (s) | TTFT p95 (s) | User tok/s (mean) | Total Throughput (tok/s) | Error / Timeout (%) | Cost / 1M Tokens (@ $0.74/hr) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 / 1 | 2.88 | 2.88 | 1.136 | 1.031 | 0.0% | $199.42 |
| 5 | 4 / 5 | 36.96 | 69.29 | 1.304 | 1.059 | 20.0% | $194.16 |
| 10 | 4 / 10 | 41.41 | 74.05 | 1.372 | 1.066 | 60.0% | $192.90 |
| 25 | 2 / 25 | 14.97 | 27.68 | 1.069 | 0.364 | 92.0% | $565.09 |
| 50 | 4 / 50 | 51.81 | 84.39 | 1.276 | 1.063 | 92.0% | $193.41 |

### Charts

![TTFT vs Concurrent Users](results/ttft_vs_concurrency.png)

![Throughput and Error Rate vs Concurrent Users](results/throughput_vs_concurrency.png)

### Anomaly Investigation: `llama3.1:8b-instruct-q4_K_M` at `c=25`

At `c=25`, Llama 3.1 shows an abrupt dip in throughput (`0.364 tok/s`), an elongated wall time (`175.94 s` vs ~`120.1–120.9 s` at `c=5/10/50`), and an apparently *lower* TTFT p95 (`27.68 s`) than its neighbors (`74.05 s` at `c=10`, `84.39 s` at `c=50`). Inspecting `results/raw/llama3.1_8b-instruct-q4_K_M_c25.json` explains all three numbers:

1. **Only 2 of 25 requests completed** (`user_id=14` finished at `28.02 s` with TTFT `0.85 s`; `user_id=16` finished at `62.45 s` with TTFT `29.09 s`), producing 64 total completion tokens.
2. **A mid-run stall froze the 3rd request and the entire queue:** `user_id=17` received its first token at `63.15 s` and then stalled until `175.94 s` (`timeout: Request exceeded total timeout of 120.0s`). The remaining 22 queued requests all timed out with 0 tokens at `174.81–174.82 s` (`httpx.ReadTimeout`).
3. **Why TTFT p95 looks artificially low:** TTFT percentiles are computed only over completed requests. With just 2 completions (`0.85 s` and `29.09 s`), p95 is `27.68 s`—a survivor-bias artifact rather than faster serving.
4. **Root cause:** On a 15 GB zero-swap host under a 25-connection burst, Ollama's runner stalled (most likely due to memory pressure / runner reload or eviction) after request #2. At `c=50`, the model recovered cleanly and returned to `1.063 tok/s` across 4 completions in `120.44 s`.

---

## Cost Simulation: Idle (1 User) vs Saturated (50 Users)

Using `$0.74/hr` (cloud RTX 4090 reference price) applied to the CPU-measured throughput:

| Model | Idle (c=1) Throughput (tok/s) | Idle Cost / 1M Tokens | Saturated (c=50) Throughput (tok/s) | Saturated Cost / 1M Tokens | Delta (c=50 vs c=1) |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 7B Instruct (Q4_K_M) | 1.216 | $169.07 | 1.050 | $195.84 | +15.8% |
| Qwen2.5 7B Instruct (Q8_0) | 1.708 | $120.34 | 1.587 | $129.51 | +7.6% |
| Llama 3.1 8B Instruct (Q4_K_M) | 1.031 | $199.42 | 1.063 | $193.41 | -3.0% |

**Why saturation did *not* reduce cost here:** On a GPU with continuous batching, moving from 1 user to 50 users multiplies aggregate throughput by 10x–30x, slashing cost per 1M tokens proportionally. On CPU with `OLLAMA_NUM_PARALLEL=1`, the single-slot decode loop is already 100% saturated at `c=1`. Sending 50 users adds queueing and timeout churn without increasing completed tokens/sec, so cost per 1M tokens stays flat (or worsens slightly by +7.6% to +15.8% on Qwen as timed-out in-flight tokens are discarded from completed throughput).

---

## Quantization Trade-off: Q4_K_M vs Q8_0 (10 Prompts)

Evaluated on 10 deterministic prompts (`max_tokens=96`, `temperature=0.0`, `seed=42`) spanning factual recall, quantitative reasoning, and strict output formatting (JSON, CSV, Python). Responses were scored by exact keyword/format checks and a local LLM judge (`qwen2.5:7b-instruct-q4_K_M`, 1–10).

### Quantization Trade-off Summary (10 Prompts)

| Model | Mean Decode (tok/s) | Median Decode (tok/s) | Mean TTFT (s) | Median TTFT (s) | Keyword / Format Match | Local Judge Mean (1-10) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 7B Instruct (Q4_K_M) | 0.984 | 1.153 | 3.42 | 2.26 | 8/10 (80%) | 8.30 / 10 |
| Qwen2.5 7B Instruct (Q8_0) | 1.616 | 1.669 | 2.17 | 2.07 | 8/10 (80%) | 8.90 / 10 |

### Per-Prompt Quantization Breakdown

| Prompt ID | Category | Q4 tok/s | Q8 tok/s | Q4 Match | Q8 Match | Q4 Judge | Q8 Judge |
|---|---|---:|---:|:---:|:---:|---:|---:|
| `q01_factual_http` | factual | 1.410 | 2.591 | Pass | Pass | 10/10 | 10/10 |
| `q02_factual_kvcache` | factual | 1.245 | 1.682 | Pass | Pass | 10/10 | 9/10 |
| `q03_factual_tcp` | factual | 1.211 | 0.499 | Pass | Pass | 8/10 | 8/10 |
| `q04_reasoning_batch` | reasoning | 0.533 | 1.894 | Fail | Fail | 2/10 | 7/10 |
| `q05_reasoning_cost` | reasoning | 0.512 | 0.640 | Pass | Pass | 5/10 | 7/10 |
| `q06_reasoning_vram` | reasoning | 1.094 | 1.472 | Fail | Fail | 8/10 | 8/10 |
| `q07_reasoning_logic` | reasoning | 1.293 | 1.725 | Pass | Pass | 10/10 | 10/10 |
| `q08_format_json` | format | 0.196 | 2.447 | Pass | Pass | 10/10 | 10/10 |
| `q09_format_csv` | format | 1.070 | 1.657 | Pass | Pass | 10/10 | 10/10 |
| `q10_format_code` | format | 1.278 | 1.554 | Pass | Pass | 10/10 | 10/10 |

![Quantization Trade-off](results/quantization_tradeoff.png)

### Key Quantization Findings
- **Surprising CPU speed inversion:** On this Xeon CPU, `Q8_0` was **faster** than `Q4_K_M` in both the concurrency sweep (`1.587–1.708` vs `1.050–1.319 tok/s`) and the 10-prompt eval (`1.616` vs `0.984 tok/s` mean; `1.669` vs `1.153 tok/s` median). On CPU, `Q8_0` uses simpler 8-bit integer dot-product kernels with lower bit-unpacking overhead than `Q4_K_M`'s mixed-scale super-blocks; in addition, `Q4_K_M` hit three slow outliers (`q04`, `q05`, `q08` at `0.196–0.533 tok/s`) versus two for `Q8_0` (`q03`, `q05`). On a memory-bandwidth-bound GPU, `Q4_K_M` typically wins on decode speed because it moves ~half the weight bytes per token.
- **Quality gap was small and concentrated in reasoning:** Both models scored `8/10` on exact keyword/format checks and `10/10` on all three formatting prompts (`q08–q10`). `Q8_0` led on the local judge (`8.90` vs `8.30/10`), driven by `q04_reasoning_batch` (`7/10` vs `2/10`) and `q05_reasoning_cost` (`7/10` vs `5/10`), where verbose step-by-step derivations hit the `96`-token cap before printing the final numeric answer. Note that the judge itself was `qwen2.5:7b-instruct-q4_K_M`, so scores are directional rather than ground-truth human ratings.
- **Memory footprint is the real cost of Q8_0:** `Q8_0` requires ~8.1 GB RAM vs ~4.7 GB for `Q4_K_M`. On a 15 GB zero-swap machine, loading `Q8_0` before `Q4_K_M` finished unloading caused Ollama to return HTTP 500—fixed in `load_test.py` by polling `/api/ps` until eviction completes.

---

## Honest Analysis & Engineering Trade-offs

1. **What saturates first:** CPU decode compute saturates at `c=1` (~1.0–1.7 tok/s total). With `OLLAMA_NUM_PARALLEL=1`, requests execute strictly FIFO. Because each 32-token completion takes ~19–31 s, only 4–6 requests can finish within the 120 s timeout window regardless of how many users connect—which is why error rates jump monotonically to 88–92% at `c=50`.
2. **Why throughput stays flat:** Without parallel batching, adding concurrent users never increases matrix-multiplication arithmetic intensity; it only lengthens the waiting queue (driving TTFT p95 from `1.3–2.9 s` at `c=1` to `79–90 s` at `c=50`).
3. **What changes on a real GPU (e.g., RTX 4090):** Single-user decode on a 4090 is memory-bandwidth bound (~1,008 GB/s), not compute bound. Enabling `OLLAMA_NUM_PARALLEL > 1` or moving to a continuous-batching engine (vLLM / TGI) lets the GPU read model weights once per decode step and serve many users in parallel—scaling aggregate throughput from ~50–100 tok/s at `c=1` to several hundred tok/s at high concurrency, and dropping cost per 1M tokens from hundreds of dollars (CPU) to cents.
4. **Cross-checking raw Ollama decode speed:** To verify wrapper overhead on your own machine, compare `load_test.py` against a direct Ollama call:
   ```bash
   curl -s http://127.0.0.1:11434/api/generate \
     -d '{"model":"qwen2.5:7b-instruct-q4_K_M","prompt":"Explain what a load balancer does in one short sentence.","stream":false,"options":{"num_predict":32,"temperature":0.0,"seed":42}}' \
     | python3 -c "import json,sys; d=json.load(sys.stdin); print(f'decode={d[\"eval_count\"]/(d[\"eval_duration\"]/1e9):.3f} tok/s')"
   ```

---

## How to Run Everything Locally

### Option A: Docker Compose
```bash
docker compose up --build -d

# Pull the three benchmark models into the Ollama container
docker exec llm-serving-ollama ollama pull qwen2.5:7b-instruct-q4_K_M
docker exec llm-serving-ollama ollama pull qwen2.5:7b-instruct-q8_0
docker exec llm-serving-ollama ollama pull llama3.1:8b-instruct-q4_K_M
```

### Option B: Local Python 3.13 + Ollama
```bash
# 1. Pull models in local Ollama
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull qwen2.5:7b-instruct-q8_0
ollama pull llama3.1:8b-instruct-q4_K_M

# 2. Create venv and install dependencies
uv venv --python 3.13
uv pip install -r requirements.txt

# 3. Start the FastAPI OpenAI-compatible wrapper
PYTHONPATH=src .venv/bin/uvicorn llm_serving_benchmark.api:app --host 127.0.0.1 --port 8000
```

### Quick Smoke Test
```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5:7b-instruct-q4_K_M",
    "messages": [{"role": "user", "content": "Say hello in 5 words."}],
    "max_tokens": 32,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

### Reproducing Benchmarks, Charts, Tables, and Tests
```bash
# Run concurrency load test (supports --resume)
PYTHONPATH=src .venv/bin/python load_test.py --concurrencies 1 5 10 25 50 --max-tokens 32 --timeout-s 120 --resume

# Run 10-prompt quantization trade-off evaluation
PYTHONPATH=src .venv/bin/python quantization_eval.py --max-tokens 96 --timeout-s 300 --resume

# Regenerate PNG charts and Markdown tables from results/*.csv
PYTHONPATH=src .venv/bin/python plot_results.py
PYTHONPATH=src .venv/bin/python scripts/make_tables.py

# Run unit tests
.venv/bin/pytest -v
```

---

## Project Structure

```text
.
├── Dockerfile
├── LICENSE
├── README.md
├── docker-compose.yml
├── load_test.py                 # Asyncio concurrency load tester (1/5/10/25/50 users)
├── plot_results.py              # Generates PNG charts from results/*.csv
├── pyproject.toml
├── quantization_eval.py         # 10-prompt Q4_K_M vs Q8_0 speed & quality benchmark
├── requirements.txt
├── results/
│   ├── load_test.csv
│   ├── quantization_eval.csv
│   ├── quantization_raw.json
│   ├── quantization_tradeoff.png
│   ├── raw/                     # Per-model, per-concurrency raw JSON traces
│   ├── throughput_vs_concurrency.png
│   └── ttft_vs_concurrency.png
├── scripts/
│   └── make_tables.py           # Reproducible Markdown table generator from CSVs
├── src/llm_serving_benchmark/
│   ├── api.py                   # FastAPI OpenAI-compatible endpoints
│   ├── config.py                # Environment-driven Settings
│   ├── cost.py                  # Cost per 1M tokens calculator
│   ├── ollama_client.py         # Async Ollama HTTP client
│   ├── schemas.py               # Pydantic OpenAI request/response models
│   └── streaming.py             # Ollama NDJSON -> OpenAI SSE translator
└── tests/
    ├── test_api.py
    ├── test_schemas.py
    └── test_streaming.py
```

## License

MIT License — see [LICENSE](LICENSE).
