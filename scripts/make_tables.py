"""Generate reproducible Markdown tables from benchmark CSV outputs.

Keeping table generation in a small script ensures every number in README.md is
derived mechanically from results/load_test.csv and results/quantization_eval.csv
with zero hand-transcription drift.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

MODEL_ORDER: tuple[str, ...] = (
    "qwen2.5:7b-instruct-q4_K_M",
    "qwen2.5:7b-instruct-q8_0",
    "llama3.1:8b-instruct-q4_K_M",
)

MODEL_DISPLAY: dict[str, str] = {
    "qwen2.5:7b-instruct-q4_K_M": "Qwen2.5 7B Instruct (Q4_K_M)",
    "qwen2.5:7b-instruct-q8_0": "Qwen2.5 7B Instruct (Q8_0)",
    "llama3.1:8b-instruct-q4_K_M": "Llama 3.1 8B Instruct (Q4_K_M)",
}


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of string dictionaries."""
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def format_load_test_tables(rows: list[dict[str, str]]) -> str:
    """Build per-model concurrency tables and an idle-vs-saturated cost table."""
    by_model: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)

    sections: list[str] = []
    for model in MODEL_ORDER:
        m_rows = sorted(by_model.get(model, []), key=lambda r: int(r["concurrency"]))
        if not m_rows:
            continue
        sections.append(f"#### {MODEL_DISPLAY.get(model, model)} (`{model}`)\n")
        sections.append(
            "| Concurrency | Completed / Total | TTFT p50 (s) | TTFT p95 (s) | "
            "User tok/s (mean) | Total Throughput (tok/s) | Error / Timeout (%) | "
            "Cost / 1M Tokens (@ $0.74/hr) |"
        )
        sections.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in m_rows:
            c = int(r["concurrency"])
            ok = int(r["completed_requests"])
            ttft_p50 = float(r["ttft_p50_s"])
            ttft_p95 = float(r["ttft_p95_s"])
            user_tps = float(r["user_tok_per_s_mean"])
            thr = float(r["total_throughput_tok_per_s"])
            err = float(r["error_rate_pct"])
            cost = float(r["cost_per_1m_tokens_usd_at_4090_rate"])
            sections.append(
                f"| {c} | {ok} / {c} | {ttft_p50:.2f} | {ttft_p95:.2f} | "
                f"{user_tps:.3f} | {thr:.3f} | {err:.1f}% | ${cost:.2f} |"
            )
        sections.append("")

    sections.append("### Idle (1 User) vs Saturated (50 Users) Cost Summary\n")
    sections.append(
        "| Model | Idle (c=1) Throughput (tok/s) | Idle Cost / 1M Tokens | "
        "Saturated (c=50) Throughput (tok/s) | Saturated Cost / 1M Tokens | Delta (c=50 vs c=1) |"
    )
    sections.append("|---|---:|---:|---:|---:|---:|")
    for model in MODEL_ORDER:
        m_rows = {int(r["concurrency"]): r for r in by_model.get(model, [])}
        if 1 not in m_rows or 50 not in m_rows:
            continue
        t1 = float(m_rows[1]["total_throughput_tok_per_s"])
        c1 = float(m_rows[1]["cost_per_1m_tokens_usd_at_4090_rate"])
        t50 = float(m_rows[50]["total_throughput_tok_per_s"])
        c50 = float(m_rows[50]["cost_per_1m_tokens_usd_at_4090_rate"])
        pct = ((c50 - c1) / c1) * 100.0
        sign = "+" if pct >= 0 else ""
        sections.append(
            f"| {MODEL_DISPLAY.get(model, model)} | {t1:.3f} | ${c1:.2f} | "
            f"{t50:.3f} | ${c50:.2f} | {sign}{pct:.1f}% |"
        )
    sections.append("")
    return "\n".join(sections)


def format_quantization_tables(rows: list[dict[str, str]]) -> str:
    """Build summary and per-prompt Markdown tables for Q4_K_M vs Q8_0."""
    by_model: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_prompt: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        by_model[row["model"]].append(row)
        by_prompt[row["prompt_id"]][row["model"]] = row

    models = ["qwen2.5:7b-instruct-q4_K_M", "qwen2.5:7b-instruct-q8_0"]
    sections: list[str] = [
        "### Quantization Trade-off Summary (10 Prompts)\n",
        "| Model | Mean Decode (tok/s) | Median Decode (tok/s) | Mean TTFT (s) | "
        "Median TTFT (s) | Keyword / Format Match | Local Judge Mean (1-10) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        m_rows = by_model.get(m, [])
        if not m_rows:
            continue
        tps = [float(r["tok_per_s"]) for r in m_rows]
        ttft = [float(r["ttft_s"]) for r in m_rows]
        matches = sum(int(r["exact_keyword_match"]) for r in m_rows)
        judges = [float(r["judge_score"]) for r in m_rows]
        sections.append(
            f"| {MODEL_DISPLAY.get(m, m)} | {mean(tps):.3f} | {median(tps):.3f} | "
            f"{mean(ttft):.2f} | {median(ttft):.2f} | "
            f"{matches}/{len(m_rows)} ({100.0 * matches / len(m_rows):.0f}%) | "
            f"{mean(judges):.2f} / 10 |"
        )

    sections.append("\n### Per-Prompt Quantization Breakdown\n")
    sections.append(
        "| Prompt ID | Category | Q4 tok/s | Q8 tok/s | Q4 Match | Q8 Match | Q4 Judge | Q8 Judge |"
    )
    sections.append("|---|---|---:|---:|:---:|:---:|---:|---:|")
    for pid in sorted(by_prompt.keys()):
        q4 = by_prompt[pid].get("qwen2.5:7b-instruct-q4_K_M")
        q8 = by_prompt[pid].get("qwen2.5:7b-instruct-q8_0")
        if not q4 or not q8:
            continue
        cat = q4["category"]
        q4_m = "Pass" if int(q4["exact_keyword_match"]) else "Fail"
        q8_m = "Pass" if int(q8["exact_keyword_match"]) else "Fail"
        sections.append(
            f"| `{pid}` | {cat} | {float(q4['tok_per_s']):.3f} | {float(q8['tok_per_s']):.3f} | "
            f"{q4_m} | {q8_m} | {int(float(q4['judge_score']))}/10 | {int(float(q8['judge_score']))}/10 |"
        )
    sections.append("")
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Markdown tables from benchmark CSVs.")
    parser.add_argument("--results-dir", default="results", help="Directory containing benchmark CSV files.")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    load_rows = load_csv_rows(results_dir / "load_test.csv")
    quant_rows = load_csv_rows(results_dir / "quantization_eval.csv")

    print(format_load_test_tables(load_rows))
    print(format_quantization_tables(quant_rows))


if __name__ == "__main__":
    main()
