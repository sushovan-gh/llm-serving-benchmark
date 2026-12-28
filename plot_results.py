"""Generate publication-clean PNG charts from results/load_test.csv and results/quantization_eval.csv.

Charts produced:
  1. results/ttft_vs_concurrency.png  - TTFT p50 & p95 vs Concurrent Users for all 3 models
  2. results/throughput_vs_concurrency.png - Aggregate throughput (tok/s) & error rate (%) vs concurrency
  3. results/quantization_tradeoff.png - Q4_K_M vs Q8_0 speed (tok/s) and quality (match % & judge score)
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODEL_STYLE: dict[str, tuple[str, str, str]] = {
    "qwen2.5:7b-instruct-q4_K_M": ("Qwen2.5 7B (Q4_K_M)", "#2563eb", "o"),
    "qwen2.5:7b-instruct-q8_0": ("Qwen2.5 7B (Q8_0)", "#dc2626", "s"),
    "llama3.1:8b-instruct-q4_K_M": ("Llama 3.1 8B (Q4_K_M)", "#059669", "^"),
}


def _to_float(val: str) -> float | None:
    try:
        return float(val) if val not in ("", None) else None
    except ValueError:
        return None


def plot_load_test(csv_path: Path, out_dir: Path) -> None:
    if not csv_path.exists():
        print(f"[plot] Skipping load test charts ({csv_path} not found)")
        return

    by_model: dict[str, list[dict[str, str]]] = defaultdict(list)
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            by_model[row["model"]].append(row)

    # 1. TTFT vs Concurrent Users (p95 solid, p50 dashed)
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
    for model, rows in by_model.items():
        rows.sort(key=lambda r: int(r["concurrency"]))
        label, color, marker = MODEL_STYLE.get(model, (model, "#4b5563", "o"))
        xs = [int(r["concurrency"]) for r in rows]
        p95 = [_to_float(r["ttft_p95_s"]) for r in rows]
        p50 = [_to_float(r["ttft_p50_s"]) for r in rows]

        valid_p95 = [(x, y) for x, y in zip(xs, p95, strict=True) if y is not None]
        valid_p50 = [(x, y) for x, y in zip(xs, p50, strict=True) if y is not None]
        if valid_p95:
            ax.plot(
                [x for x, _ in valid_p95],
                [y for _, y in valid_p95],
                label=f"{label} — p95",
                color=color,
                marker=marker,
                linewidth=2.2,
                markersize=7,
            )
        if valid_p50:
            ax.plot(
                [x for x, _ in valid_p50],
                [y for _, y in valid_p50],
                label=f"{label} — p50",
                color=color,
                marker=marker,
                linestyle="--",
                alpha=0.65,
                linewidth=1.5,
                markersize=5,
            )

    ax.set_title("Time to First Token (TTFT) vs Concurrent Users (CPU, OLLAMA_NUM_PARALLEL=1)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Concurrent Users", fontsize=11)
    ax.set_ylabel("TTFT (seconds)", fontsize=11)
    ax.set_xticks([1, 5, 10, 25, 50])
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, ncol=2, frameon=True)
    fig.tight_layout()
    ttft_out = out_dir / "ttft_vs_concurrency.png"
    fig.savefig(ttft_out)
    plt.close(fig)
    print(f"[plot] Saved {ttft_out}")

    # 2. Aggregate Throughput & Error Rate vs Concurrency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)
    for model, rows in by_model.items():
        rows.sort(key=lambda r: int(r["concurrency"]))
        label, color, marker = MODEL_STYLE.get(model, (model, "#4b5563", "o"))
        xs = [int(r["concurrency"]) for r in rows]
        tps = [float(r["total_throughput_tok_per_s"]) for r in rows]
        err = [float(r["error_rate_pct"]) for r in rows]
        ax1.plot(xs, tps, label=label, color=color, marker=marker, linewidth=2.2, markersize=6)
        ax2.plot(xs, err, label=label, color=color, marker=marker, linewidth=2.2, markersize=6)

    ax1.set_title("Total Throughput vs Concurrent Users", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Concurrent Users")
    ax1.set_ylabel("Total Throughput (tokens / sec)")
    ax1.set_xticks([1, 5, 10, 25, 50])
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5)

    ax2.set_title("Timeout / Error Rate vs Concurrent Users", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Concurrent Users")
    ax2.set_ylabel("Error / Timeout Rate (%)")
    ax2.set_xticks([1, 5, 10, 25, 50])
    ax2.set_ylim(-2, 105)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    tp_out = out_dir / "throughput_vs_concurrency.png"
    fig.savefig(tp_out)
    plt.close(fig)
    print(f"[plot] Saved {tp_out}")


def plot_quantization(csv_path: Path, out_dir: Path) -> None:
    if not csv_path.exists():
        print(f"[plot] Skipping quantization chart ({csv_path} not found)")
        return

    by_model: dict[str, list[dict[str, str]]] = defaultdict(list)
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            by_model[row["model"]].append(row)

    models = ["qwen2.5:7b-instruct-q4_K_M", "qwen2.5:7b-instruct-q8_0"]
    present = [m for m in models if m in by_model]
    if len(present) < 2:
        print("[plot] Need both Q4_K_M and Q8_0 rows to plot quantization trade-off")
        return

    labels = [MODEL_STYLE[m][0] for m in present]
    colors = [MODEL_STYLE[m][1] for m in present]

    mean_tps = [float(np.mean([float(r["tok_per_s"]) for r in by_model[m]])) for m in present]
    mean_ttft = [float(np.mean([float(r["ttft_s"]) for r in by_model[m]])) for m in present]
    match_pct = [100.0 * float(np.mean([int(r["exact_keyword_match"]) for r in by_model[m]])) for m in present]
    judge_mean = [float(np.mean([float(r["judge_score"]) for r in by_model[m]])) for m in present]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), dpi=150)

    bars0 = axes[0].bar(labels, mean_tps, color=colors, width=0.55)
    axes[0].set_title("Mean Decode Speed (tok/s)", fontweight="bold")
    axes[0].set_ylabel("Tokens / sec (higher is faster)")
    axes[0].set_ylim(0, max(mean_tps) * 1.22)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars0, mean_tps, strict=True):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(mean_tps) * 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    bars1 = axes[1].bar(labels, mean_ttft, color=colors, width=0.55)
    axes[1].set_title("Mean TTFT (seconds)", fontweight="bold")
    axes[1].set_ylabel("Seconds (lower is faster)")
    axes[1].set_ylim(0, max(mean_ttft) * 1.18)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars1, mean_ttft, strict=True):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(mean_ttft) * 0.03, f"{v:.2f}s", ha="center", va="bottom", fontsize=9)

    x = np.arange(len(labels))
    w = 0.35
    b_match = axes[2].bar(x - w / 2, match_pct, width=w, label="Keyword/Format Match (%)", color="#1d4ed8")
    b_judge = axes[2].bar(x + w / 2, [j * 10.0 for j in judge_mean], width=w, label="Local Judge (score x10)", color="#0d9488")
    axes[2].set_title("Quality on 10 Reference Prompts", fontweight="bold")
    axes[2].set_ylabel("Score (0 - 100 scale)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylim(0, 115)
    axes[2].grid(True, axis="y", linestyle=":", alpha=0.5)
    axes[2].legend(fontsize=8)
    for b, v in zip(b_match, match_pct, strict=True):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5)
    for b, v in zip(b_judge, judge_mean, strict=True):
        axes[2].text(b.get_x() + b.get_width() / 2, v * 10 + 1.5, f"{v:.1f}/10", ha="center", va="bottom", fontsize=8.5)

    for ax in axes:
        ax.tick_params(axis="x", labelsize=8.5)

    fig.suptitle("Quantization Trade-off: Qwen2.5 7B Q4_K_M vs Q8_0 (CPU)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    q_out = out_dir / "quantization_tradeoff.png"
    fig.savefig(q_out)
    plt.close(fig)
    print(f"[plot] Saved {q_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot load test and quantization benchmark results.")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    out_dir = Path(args.results_dir)
    plot_load_test(out_dir / "load_test.csv", out_dir)
    plot_quantization(out_dir / "quantization_eval.csv", out_dir)


if __name__ == "__main__":
    main()
