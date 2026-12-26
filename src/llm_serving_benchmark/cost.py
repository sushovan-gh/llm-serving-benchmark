"""Cost-per-1M-tokens simulation anchored to a reference cloud GPU hourly rate.

This module intentionally separates the arithmetic from the benchmark runner so
the README table, CSV exports, and unit tests all use the exact same formula:

    cost_per_1m_tokens = (hourly_rate_usd / 3600) * (1_000_000 / throughput_tok_per_s)
"""

from __future__ import annotations

RTX_4090_HOURLY_USD = 0.74


def cost_per_1m_tokens_usd(
    throughput_tokens_per_sec: float,
    hourly_rate_usd: float = RTX_4090_HOURLY_USD,
) -> float | None:
    """Return USD per 1,000,000 generated tokens at the given throughput.

    Returns None when throughput is zero (e.g., all requests timed out) rather
    than returning inf/NaN, which breaks CSV/JSON formatting.
    """
    if throughput_tokens_per_sec <= 0.0:
        return None
    seconds_per_1m_tokens = 1_000_000.0 / throughput_tokens_per_sec
    hours_per_1m_tokens = seconds_per_1m_tokens / 3600.0
    return hours_per_1m_tokens * hourly_rate_usd
