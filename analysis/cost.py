"""Equal-dollar accounting (Section 3.4 and Appendix "Cost Accounting").

GPT-5.6-sol is priced from its recorded tokens at list prices, plus a cache-write fee on every uncached input token
(the CLI does not report cache writes, so this is an upper bound). Qwen3.8-27B runs on our own GPUs and is charged a
flat share of the engine that served it: a 4-GPU H200 engine at $4.54 per GPU-hour serves 12 agents for 12 hours
($18.16 per agent-run), or 10 agents on the kernel tasks ($21.79). The alternative "token basis" prices Qwen3.8-27B
tokens at list rates with the same cache-write fee.
"""
from __future__ import annotations

from .bestofn import expected_best

PRICES = {  # USD per million tokens
    "gpt-5.6-sol": {"input": 4.0, "cache_read": 0.40, "cache_write": 5.0, "output": 20.0},
    "qwen3.8-27b": {"input": 0.25, "cache_read": 0.025, "cache_write": 0.3125, "output": 2.5},
}
H200_USD_PER_GPU_HOUR = 4.54
KERNEL_TASKS = {"kda", "mega", "swinmlp"}


def gpu_usd_per_agent(task: str) -> float:
    agents_per_engine = 10 if task in KERNEL_TASKS else 12
    return round(H200_USD_PER_GPU_HOUR * 4 * 12 / agents_per_engine, 2)


def token_usd(s, model: str, cache_write: bool = True) -> float:
    """USD of one sample's recorded usage (for a team row: its members' summed usage)."""
    p = PRICES[model]
    c = (s.input_tokens * p["input"] + s.cache_read_tokens * p["cache_read"]
         + (s.output_tokens + s.reasoning_tokens) * p["output"])
    if cache_write:
        c += s.input_tokens * p["cache_write"]
    return c / 1e6


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def spend_curve(scores, unit_usd: float) -> list[tuple[float, float]]:
    """[(spend, E[best of m samples])] for m = 1..L when every sample costs unit_usd."""
    return [((m + 1) * unit_usd, expected_best(scores, m + 1)) for m in range(len(scores))]


def best_within(budget: float, options: dict[str, tuple[list[float], float]]) -> tuple[float, str] | None:
    """Best expected score any option reaches within `budget`. options: label -> (pool, USD per sample).
    A pool smaller than what the budget buys is capped at its size (marked '+')."""
    best = None
    for label, (scores, unit) in options.items():
        m = int(budget // unit) if unit else 0
        if m < 1 or not scores:
            continue
        mm = min(m, len(scores))
        v = expected_best(scores, mm)
        if best is None or v > best[0]:
            best = (v, f"{label} x{mm}" + ("+" if m > len(scores) else ""))
    return best
