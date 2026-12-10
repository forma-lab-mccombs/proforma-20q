"""Dollar cost of a run from the usage each response recorded.

Rates are **list** prices in USD per million tokens; a batch run is billed at
``batch_discount`` (0.5 on both Anthropic and OpenAI) of list. The built-in
table is a convenience snapshot and WILL go stale: pass ``--rates rates.yaml``
to override or extend it::

    batch_discount: 0.5            # optional
    models:
      claude-opus-5-5: {input: 4.00, output: 20.00, cache_read: 0.20, cache_write: 5.00}
      my-new-model:    {input: 1.00, output: 4.00}

``cache_read`` / ``cache_write`` default to 0.1x / 1.25x ``input`` when omitted
(Anthropic's prompt-caching multipliers; OpenAI caching has no write premium --
set ``cache_write: 0``). A model id is matched exactly, then by the longest
table key that prefixes it (so a dated id prices as its alias). An unpriced
model is reported with its token counts and ``cost = None``, never as $0.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

DEFAULT_BATCH_DISCOUNT = 0.5

# List prices, USD per 1M tokens, as of 2026-12 (provider pricing pages).
# Override with --rates; do not treat these as authoritative.
DEFAULT_RATES: dict[str, dict[str, float]] = {
    "claude-fable-5-2": {"input": 8.00, "output": 40.00, "cache_read": 0.20},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20},
    "claude-opus-5": {"input": 5.00, "output": 25.00},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10},
    "claude-sonnet-5": {"input": 2.00, "output": 10.00},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
    "gpt-5.5": {"input": 5.00, "output": 30.00, "cache_read": 0.50, "cache_write": 0.0},
}

USAGE_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens",
              "cache_read_input_tokens")


def load_rates(path=None) -> tuple[dict[str, dict[str, float]], float]:
    """``(rates, batch_discount)``: the defaults, overlaid by a YAML/JSON file."""
    rates = {k: dict(v) for k, v in DEFAULT_RATES.items()}
    discount = DEFAULT_BATCH_DISCOUNT
    if path:
        text = Path(path).read_text(encoding="utf-8")
        if str(path).endswith(".json"):
            spec = json.loads(text)
        else:
            import yaml
            spec = yaml.safe_load(text) or {}
        models = spec.get("models", spec if "batch_discount" not in spec else {})
        for m, r in (models or {}).items():
            rates[str(m).lower()] = {k: float(v) for k, v in r.items()}
        if "batch_discount" in spec:
            discount = float(spec["batch_discount"])
    return rates, discount


def rate_for(model: str, rates: dict) -> dict | None:
    m = (model or "").lower().split("/")[-1]
    if m in rates:
        r = rates[m]
    else:
        keys = [k for k in rates if m.startswith(k)]
        if not keys:
            return None
        r = rates[max(keys, key=len)]
    out = dict(r)
    out.setdefault("cache_read", out["input"] * 0.10)
    out.setdefault("cache_write", out["input"] * 1.25)
    return out


def cost_of(usage: dict, rate: dict, multiplier: float = 1.0) -> float:
    return multiplier * (
        (usage.get("input_tokens", 0) or 0) * rate["input"]
        + (usage.get("output_tokens", 0) or 0) * rate["output"]
        + (usage.get("cache_read_input_tokens", 0) or 0) * rate["cache_read"]
        + (usage.get("cache_creation_input_tokens", 0) or 0) * rate["cache_write"]
    ) / 1_000_000.0


def summarize_cost(records: list[dict], model: str, *, batch: bool, rates_path=None,
                   max_tokens: int | None = None) -> dict:
    """Aggregate usage over archive records (every billed call, including ones
    later superseded by a retry) and price it."""
    rates, discount = load_rates(rates_path)
    rate = rate_for(model, rates)
    mult = discount if batch else 1.0
    tok = defaultdict(int)
    n_calls = 0
    near_cap = 0
    for rec in records:
        u = rec.get("usage")
        if not u:
            continue
        n_calls += 1
        for k in USAGE_KEYS:
            tok[k] += int(u.get(k, 0) or 0)
        if max_tokens and (u.get("output_tokens", 0) or 0) >= 0.94 * max_tokens:
            near_cap += 1
    cost = cost_of(tok, rate, mult) if rate else None
    return {"model": model, "billed_calls": n_calls, "tokens": dict(tok),
            "rate_per_mtok": rate, "pricing": "batch" if batch else "list",
            "multiplier": mult, "cost_usd": cost,
            "cost_per_call_usd": (cost / n_calls) if (cost is not None and n_calls) else None,
            "near_max_tokens_calls": near_cap,
            "note": None if rate else f"no rate for {model!r}; pass --rates"}
