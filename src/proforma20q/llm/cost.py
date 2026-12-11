"""Dollar cost of a run from the usage each response recorded.

Rates are **list** prices in USD per million tokens; a batch run is billed at
``batch_discount`` (0.5 on both Anthropic and OpenAI) of list. The built-in
table is a convenience snapshot and WILL go stale: pass ``--rates rates.yaml``
to override or extend it::

    batch_discount: 0.5            # optional
    models:
      claude-opus-5-5: {input: 4.00, output: 20.00, cache_read: 0.20, cache_write: 5.00}
      my-new-model:    {input: 1.00, output: 4.00}

``cache_read`` defaults to 0.1x ``input`` when omitted; ``cache_write`` to 1.25x
``input`` (Anthropic's prompt-caching multiplier), or to 1x ``input`` for an
OpenAI model (``gpt-*``, ``o*``). A ``cache_write`` that is given is honoured --
so an old ``cache_write: 0`` for an OpenAI model now makes cache-write tokens
free; drop it. OpenAI reports cache-write tokens (``cache_write_tokens``) as a
subset of the prompt tokens, and the adapter moves them out of
``input_tokens`` into ``cache_creation_input_tokens`` -- so each token is priced
once, at ``cache_write``. Where no cache-write price is published, the
built-in OpenAI rows price them at the input rate, i.e. exactly as before they
were split out. A model id is matched exactly, or as a table key plus
a date suffix (``-YYYYMMDD`` / ``-YYYY-MM-DD``), so a dated id prices as its
alias. Nothing else matches: ``gpt-5.5-pro`` is NOT priced as ``gpt-5.5``, nor
``claude-opus-5-6`` as ``claude-opus-5``. An unpriced model is reported with
its token counts and ``cost = None``, never as $0.

Each archive record is priced by how it was made: a record with a
``batch_id`` at the batch discount, any other at list. Records of one batch
are counted once per origin even if collected twice.
"""
from __future__ import annotations

import json
import re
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
    # OpenAI: cache_write = input. No separate cache-write price is published;
    # cache-write tokens are part of the prompt total and were billed as plain
    # input before the usage split them out, so this prices them unchanged.
    "gpt-5.5": {"input": 5.00, "output": 30.00, "cache_read": 0.50, "cache_write": 5.00},
    # OpenAI pricing page, short context (<= 272K input). Batch API: exactly half
    # (input 1.00, cached 0.05, output 5.00) = the default batch_discount 0.5.
    "gpt-6.2-sol": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.00},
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


_DATE_SUFFIX = re.compile(r"^(.+?)-(\d{8}|\d{4}-\d{2}-\d{2})$")


def rate_for(model: str, rates: dict) -> dict | None:
    m = (model or "").lower().split("/")[-1]
    if m not in rates:
        dated = _DATE_SUFFIX.match(m)
        if not (dated and dated.group(1) in rates):
            return None
        m = dated.group(1)
    r = rates[m]
    out = dict(r)
    out.setdefault("cache_read", out["input"] * 0.10)
    # OpenAI cache-write tokens are part of the prompt and have no write
    # premium: priced at the input rate unless the table says otherwise.
    # (Anthropic: 1.25x input, its 5-minute cache-write multiplier.)
    from .providers import infer_provider
    openai = infer_provider(m) == "openai"
    out.setdefault("cache_write", out["input"] * (1.0 if openai else 1.25))
    return out


def cost_of(usage: dict, rate: dict, multiplier: float = 1.0) -> float:
    return multiplier * (
        (usage.get("input_tokens", 0) or 0) * rate["input"]
        + (usage.get("output_tokens", 0) or 0) * rate["output"]
        + (usage.get("cache_read_input_tokens", 0) or 0) * rate["cache_read"]
        + (usage.get("cache_creation_input_tokens", 0) or 0) * rate["cache_write"]
    ) / 1_000_000.0


def _is_answer(rec: dict) -> bool:
    """A record of a reply the provider answered (and billed): text, a
    refusal, an unparsed payload, or a reply with no text (also as recorded
    before ``no_text`` existed)."""
    from .providers import NO_TEXT
    return bool(rec.get("completion") or rec.get("stop_reason") == "refusal" or rec.get("unparsed")
                or rec.get("no_text") or str(rec.get("error") or "").startswith(NO_TEXT))


def summarize_cost(records: list[dict], model: str, *, batch: bool | None = None,
                   rates_path=None, max_tokens: int | None = None) -> dict:
    """Aggregate usage over archive records (every billed call, including ones
    later superseded by a retry) and price it. Each record is priced by its own
    ``batch_id`` (batch discount) or its absence (list); ``batch`` only decides
    for old records that carry no ``batch_id`` field at all."""
    rates, discount = load_rates(rates_path)
    rate = rate_for(model, rates)
    tok = defaultdict(int)
    tok_by = {"batch": defaultdict(int), "list": defaultdict(int)}
    n_calls = 0
    near_cap = 0
    reasoning = n_reasoning = 0
    # One billed call per provider response. Records of the same response --
    # the same raw_id (an `llm reparse` record supersedes the one it re-read),
    # or the same (batch, origin) collected twice -- count once; the LAST
    # record wins, since a re-extraction may have read the usage correctly.
    calls: dict = {}
    last: dict = {}
    for i, rec in enumerate(records):
        bid = rec.get("batch_id")
        key = (("raw", rec["raw_id"]) if rec.get("raw_id")
               else ("batch", bid, rec.get("custom_id")) if bid else ("record", i))
        last[key] = rec
        if not rec.get("usage"):
            continue
        calls[key] = rec
    # Answers (paid calls) for which no usage was recorded anywhere: their cost
    # is missing from the total, so they are counted and reported.
    no_usage = sum(1 for key, rec in last.items()
                   if _is_answer(rec) and not any((calls.get(key) or {}).get("usage", {}).get(k)
                                                  for k in USAGE_KEYS))
    for rec in calls.values():
        u = rec["usage"]
        bid = rec.get("batch_id")
        kind = "batch" if (bid or ("batch_id" not in rec and batch)) else "list"
        n_calls += 1
        for k in USAGE_KEYS:
            v = int(u.get(k, 0) or 0)
            tok[k] += v
            tok_by[kind][k] += v
        if max_tokens and (u.get("output_tokens", 0) or 0) >= 0.94 * max_tokens:
            near_cap += 1
        if u.get("reasoning_tokens") is not None:
            # Reported, never priced: reasoning tokens are part of output_tokens.
            reasoning += int(u["reasoning_tokens"] or 0)
            n_reasoning += 1
    cost = None
    if rate:
        cost = cost_of(tok_by["batch"], rate, discount) + cost_of(tok_by["list"], rate, 1.0)
    kinds = [k for k in ("batch", "list") if any(tok_by[k].values())]
    pricing = kinds[0] if len(kinds) == 1 else ("mixed" if kinds else ("batch" if batch else "list"))
    return {"model": model, "billed_calls": n_calls, "tokens": dict(tok),
            "tokens_batch": dict(tok_by["batch"]), "tokens_list": dict(tok_by["list"]),
            "rate_per_mtok": rate, "pricing": pricing, "batch_discount": discount,
            "multiplier": discount if pricing == "batch" else (1.0 if pricing == "list" else None),
            "cost_usd": cost,
            "cost_per_call_usd": (cost / n_calls) if (cost is not None and n_calls) else None,
            "near_max_tokens_calls": near_cap,
            # Of the output tokens, how many the provider reported as reasoning
            # (None: no call reported any). Already inside output_tokens.
            "reasoning_tokens": reasoning if n_reasoning else None,
            "reasoning_tokens_calls": n_reasoning,
            "answered_without_usage": no_usage,
            "note": None if rate else f"no rate for {model!r}; pass --rates"}
