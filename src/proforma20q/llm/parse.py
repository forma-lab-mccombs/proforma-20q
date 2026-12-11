"""Parse a completion into per-horizon primitive forecasts.

The prompts ask for one line per horizon::

    Q1: revtq=1234.5, cogsq=800.1, ...
    Q2: ...

Verbatim port of the harness's ``parse_response``: lines that do not match are
ignored (so a reasoning preamble or a markdown fence is harmless), ``Q01`` is
normalized to ``Q1``, and a value split by a thousands separator
(``revtq=1,234.5`` -> ``revtq=1`` + ``234.5``) is DROPPED rather than kept as
the wrong leading digits -- a masked gap is recoverable, a wrong value is not.
"""
from __future__ import annotations

import re

_QUARTER_LINE = re.compile(r'^Q(\d+):\s*(.+)$')
_NUM_FRAGMENT = re.compile(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')


def parse_response(text: str) -> dict[str, dict[str, float]]:
    """``'Q1: revtq=X, cogsq=Y, ...'`` -> ``{'Q1': {'revtq': X, ...}, ...}``."""
    out: dict[str, dict[str, float]] = {}
    for line in (text or "").strip().splitlines():
        m = _QUARTER_LINE.match(line.strip())
        if not m:
            continue
        qn = f"Q{int(m.group(1))}"
        pairs: dict[str, float] = {}
        last_key = None
        for kv in m.group(2).split(","):
            kv = kv.strip()
            if "=" not in kv:
                if last_key is not None and _NUM_FRAGMENT.fullmatch(kv):
                    pairs.pop(last_key, None)
                last_key = None
                continue
            k, v = kv.split("=", 1)
            try:
                pairs[k.strip()] = float(v.strip())
                last_key = k.strip()
            except ValueError:
                last_key = None
        out[qn] = pairs
    return out


def min_required_horizons(max_horizon: int) -> int:
    """An origin whose completion parses to fewer horizons than this is dropped
    whole (the harness's partial-output tolerance)."""
    return max(1, int(max_horizon) // 2)
