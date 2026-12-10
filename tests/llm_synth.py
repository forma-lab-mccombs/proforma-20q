"""Synthetic build artifacts for the LLM-track tests. No real data anywhere:
random firms, random values, flat regularization statistics."""
from __future__ import annotations

import socket
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from proforma20q.llm.identities import DERIVED, PRIMITIVES
from proforma20q.llm.sample import q_to_period

AMBIENT_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
               "ANTHROPIC_PROFILE", "OPENAI_API_KEY", "OPENAI_BASE_URL")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Every LLM test runs with real sockets disabled -- whatever library opens
    them (httpx, the SDK's own bundled transport, anything else) -- and with
    no ambient credentials, so a test can never reach a provider or bill."""
    def refuse(*a, **k):
        raise RuntimeError("network access attempted in an LLM-track test")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    for k in AMBIENT_ENV:
        monkeypatch.delenv(k, raising=False)
    yield


TAG = "synthtag"
SUFFIX = f"pf_full__{TAG}"


def synthetic_tuple(n_firms: int = 30, q_lo: int = 140, q_hi: int = 221, seed: int = 3,
                    gaps: bool = True) -> tuple[pd.DataFrame, dict[str, int], dict[int, str]]:
    """(tuple frame, account_name -> id, firm_id_int -> gvkey string)."""
    rng = np.random.default_rng(seed)
    accounts = sorted(set(PRIMITIVES) | set(DERIVED) | {"scale"})
    acc_id = {a: i for i, a in enumerate(accounts)}
    gvkeys = {i: f"{1000 + 7 * i:06d}" for i in range(n_firms)}
    rows = []
    for fid in range(n_firms):
        start = int(rng.integers(q_lo, q_lo + 30))
        end = int(rng.integers(q_hi - 40, q_hi + 1))
        hole = (int(rng.integers(start + 10, end - 5))
                if gaps and fid % 3 == 0 and end - 5 > start + 10 else None)
        base = float(rng.lognormal(5, 1))
        reported = [a for a in PRIMITIVES if rng.random() > 0.3] + ["revtq", "atq", "ltq", "seqq"]
        for q in range(start, end + 1):
            if hole is not None and hole <= q < hole + 2:
                continue
            for a in set(reported):
                rows.append((fid, acc_id[a], q, base * float(rng.lognormal(0, 0.3)), fid % 5))
            rows.append((fid, acc_id["scale"], q, base * 3.0, fid % 5))
    df = pd.DataFrame(rows, columns=["firm_id", "account_id", "quarter", "value", "industry_id"])
    return df, acc_id, gvkeys


def write_build(tmp: Path, n_firms: int = 30, seed: int = 3) -> tuple[Path, pd.DataFrame]:
    """A processed dir with the tuple view, id maps and reg stats."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    tup, acc_id, gvkeys = synthetic_tuple(n_firms=n_firms, seed=seed)
    pd.DataFrame({"account_id": list(acc_id.values()), "account_name": list(acc_id)}).to_csv(
        tmp / f"account_id_map__{SUFFIX}.csv", index=False)
    pd.DataFrame({"firm_id_int": list(gvkeys), "firm_id": list(gvkeys.values())}).to_csv(
        tmp / f"firm_id_map__{SUFFIX}.csv", index=False)
    pd.DataFrame({"industry_id": [0, 1, 2, 3, 4],
                  "industry_name": ["Agric", "Food", "Chips", "Rtail", "Unknown"]}).to_csv(
        tmp / f"industry_id_map__{SUFFIX}.csv", index=False)
    tup.to_parquet(tmp / f"tuple_test__{SUFFIX}.parquet", engine="fastparquet", index=False)
    feats = sorted(acc_id)
    qs = [q_to_period(q).to_timestamp(how="end") for q in range(100, 222)]
    rs = pd.DataFrame([(q, 0.1, 1.5, f, 2.0) for f in feats for q in qs],
                      columns=["quarter", "mu", "sigma", "feature", "k"])
    rs.to_parquet(tmp / f"regularization_stats__{SUFFIX}.parquet", engine="fastparquet",
                  index=False)
    return tmp, tup
