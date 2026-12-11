"""Responses -> standard forecast parquet -> the benchmark's own scorer.

The models forecast raw USD. The regularized ``prediction`` the evaluator
scores is computed here exactly as the paper harness's ``finish_origin`` (and
the companion repo's ``llm_renormalize.py``) does it::

    prediction = clip((asinh(k * pred_raw / scale_q0) - mu) / (sigma + 1e-8), -6, 6)

with ``scale_q0`` the tuple view's ``scale`` account at the origin quarter and
``(k, mu, sigma)`` the build's regularization statistics for the item at the
origin quarter (nearest available quarter when the exact one is absent) -- the
same scale and statistics the build uses for the ``tabular_test`` truth.

Per origin: the completion is parsed; an origin with fewer than
``max(1, max_horizon // 2)`` parsed horizons is dropped whole; a horizon with no
returned primitive is left unscored (never filled with zeros); items the firm
does not report are stripped; the identities derive every aggregate; and one
row is written per (item, horizon <= the origin's max_horizon).

Scoring calls :func:`proforma20q.evaluate.evaluate_forecasts` on the build's
``tabular_test`` truth restricted to the sample's origins, so an LLM, Forma and
the baselines are scored by one scorer on one common sample.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import pf_full_targets
from ..schema import PARQUET_ENGINE, write_forecast
from .identities import derive_all
from .parse import min_required_horizons, parse_response
from .prompt import PreparedOrigin
from .run import RESPONSES, RUN_META, prepare_origins, read_archive, successful
from .sample import BuildPaths, origins_fingerprint, read_sample

MAX_ABS_ZSCORE = 6.0


class RegStatLookup:
    """Per-(feature, quarter) ``(k, mu, sigma)``, keyed by quarter Period, with
    the harness's nearest-quarter fallback."""

    def __init__(self, stats: pd.DataFrame):
        self._k: dict[str, float] = {}
        self._mu: dict[str, dict] = {}
        self._sigma: dict[str, dict] = {}
        self._sorted: dict[str, list] = {}
        for feat, grp in stats.groupby("feature"):
            self._k[str(feat)] = float(grp["k"].iloc[0])
            grp = grp.sort_values("quarter")
            periods = pd.PeriodIndex(pd.to_datetime(grp["quarter"]), freq="Q")
            self._mu[str(feat)] = dict(zip(periods, grp["mu"].astype(float)))
            self._sigma[str(feat)] = dict(zip(periods, grp["sigma"].astype(float)))
            self._sorted[str(feat)] = sorted(self._mu[str(feat)])

    @classmethod
    def from_parquet(cls, path) -> "RegStatLookup":
        return cls(pd.read_parquet(path, engine=PARQUET_ENGINE))

    def get(self, feat: str, quarter, *, nearest: bool = True
            ) -> tuple[float, float, float] | None:
        """``(k, mu, sigma)`` for ``feat`` at ``quarter``. ``nearest=False``
        turns the nearest-quarter fallback off and returns ``None`` instead --
        what the build does for a quarter it has no statistics for."""
        if feat not in self._k:
            return None
        p = pd.Timestamp(quarter).to_period("Q")
        mu = self._mu[feat].get(p)
        sg = self._sigma[feat].get(p)
        if mu is None or sg is None:
            avail = self._sorted[feat]
            if not avail or not nearest:
                return None
            idx = min(range(len(avail)), key=lambda i: abs((avail[i] - p).n))
            mu, sg = self._mu[feat][avail[idx]], self._sigma[feat][avail[idx]]
        return self._k[feat], float(mu), float(sg)


def reg_value(v: float, scale: float, k: float, mu: float, sigma: float) -> float:
    if v is None or not math.isfinite(v) or scale is None or not math.isfinite(scale) or scale <= 0:
        return float("nan")
    r = (math.asinh(k * v / scale) - mu) / (sigma + 1e-8)
    return float(np.clip(r, -MAX_ABS_ZSCORE, MAX_ABS_ZSCORE))


def origin_rows(origin: PreparedOrigin, text: str, reg: RegStatLookup,
                targets: set[str] | None = None) -> tuple[list[dict], str | None, dict]:
    """``(rows, drop_reason, info)`` for one answered origin."""
    raw = parse_response(text)
    info = {"n_horizons_parsed": len(raw)}
    if not raw or len(raw) < min_required_horizons(origin.max_horizon):
        return [], "too_few_horizons", info
    active = set(origin.active_list)
    rows: list[dict] = []
    n_returned = 0
    for h in range(1, origin.max_horizon + 1):
        prims = {k: v for k, v in raw.get(f"Q{h}", {}).items() if k in active}
        if not prims:
            continue
        n_returned += len(prims)
        full, _ = derive_all(prims)
        for target, pred_raw in full.items():
            if targets is not None and target not in targets:
                continue
            if pred_raw is None or not math.isfinite(pred_raw):
                continue
            rs = reg.get(target, origin.q0)
            if rs is None:
                continue
            rows.append({"firm": origin.gvkey, "target": target, "origin": origin.q0,
                         "horizon": h, "prediction": reg_value(pred_raw, origin.scale_q0, *rs),
                         "pred_raw": float(pred_raw)})
    info["adherence"] = n_returned / max(1, len(active) * origin.max_horizon)
    return rows, (None if rows else "no_scoreable_rows"), info


def forecast_name(run_dir: Path) -> str:
    return f"llm_{Path(run_dir).name}"


def build_forecast(run_dir, processed, tag: str | None = None, sample_path=None, *,
                   tuple_frame=None, reg: RegStatLookup | None = None) -> tuple[pd.DataFrame, dict]:
    """Parse a run's archive into a submission-schema frame (plus ``pred_raw``)."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / RUN_META).read_text(encoding="utf-8"))
    paths = BuildPaths.resolve(processed, tag)
    if reg is None:
        paths.require("reg_stats")
        reg = RegStatLookup.from_parquet(paths.reg_stats)
    if sample_path is None:
        raise ValueError("pass the sample file the run used (--sample)")
    sample = read_sample(sample_path)
    fp = origins_fingerprint(sample)
    if meta.get("sample_fingerprint") and fp != meta["sample_fingerprint"]:
        raise ValueError(
            f"ERROR: --sample {sample_path} hashes to {fp}, but the run was made on sample "
            f"{meta['sample_fingerprint']}. Pass the sample file the run used.")
    origins, skipped = prepare_origins(paths, sample, industry=meta.get("industry", True),
                                       present_in_q0=meta.get("present_in_q0", True),
                                       tuple_frame=tuple_frame)
    records = read_archive(run_dir / RESPONSES)
    answered = successful(records)
    targets = set(pf_full_targets())
    rows: list[dict] = []
    drops: dict[str, int] = dict(skipped)
    n_trunc = n_scored = 0
    adherence = []
    prompt_mismatch = 0
    no_text: list[dict] = []
    for o in origins:
        rec = answered.get(o.custom_id)
        if rec is None:
            drops["unanswered"] = drops.get("unanswered", 0) + 1
            continue
        if not rec.get("completion"):
            # answered_unparsed: the provider replied, but in a shape the parser
            # could not read. The reply is in raw_responses.jsonl; it is not
            # re-sent and not scored until `llm reparse` recovers it.
            # answered_no_text: a well-formed reply with no answer text (e.g.
            # max_tokens spent on reasoning). Paid for; not re-sent unless
            # `llm run --retry-empty`; listed with its stop reason.
            why = ("refusal" if rec.get("stop_reason") == "refusal"
                   else "answered_unparsed" if rec.get("unparsed") else "answered_no_text")
            drops[why] = drops.get(why, 0) + 1
            if why == "answered_no_text":
                no_text.append({"custom_id": o.custom_id, "stop_reason": rec.get("stop_reason"),
                                "error": rec.get("error"), "legacy_record": "no_text" not in rec})
            continue
        if rec.get("stop_reason") in ("max_tokens", "length", "max_output_tokens"):
            n_trunc += 1
        if rec.get("user_msg_sha") and rec["user_msg_sha"] != _short(o.user_msg):
            prompt_mismatch += 1
        r, why, info = origin_rows(o, rec["completion"], reg, targets)
        if why:
            drops[why] = drops.get(why, 0) + 1
            continue
        n_scored += 1
        adherence.append(info["adherence"])
        rows.extend(r)
    df = pd.DataFrame(rows, columns=["firm", "target", "origin", "horizon", "prediction",
                                     "pred_raw"])
    report = {
        "run_dir": str(run_dir), "model": meta.get("model"), "prompt_version": meta.get("prompt_version"),
        "effort": meta.get("effort"), "sample_fingerprint": meta.get("sample_fingerprint"),
        "n_sample": len(sample), "n_origins_scored": n_scored,
        "origins_dropped": drops, "n_truncated_completions": n_trunc,
        "n_prompt_sha_mismatch": prompt_mismatch,
        "mean_item_adherence": float(np.mean(adherence)) if adherence else None,
        "n_rows": int(len(df)),
        "n_rows_clipped": int((df["prediction"].abs() >= MAX_ABS_ZSCORE).sum()) if len(df) else 0,
        "answered_no_text": no_text,
    }
    if prompt_mismatch:
        print(f"  WARNING: {prompt_mismatch} answered origin(s) were prompted with a different "
              "user message than this build produces (different build or vintage?).")
    if drops.get("answered_unparsed"):
        from .run import warn_unparsed
        warn_unparsed(drops["answered_unparsed"], run_dir)
    if no_text:
        print(f"  dropped {len(no_text):,} origin(s) answered with no answer text:")
        for d in no_text[:20]:
            print(f"    {d['custom_id']}: stop_reason={d['stop_reason']!r} -- {d['error']}"
                  + ("  (record from before `no_text` was recorded)" if d["legacy_record"] else ""))
        if len(no_text) > 20:
            print(f"    ... and {len(no_text) - 20:,} more (score_report.json lists them all)")
        print("  They are not re-sent; `llm run --retry-empty` sends them again (billed again).")
    return df, report


def _short(text: str) -> str:
    from .prompt import short_sha
    return short_sha(text)


def write_llm_forecast(df: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_forecast(df[["firm", "target", "origin", "horizon", "prediction"]], path)
    return path


# ---------------------------------------------------------------------------
# Truth restricted to the sample, and scoring
# ---------------------------------------------------------------------------
def load_sample_truth(truth_path, sample: pd.DataFrame) -> pd.DataFrame:
    """The ``tabular_test`` truth columns (``{t}_level_0`` / ``{t}_t{h}``) for
    the sample's ``(firm, origin)`` rows only, streamed by row-group."""
    import fastparquet

    from ..schema import normalize_columns
    from ..truth_grid import canon_firm_ids, canon_origin

    pf = fastparquet.ParquetFile(str(truth_path))
    cols = list(pf.columns)
    firm_col = "firm" if "firm" in cols else "firm_id"
    org_col = "origin" if "origin" in cols else "quarter"
    want = [firm_col, org_col] + [c for c in cols
                                 if c.endswith("_level_0") or _is_target_col(c)]
    keys = set(zip(canon_firm_ids(sample["gvkey"]).astype("int64"),
                   canon_origin(sample["q0_date"])))
    firms = {k[0] for k in keys}
    parts = []
    for rg in pf.iter_row_groups(columns=want):
        f = canon_firm_ids(rg[firm_col])
        sel = f.isin(firms).to_numpy()
        if not sel.any():
            continue
        rg = rg[sel]
        o = canon_origin(rg[org_col])
        k = list(zip(canon_firm_ids(rg[firm_col]).astype("int64"), o))
        rg = rg[[x in keys for x in k]]
        if len(rg):
            parts.append(rg)
    if not parts:
        raise ValueError(f"none of the sample's origins are rows of {truth_path}")
    return normalize_columns(pd.concat(parts, ignore_index=True))


def _is_target_col(c: str) -> bool:
    head, sep, tail = c.rpartition("_t")
    return bool(sep) and tail.isdigit()


def score(forecasts: dict, truth: pd.DataFrame, *, verbose: bool = True):
    from ..evaluate import evaluate_forecasts
    return evaluate_forecasts(forecasts, truth, verbose=verbose)
