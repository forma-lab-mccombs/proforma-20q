"""Dollar forecasts -> a submission in the benchmark's regularized space.

The evaluator scores ``prediction`` in the build's regularized space. A model
that forecasts in USD millions has to be converted first, and the conversion is
fully determined by a build's outputs::

    z = clip((asinh(k_item * v / S_origin) - mu[item, origin]) / sigma[item, origin], -6, +6)

``v``
    the forecast LEVEL of the item at ``origin + horizon``, in USD millions.
``S_origin``
    the firm's size proxy at the ORIGIN quarter (``|ltq| + |seqq| + 0.001``,
    else ``|atq| + 0.001``; ``task.yaml`` ``scaling``), in USD millions. It is
    the ``scale`` account of the build's tuple view. Never the size at the
    quarter being forecast.
``k_item``, ``mu``, ``sigma``
    the build's ``regularization_stats__<suffix>.parquet``: ``k`` per item,
    ``mu`` / ``sigma`` per item AND per quarter, read at the ORIGIN quarter.

This module does that lookup and arithmetic. It reuses the LLM track's
statistics lookup (:class:`proforma20q.llm.score.RegStatLookup`) and the
package transform (:func:`proforma20q.transforms.regularize`), so a dollar
forecast converted here and an LLM answer scored by ``proforma20q llm score``
land in the same space by the same rule. Two details follow the BUILD rather
than the LLM harness, because the build is what the truth file was made with:
the division is by ``sigma`` itself (the harness adds ``1e-8``, a relative
difference of ``1e-8 / sigma``), and an origin quarter without statistics
converts to NaN (the harness borrows the nearest quarter's; the build has no
truth there to score against).

Three entry points:

* :func:`usd_to_submission` -- one frame in, one submission frame out
  (optionally written).
* :func:`iter_usd_to_submission` / :meth:`UsdConverter.convert_blocks` -- an
  iterator of blocks, for :func:`proforma20q.schema.write_forecast_blocks`. A
  full-coverage forecast is 617,034,600 rows and must never be one frame.
* :func:`round_trip_check` -- converts the REALIZED dollar values of a build
  and compares them with that build's truth file. If it passes, the rule above
  is the one your build was made with.

What is checked, and what cannot be, is in ``docs/dollar-forecasts.md``.
"""
from __future__ import annotations

import re
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import load_task_config, pf_full_targets
from .schema import (
    ALIASES,
    FIRM_COL,
    HORIZON_COL,
    ORIGIN_COL,
    PARQUET_ENGINE,
    PREDICTION_COL,
    SIGMA_COL,
    TARGET_COL,
    SubmissionError,
    write_forecast,
)
from .transforms import regularize

#: The input column holding the dollar forecast (USD millions).
VALUE_COL = "prediction_musd"

#: Scale-table columns: one row per (firm, quarter), ``scale`` in USD millions.
SCALE_FIRM_COL = "firm"
SCALE_QUARTER_COL = "quarter"
SCALE_VALUE_COL = "scale"

# -- sanity-check thresholds ------------------------------------------------
# The size proxy is roughly the firm's balance-sheet total, so a statement item
# many times larger than it is rare in USD millions and the rule in USD
# thousands (x1000) or dollars (x1e6). Measured on realized values of the
# canonical build: 0.05-0.2% of cells exceed the ratio limit (at most 3% of any
# one item), against ~40% once the same values are written in thousands; the
# anchor and sign shares are at most 3% and 13%. The limits sit far from both.
UNITS_RATIO_LIMIT = 30.0        # |v| / S above this is "implausibly large"
UNITS_SHARE_LIMIT = 0.20        # ... for this share of all rows, or
UNITS_ITEM_SHARE_LIMIT = 0.50   # ... for this share of one item's rows
#: Total assets are, by construction of the size proxy, of the proxy's order of
#: magnitude. It is the one item whose ratio also flags values that are too
#: SMALL (billions), which no pooled test can tell from a legitimately tiny item.
UNITS_ANCHOR_ITEM = "atq"
#: Items Compustat records as a POSITIVE number for a cash OUTFLOW (the sign
#: column of the LLM prompt glossary, docs/prompts/llm_benchmark_v8_system.txt).
POSITIVE_OUTFLOW_ITEMS = ("capxq", "ivchq", "aqcq", "prstkcq", "dltrq", "dvq")
SIGN_SHARE_LIMIT = 0.50
MIN_ROWS_FOR_A_CHECK = 20

#: Default tolerance of :func:`round_trip_check`, in z units: about four float32
#: steps at the clamp (the truth file is float32, spacing 4.8e-7 near |z| = 6).
#: The conversion follows this package's build operation for operation, so
#: against a build made here the error is zero; a truth file made by another
#: implementation of the same rule (or another libm) can differ in the last
#: float32 bits.
ROUND_TRIP_TOL = 2e-6

_QSPAN = 1 << 15                # calendar-quarter ordinals (year*4+q-1) fit below this


class UsdConversionWarning(UserWarning):
    """A dollar forecast converted without error but looks wrong."""


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
@dataclass
class ConversionReport:
    """Row counts accumulated over every block a :class:`UsdConverter` saw."""

    n_rows: int = 0
    n_converted: int = 0             # finite regularized predictions written
    n_nonfinite_input: int = 0       # dollar forecast was NaN / inf
    n_no_scale: int = 0              # no usable size proxy at (firm, origin)
    n_no_stats: int = 0              # no (k, mu, sigma) for (target, origin quarter)
    n_clipped: int = 0               # |z| reached the clamp
    n_nan_stats: int = 0             # (k, mu, sigma) found, but mu or sigma is NaN
    n_ratio_checked: int = 0         # rows with a finite |v| / S
    n_ratio_large: int = 0           # ... of which |v| / S > UNITS_RATIO_LIMIT
    # target -> [n_ratio_checked, n_ratio_large, n_ratio_small, n_nonzero, n_negative]
    by_target: dict[str, list[int]] = field(default_factory=dict)

    def problems(self) -> dict[str, str]:
        """``{check: message}`` for every sanity check the counts so far fail."""
        out: dict[str, str] = {}
        if self.n_no_scale:
            out["no_scale"] = (
                f"{self.n_no_scale:,} of {self.n_rows:,} forecasts have no usable size "
                "proxy at their (firm, origin) and were written as NaN: the firm-quarter "
                "is not an origin of this build, or `origin` is not the origin quarter")
        if self.n_no_stats:
            out["no_stats"] = (
                f"{self.n_no_stats:,} of {self.n_rows:,} forecasts have no regularization "
                "statistics for their (target, origin quarter) and were written as NaN")
        if self.n_nan_stats:
            out["nan_stats"] = (
                f"{self.n_nan_stats:,} of {self.n_rows:,} forecasts have a NaN mean or "
                "standard deviation in their regularization statistics and were written "
                "as NaN")
        worst = sorted(((v[1] / v[0], t) for t, v in self.by_target.items()
                        if v[0] >= MIN_ROWS_FOR_A_CHECK and v[1] / v[0] > UNITS_ITEM_SHARE_LIMIT),
                       reverse=True)
        pooled = self.n_ratio_large / self.n_ratio_checked if self.n_ratio_checked else 0.0
        if worst or (self.n_ratio_checked >= MIN_ROWS_FOR_A_CHECK
                     and pooled > UNITS_SHARE_LIMIT):
            items = ", ".join(f"{t} {s:.0%}" for s, t in worst[:5])
            out["units_large"] = (
                f"{self.n_ratio_large:,} of {self.n_ratio_checked:,} forecasts "
                f"({pooled:.1%}) are more than {UNITS_RATIO_LIMIT:g}x the firm's size proxy "
                f"at the origin{' (' + items + ')' if items else ''}. The values are "
                "probably not in USD millions (thousands? dollars?), or the scale table "
                "is in other units or belongs to other firm-quarters")
        a = self.by_target.get(UNITS_ANCHOR_ITEM)
        if a and a[0] >= MIN_ROWS_FOR_A_CHECK and a[2] / a[0] > UNITS_ITEM_SHARE_LIMIT:
            out["units_small"] = (
                f"{a[2] / a[0]:.0%} of the {UNITS_ANCHOR_ITEM} forecasts are below "
                f"1/{UNITS_RATIO_LIMIT:g} of the firm's size proxy at the origin; total "
                "assets and the proxy are of the same order. The values are probably not "
                "in USD millions (billions?), or the scale table is in other units")
        flipped = [(v[4] / v[3], t) for t, v in self.by_target.items()
                   if t in POSITIVE_OUTFLOW_ITEMS and v[3] >= MIN_ROWS_FOR_A_CHECK
                   and v[4] / v[3] > SIGN_SHARE_LIMIT]
        if flipped:
            items = ", ".join(f"{t} {s:.0%} negative" for s, t in sorted(flipped, reverse=True))
            out["sign"] = (
                f"{items}. These items are recorded as a POSITIVE number for a cash "
                "outflow (Compustat's convention, which the benchmark keeps); a mostly "
                "negative forecast is probably sign-flipped")
        return out

    def summary(self) -> str:
        lines = [
            f"usd -> submission: {self.n_rows:,} rows, {self.n_converted:,} converted",
            f"  non-finite dollar forecast : {self.n_nonfinite_input:,}",
            f"  no size proxy at origin    : {self.n_no_scale:,}",
            f"  no statistics at origin    : {self.n_no_stats:,}",
            f"  clamped at the |z| bound   : {self.n_clipped:,}",
            f"  |v|/S > {UNITS_RATIO_LIMIT:g}               : {self.n_ratio_large:,} "
            f"of {self.n_ratio_checked:,}",
        ]
        lines += [f"  WARNING: {m}" for m in self.problems().values()]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------
def _firm_keys(values) -> np.ndarray:
    """Join key per firm id: ``'001045'`` and ``'1045'`` are the same firm (as
    in the evaluator), any other id is itself. Canonicalised with the
    evaluator's own :func:`~proforma20q.truth_grid.canon_firm_ids`, so a
    float-like id such as ``'1045.0'`` is the same firm too."""
    from .truth_grid import canon_firm_ids
    s = pd.Series([str(v).strip() for v in values], dtype=object)
    canon = canon_firm_ids(s).astype(object)
    return np.asarray([str(c) for c in canon], dtype=object)


def _quarter_periods(values) -> pd.Series:
    """Calendar quarter (``Period[Q]``) of each value: timestamps, date
    strings and periods of any frequency are all accepted."""
    s = (values.reset_index(drop=True) if isinstance(values, pd.Series)
         else pd.Series(np.asarray(values, dtype=object)))
    if len(s) and s.dtype == object and all(isinstance(x, pd.Period) for x in s):
        s = pd.Series(pd.PeriodIndex(s))        # distinct values of a Period column
    if isinstance(s.dtype, pd.PeriodDtype):
        return s.dt.asfreq("Q")
    return pd.to_datetime(s).dt.to_period("Q")


def _ordinals(periods: pd.Series) -> np.ndarray:
    return (periods.dt.year.to_numpy("int64") * 4 + periods.dt.quarter.to_numpy("int64") - 1)


def _factorize(col: pd.Series, name: str) -> tuple[np.ndarray, np.ndarray]:
    codes, uniques = pd.factorize(col)
    if (codes < 0).any():
        raise SubmissionError(
            f"{name} has {int((codes < 0).sum())} null value(s); key columns must be complete")
    return codes.astype(np.int64), np.asarray(uniques, dtype=object)


class _ScaleTable:
    """(firm, calendar quarter) -> size proxy, as sorted integer keys."""

    def __init__(self, scale: pd.DataFrame):
        ren = {"firm_id": SCALE_FIRM_COL, ORIGIN_COL: SCALE_QUARTER_COL}
        df = scale.rename(columns={a: b for a, b in ren.items()
                                   if a in scale.columns and b not in scale.columns})
        missing = [c for c in (SCALE_FIRM_COL, SCALE_QUARTER_COL, SCALE_VALUE_COL)
                   if c not in df.columns]
        if missing:
            raise ValueError(
                f"the scale table is missing column(s) {missing}; it needs "
                f"`{SCALE_FIRM_COL}`, `{SCALE_QUARTER_COL}` (the quarter the size proxy is "
                f"measured at) and `{SCALE_VALUE_COL}` (USD millions)")
        f_codes, f_vals = _factorize(df[SCALE_FIRM_COL], SCALE_FIRM_COL)
        q_codes, q_vals = _factorize(df[SCALE_QUARTER_COL], SCALE_QUARTER_COL)
        keys = pd.unique(_firm_keys(f_vals))
        self._firms = pd.Index(keys)
        firm_pos = self._firms.get_indexer(_firm_keys(f_vals))
        key = firm_pos[f_codes] * _QSPAN + _ordinals(_quarter_periods(q_vals))[q_codes]
        vals = pd.to_numeric(df[SCALE_VALUE_COL], errors="coerce").to_numpy(float, na_value=np.nan)
        vals = np.where(np.isfinite(vals) & (vals > 0), vals, np.nan)
        order = np.argsort(key, kind="stable")
        self._keys, self._vals = key[order], vals[order]
        dup = int((np.diff(self._keys) == 0).sum())
        if dup:
            raise ValueError(
                f"the scale table has {dup:,} duplicate ({SCALE_FIRM_COL}, "
                f"{SCALE_QUARTER_COL}) row(s); the size proxy must be unique per firm-quarter")

    def __len__(self) -> int:
        return int(self._keys.size)

    def lookup(self, f_codes, f_vals, q_ord) -> np.ndarray:
        """Size proxy per row; NaN where the (firm, quarter) is not in the table."""
        if not len(self):
            return np.full(len(f_codes), np.nan)
        firm_pos = self._firms.get_indexer(_firm_keys(f_vals))[f_codes]
        key = firm_pos * _QSPAN + q_ord
        pos = np.minimum(np.searchsorted(self._keys, key), len(self) - 1)
        hit = (firm_pos >= 0) & (self._keys[pos] == key)
        return np.where(hit, self._vals[pos], np.nan)


# ---------------------------------------------------------------------------
# Build inputs
# ---------------------------------------------------------------------------
def load_origin_scale(processed, tag: str | None = None, *, split: str = "test",
                      feature_set: str | None = None) -> pd.DataFrame:
    """The size proxy of every firm-quarter in a build's tuple view.

    Reads the ``scale`` account of ``tuple_<split>__<suffix>.parquet`` and maps
    the dense firm id back to the gvkey string. Returns ``firm`` (gvkey
    string), ``quarter`` (calendar quarter-end) and ``scale`` (USD millions) --
    the table :class:`UsdConverter` takes as ``scale=``.
    """
    import fastparquet  # noqa: PLC0415

    from .llm.sample import SCALE_ACCOUNT, BuildPaths, load_account_map, q_to_qend

    paths = BuildPaths.resolve(processed, tag, feature_set)
    tuple_path = paths.processed_dir / f"tuple_{split}__{paths.suffix}.parquet"
    missing = [str(p) for p in (tuple_path, paths.account_id_map, paths.firm_id_map)
               if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "build artifact(s) not found: " + ", ".join(missing)
            + " -- the size proxy is read from the tuple view; run `proforma20q build "
            "--which tuple` (or pass --processed/--tag), or pass scale= yourself")
    name_to_id = {n: i for i, n in load_account_map(paths.account_id_map).items()}
    if SCALE_ACCOUNT not in name_to_id:
        raise KeyError(f"scale account {SCALE_ACCOUNT!r} not in {paths.account_id_map}")
    scale_id = name_to_id[SCALE_ACCOUNT]
    parts = []
    pf = fastparquet.ParquetFile(str(tuple_path))
    for rg in pf.iter_row_groups(columns=["firm_id", "account_id", "quarter", "value"]):
        rg = rg[rg["account_id"].to_numpy(np.int64) == scale_id]
        if len(rg):
            parts.append(rg[["firm_id", "quarter", "value"]])
    if not parts:
        raise ValueError(f"{tuple_path} has no rows of the {SCALE_ACCOUNT!r} account")
    sc = pd.concat(parts, ignore_index=True)
    fmap = pd.read_csv(paths.firm_id_map, dtype={"firm_id": str})
    gvkey = dict(zip(fmap["firm_id_int"].astype(int), fmap["firm_id"]))
    firm = sc["firm_id"].astype(int).map(gvkey)
    if firm.isna().any():
        raise ValueError(
            f"{int(firm.isna().sum()):,} tuple row(s) carry a firm id that is not in "
            f"{paths.firm_id_map}; the id map belongs to another build")
    qend = {int(q): q_to_qend(int(q)) for q in pd.unique(sc["quarter"])}
    return pd.DataFrame({
        SCALE_FIRM_COL: firm.to_numpy(),
        SCALE_QUARTER_COL: pd.to_datetime(sc["quarter"].astype(int).map(qend)).to_numpy(),
        SCALE_VALUE_COL: sc["value"].to_numpy(float),
    })


def _load_stats(reg_stats):
    """A :class:`~proforma20q.llm.score.RegStatLookup` from a path, a frame, or
    one passed through. Duplicate (feature, quarter) rows are refused, as the
    build refuses them: the statistics define the target space."""
    from .llm.score import RegStatLookup

    if isinstance(reg_stats, RegStatLookup):
        return reg_stats
    if not isinstance(reg_stats, pd.DataFrame):
        reg_stats = pd.read_parquet(reg_stats, engine=PARQUET_ENGINE)
    missing = [c for c in ("feature", "quarter", "k", "mu", "sigma") if c not in reg_stats.columns]
    if missing:
        raise ValueError(f"regularization statistics are missing column(s) {missing}")
    dup = reg_stats.duplicated(subset=["feature", "quarter"])
    if dup.any():
        raise ValueError(
            f"regularization stats have {int(dup.sum())} duplicate (feature, quarter) "
            "row(s); they define the target space and must be unique")
    return RegStatLookup(reg_stats)


# ---------------------------------------------------------------------------
# Input frame
# ---------------------------------------------------------------------------
def _prepare(forecast: pd.DataFrame, value_col: str, max_horizon: int) -> pd.DataFrame:
    """Check the dollar frame's columns and return it under canonical names."""
    df = forecast
    # `quarter` is deliberately NOT an alias here. In a submission it is read as
    # the origin; in the dollar truth panel (scripts/build_usd_truth.py) it is
    # the REALIZED quarter. Guessing wrong converts every row against the wrong
    # deflator and statistics and still produces a schema-valid file.
    aliases = {a: c for a, c in ALIASES.items()
               if c != ORIGIN_COL and a in df.columns and c not in df.columns}
    if aliases:
        df = df.rename(columns=aliases)
    if ORIGIN_COL not in df.columns:
        hint = ""
        if "quarter" in df.columns:
            hint = (
                " A `quarter` column is present but is ambiguous: a submission reads it "
                "as the origin, while the dollar truth panel uses it for the realized "
                "quarter. Rename it to `origin` if it is the quarter the forecast was "
                "made FROM; if it is the quarter being forecast, the origin is that "
                "quarter minus `horizon` calendar quarters.")
        raise SubmissionError(
            f"a dollar forecast needs an explicit `{ORIGIN_COL}` column (the last quarter "
            f"observed before forecasting).{hint}")
    if value_col not in df.columns:
        hint = (f" A `{PREDICTION_COL}` column is present; the scorer reads that as already "
                f"regularized. If it holds dollars, rename it to `{value_col}`."
                if PREDICTION_COL in df.columns else "")
        raise SubmissionError(
            f"missing the dollar forecast column `{value_col}` (USD millions).{hint}")
    missing = [c for c in (FIRM_COL, TARGET_COL, HORIZON_COL) if c not in df.columns]
    if missing:
        raise SubmissionError(f"missing required column(s): {missing}")
    if SIGMA_COL in df.columns:
        raise SubmissionError(
            f"the dollar frame carries `{SIGMA_COL}`. A standard deviation in dollars is "
            "not one in the regularized space (the transform is non-linear), and one "
            "already in that space does not belong in a dollar frame. Drop it here; for "
            "the probabilistic track convert dollar QUANTILES with this function and "
            "derive sigma from them (docs/dollar-forecasts.md)")

    h = pd.to_numeric(df[HORIZON_COL], errors="coerce")
    if h.isna().any() or (h != h.round()).any() or h.min() < 1 or h.max() > max_horizon:
        raise SubmissionError(
            f"{HORIZON_COL} must be whole numbers in 1..{max_horizon} (calendar quarters "
            "after the origin)")
    if "target_quarter" in df.columns:
        # The one place the origin/horizon reading can be checked against the data.
        gap = (_ordinals(_quarter_periods(df["target_quarter"]))
               - _ordinals(_quarter_periods(df[ORIGIN_COL])))
        bad = int((gap != h.to_numpy("int64")).sum())
        if bad:
            raise SubmissionError(
                f"{bad:,} row(s) have `target_quarter` != `{ORIGIN_COL}` + `{HORIZON_COL}` "
                "calendar quarters. Horizons count calendar quarters from the origin, "
                "not reported rows")
    return df


# ---------------------------------------------------------------------------
# Converter
# ---------------------------------------------------------------------------
class UsdConverter:
    """Converts dollar forecasts to the regularized space of one build.

    Args:
        reg_stats: the build's regularization statistics -- a path to
            ``regularization_stats__<suffix>.parquet``, a frame with columns
            ``feature, quarter, k, mu, sigma``, or a
            :class:`~proforma20q.llm.score.RegStatLookup`.
        scale: the size proxy per firm-quarter -- a frame with columns
            ``firm``, ``quarter`` (the quarter it is measured at) and ``scale``
            (USD millions). :func:`load_origin_scale` reads it from a build.

    Use :meth:`from_build` to take both from a processed directory. The
    converter is cheap to call repeatedly and accumulates :attr:`report` over
    every block, so one instance should convert one submission.
    """

    def __init__(self, reg_stats, scale: pd.DataFrame):
        task = load_task_config()
        self._stats = _load_stats(reg_stats)
        self._scale = _ScaleTable(scale)
        self.max_abs_z = float(task["feature_engineering"]["max_abs_zscore"])
        self.max_horizon = int(task["feature_engineering"]["forecast_horizon"])
        self._targets = set(pf_full_targets())
        self._stat_cache: dict[tuple[str, int], tuple[float, float, float]] = {}
        self._warned: set[str] = set()
        self.report = ConversionReport()

    @classmethod
    def from_build(cls, processed, tag: str | None = None, *, split: str = "test",
                   feature_set: str | None = None) -> "UsdConverter":
        """Statistics and size proxy from a processed build directory (needs
        the tuple view: ``proforma20q build --which tuple``)."""
        from .llm.sample import BuildPaths

        paths = BuildPaths.resolve(processed, tag, feature_set)
        paths.require("reg_stats")
        return cls(paths.reg_stats,
                   load_origin_scale(processed, tag, split=split, feature_set=feature_set))

    # -- one block ---------------------------------------------------------
    def convert(self, forecast: pd.DataFrame, *, value_col: str = VALUE_COL) -> pd.DataFrame:
        """One dollar frame -> one submission-schema frame.

        ``forecast`` has ``firm``, ``target``, ``origin``, ``horizon`` and
        ``value_col`` (USD millions; the LEVEL of the item at origin + horizon).
        Returns ``firm, target, origin, horizon, prediction`` on the input's
        index. A row that cannot be converted keeps its key and gets a NaN
        prediction, counted in :attr:`report`; an unknown target, a missing key
        or a bare ``quarter`` column raises :class:`~proforma20q.schema.SubmissionError`.
        """
        df = _prepare(forecast, value_col, self.max_horizon)
        v = pd.to_numeric(df[value_col], errors="coerce").to_numpy(float, na_value=np.nan)
        v = np.where(np.isfinite(v), v, np.nan)      # an infinite forecast is not +/-6
        t_codes, t_names = _factorize(df[TARGET_COL], TARGET_COL)
        o_codes, o_vals = _factorize(df[ORIGIN_COL], ORIGIN_COL)
        f_codes, f_vals = _factorize(df[FIRM_COL], FIRM_COL)
        t_names = [str(t) for t in t_names]
        unknown = sorted(set(t_names) - self._targets)
        if unknown:
            more = f", ... (+{len(unknown) - 10} more)" if len(unknown) > 10 else ""
            raise SubmissionError(
                f"{TARGET_COL} has {len(unknown)} name(s) not among the {len(self._targets)} "
                f"benchmark targets: {', '.join(unknown[:10])}{more}")

        periods = _quarter_periods(o_vals)
        o_ord = _ordinals(periods)
        scale = self._scale.lookup(f_codes, f_vals, o_ord[o_codes])

        # (k, mu, sigma) once per distinct (target, origin quarter), then by row.
        pair = t_codes * len(o_ord) + o_codes
        upair, inv = np.unique(pair, return_inverse=True)
        stats = np.full((len(upair), 3), np.nan)
        for j, p in enumerate(upair.tolist()):
            t, o = t_names[p // len(o_ord)], p % len(o_ord)
            key = (t, int(o_ord[o]))
            if key not in self._stat_cache:
                # nearest=False: a quarter without statistics has no regularized
                # value in the build either, so it must not borrow a neighbour's.
                got = self._stats.get(t, periods.iloc[o].end_time, nearest=False)
                self._stat_cache[key] = got if got is not None else (np.nan,) * 3
            stats[j] = self._stat_cache[key]
        k, mu, sigma = (stats[inv, i] for i in range(3))

        # eps=0: the build's targets divide by sigma itself (build.py::_normalize).
        z = regularize(v, k, mu, sigma, scale=scale, clip=self.max_abs_z, eps=0.0)
        z = np.where(np.isfinite(z), z, np.nan)
        self._count(v, scale, k, z, t_codes, t_names, mu, sigma)

        out = df[[FIRM_COL, TARGET_COL, ORIGIN_COL, HORIZON_COL]].copy()
        out[PREDICTION_COL] = z
        return out

    def _count(self, v, scale, k, z, t_codes, t_names, mu, sigma) -> None:
        r = self.report
        ok_v = np.isfinite(v)
        r.n_rows += int(v.size)
        r.n_nonfinite_input += int((~ok_v).sum())
        r.n_no_scale += int(np.isnan(scale).sum())
        r.n_no_stats += int(np.isnan(k).sum())
        r.n_nan_stats += int((np.isfinite(k) & (np.isnan(mu) | np.isnan(sigma))).sum())
        fin = np.isfinite(z)
        r.n_converted += int(fin.sum())
        r.n_clipped += int((np.abs(z[fin]) >= self.max_abs_z).sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.abs(v) / scale
        checked = np.isfinite(ratio)
        large = checked & (ratio > UNITS_RATIO_LIMIT)
        small = checked & (ratio < 1.0 / UNITS_RATIO_LIMIT)
        nonzero = ok_v & (v != 0)
        negative = ok_v & (v < 0)
        r.n_ratio_checked += int(checked.sum())
        r.n_ratio_large += int(large.sum())
        n = len(t_names)
        cols = [np.bincount(t_codes, weights=m, minlength=n)
                for m in (checked, large, small, nonzero, negative)]
        for i, t in enumerate(t_names):
            acc = r.by_target.setdefault(t, [0, 0, 0, 0, 0])
            for j, c in enumerate(cols):
                acc[j] += int(c[i])
        for name, msg in r.problems().items():
            if name not in self._warned:
                self._warned.add(name)
                warnings.warn(msg, UsdConversionWarning, stacklevel=3)

    # -- many blocks -------------------------------------------------------
    def convert_blocks(self, blocks: Iterable[pd.DataFrame], *,
                       value_col: str = VALUE_COL) -> Iterator[pd.DataFrame]:
        """Lazily convert an iterable of dollar frames, one block at a time --
        the form :func:`proforma20q.schema.write_forecast_blocks` consumes::

            conv = UsdConverter.from_build("data/processed")
            n = write_forecast_blocks(conv.convert_blocks(my_dollar_blocks()), "fc.parquet")
            print(conv.report.summary())
        """
        for block in blocks:
            yield self.convert(block, value_col=value_col)


def _converter(processed, tag, reg_stats, scale, converter) -> UsdConverter:
    if converter is not None:
        return converter
    if processed is None:
        if reg_stats is None or scale is None:
            raise ValueError(
                "pass the processed build directory, or both reg_stats= (the build's "
                "regularization statistics) and scale= (firm, quarter, scale)")
        return UsdConverter(reg_stats, scale)
    from .llm.sample import BuildPaths

    if reg_stats is None:
        paths = BuildPaths.resolve(processed, tag)
        paths.require("reg_stats")
        reg_stats = paths.reg_stats
    if scale is None:
        scale = load_origin_scale(processed, tag)
    return UsdConverter(reg_stats, scale)


def usd_to_submission(forecast: pd.DataFrame, processed=None, *, tag: str | None = None,
                      reg_stats=None, scale: pd.DataFrame | None = None,
                      value_col: str = VALUE_COL, out=None, converter: UsdConverter | None = None,
                      return_report: bool = False):
    """Convert a long frame of dollar forecasts into a submission-schema frame.

    Args:
        forecast: one row per cell -- ``firm`` (gvkey string), ``target`` (one
            of the 78 items), ``origin`` (the last quarter observed before
            forecasting), ``horizon`` (1..20 CALENDAR quarters after the origin)
            and ``prediction_musd`` (the forecast LEVEL at origin + horizon, in
            USD millions). A bare ``quarter`` column is refused: name the
            origin explicitly.
        processed: the processed build directory (``data/processed``). The
            regularization statistics and the origin-quarter size proxy are
            read from it; the size proxy needs the tuple view.
        tag: dataset tag of that build (default: the canonical one).
        reg_stats, scale: explicit inputs, instead of (or overriding) the
            build's -- see :class:`UsdConverter`.
        value_col: name of the dollar column, if not ``prediction_musd``.
        out: optional path; the result is written there with
            :func:`proforma20q.schema.write_forecast`.
        converter: a ready :class:`UsdConverter` (skips re-reading the build).
        return_report: also return the :class:`ConversionReport`.

    Returns:
        ``firm, target, origin, horizon, prediction`` -- ``prediction`` in the
        regularized space, NaN where the row could not be converted (no size
        proxy at the origin, no statistics, non-finite input). With
        ``return_report=True``, ``(frame, report)``.

    Sanity checks that fail raise a :class:`UsdConversionWarning`; they do not
    stop the conversion. For a forecast too large for one frame use
    :func:`iter_usd_to_submission`.
    """
    conv = _converter(processed, tag, reg_stats, scale, converter)
    result = conv.convert(forecast, value_col=value_col)
    if out is not None:
        write_forecast(result, out)
    return (result, conv.report) if return_report else result


def iter_usd_to_submission(blocks: Iterable[pd.DataFrame], processed=None, *,
                           tag: str | None = None, reg_stats=None,
                           scale: pd.DataFrame | None = None, value_col: str = VALUE_COL,
                           converter: UsdConverter | None = None) -> Iterator[pd.DataFrame]:
    """Block-wise :func:`usd_to_submission`: an iterator of submission-schema
    frames, one per input block, for
    :func:`proforma20q.schema.write_forecast_blocks`. Nothing is read or
    converted until the result is iterated. Pass ``converter=`` to keep the
    :class:`ConversionReport` (``converter.report``)."""
    conv = None
    for block in blocks:
        if conv is None:
            conv = _converter(processed, tag, reg_stats, scale, converter)
        yield conv.convert(block, value_col=value_col)


# ---------------------------------------------------------------------------
# Round-trip self-test
# ---------------------------------------------------------------------------
_TARGET_COL_RE = re.compile(r"(.+)_t(\d+)$")


def round_trip_check(processed, tag: str | None = None, *, targets=None, horizons=None,
                     max_firms: int | None = 500, seed: int = 0,
                     tol: float = ROUND_TRIP_TOL, feature_set: str | None = None) -> dict:
    """Convert a build's REALIZED dollar values and compare with its truth file.

    For the origins of ``tabular_test__<suffix>.parquet`` (all of them, or
    those of ``max_firms`` randomly chosen firms), the realized value of every
    target at origin + h is read from the tuple view in USD millions, converted
    with :class:`UsdConverter`, and compared with the truth file's regularized
    ``{target}_t{h}``. A perfect dollar forecast must reproduce the truth, so a
    pass means the conversion rule -- deflator and statistics at the origin,
    calendar horizons, the clamp -- is the one this build was made with.

    Cells the truth leaves empty (the item is not reported at the origin, or
    not at origin + h) are not compared.

    Returns a dict: ``ok``, ``n_compared``, ``max_abs_err``, ``n_over_tol``,
    ``n_not_reproduced`` (truth finite, conversion NaN), ``n_origins``,
    ``n_firms``, ``n_targets``, ``tol`` and ``worst`` (the largest errors as
    ``(target, horizon, abs_err)``). No firm-level value is returned.
    """
    import fastparquet  # noqa: PLC0415

    from .llm.sample import BuildPaths, load_account_map, read_tuple, ts_to_q

    paths = BuildPaths.resolve(processed, tag, feature_set)
    truth_path = paths.processed_dir / f"tabular_test__{paths.suffix}.parquet"
    if not truth_path.exists():
        raise FileNotFoundError(
            f"build artifact not found: {truth_path} -- run `proforma20q build`")
    conv = UsdConverter.from_build(processed, tag, feature_set=feature_set)

    pf = fastparquet.ParquetFile(str(truth_path))
    cols = list(pf.columns)
    firm_col = "firm_id" if "firm_id" in cols else FIRM_COL
    org_col = "quarter" if "quarter" in cols else ORIGIN_COL
    per_target: dict[str, list[tuple[str, int]]] = {}
    for c in cols:
        m = _TARGET_COL_RE.match(c)
        if m and (targets is None or m.group(1) in set(targets)) \
                and (horizons is None or int(m.group(2)) in set(horizons)):
            per_target.setdefault(m.group(1), []).append((c, int(m.group(2))))
    if not per_target:
        raise ValueError(f"{truth_path} has no target columns for the requested "
                         "targets / horizons")

    keys = pf.to_pandas(columns=[firm_col, org_col])
    firms = pd.unique(keys[firm_col])
    if max_firms is not None and len(firms) > max_firms:
        firms = np.random.default_rng(seed).choice(np.sort(firms.astype(str)),
                                                   size=max_firms, replace=False)
    rows = np.flatnonzero(keys[firm_col].astype(str).isin(set(map(str, firms))).to_numpy())
    keys = keys.iloc[rows].reset_index(drop=True)

    fmap = pd.read_csv(paths.firm_id_map, dtype={"firm_id": str})
    dense = dict(zip(_firm_keys(fmap["firm_id"]), fmap["firm_id_int"].astype(int)))
    firm_int = pd.Series(_firm_keys(keys[firm_col])).map(dense)
    if firm_int.isna().any():
        raise ValueError(f"{int(firm_int.isna().sum()):,} truth row(s) name a firm that is "
                         f"not in {paths.firm_id_map}; the tabular and tuple views differ")
    firm_int = firm_int.to_numpy("int64")
    q0 = np.asarray([ts_to_q(q) for q in pd.unique(keys[org_col])], dtype=np.int64)
    q0 = q0[pd.factorize(keys[org_col])[0]]
    acc_id = {n: i for i, n in load_account_map(paths.account_id_map).items()}

    tup = read_tuple(paths.tuple_test, ["firm_id", "account_id", "quarter", "value"],
                     firm_ids=np.unique(firm_int))
    n_acc = int(max(acc_id.values())) + 1
    tkey = ((tup["firm_id"].to_numpy(np.int64) * n_acc + tup["account_id"].to_numpy(np.int64))
            * _QSPAN + tup["quarter"].to_numpy(np.int64))
    order = np.argsort(tkey, kind="stable")
    tkey, tval = tkey[order], tup["value"].to_numpy(float)[order]
    del tup

    def realized(account: int, q: np.ndarray) -> np.ndarray:
        key = (firm_int * n_acc + account) * _QSPAN + q
        pos = np.minimum(np.searchsorted(tkey, key), max(len(tkey) - 1, 0))
        return np.where(tkey[pos] == key, tval[pos], np.nan) if len(tkey) else \
            np.full(len(key), np.nan)

    n_compared = n_over = n_missing = 0
    max_err = 0.0
    worst: list[tuple[str, int, float]] = []
    firm_vals, origin_vals = keys[firm_col].to_numpy(), keys[org_col].to_numpy()
    with warnings.catch_warnings():
        # Sanity warnings are about a user's forecast; realized values are data.
        warnings.simplefilter("ignore", UsdConversionWarning)
        for t in sorted(per_target):
            if t not in acc_id:
                continue
            pairs = sorted(per_target[t], key=lambda ch: ch[1])
            truth = pf.to_pandas(columns=[c for c, _ in pairs]).iloc[rows]
            for c, h in pairs:
                block = pd.DataFrame({FIRM_COL: firm_vals, TARGET_COL: t, ORIGIN_COL: origin_vals,
                                      HORIZON_COL: h, VALUE_COL: realized(acc_id[t], q0 + h)})
                z = conv.convert(block)[PREDICTION_COL].to_numpy().astype(np.float32)
                want = truth[c].to_numpy(np.float32)
                have = np.isfinite(want)
                n_missing += int((have & ~np.isfinite(z)).sum())
                both = have & np.isfinite(z)
                if not both.any():
                    continue
                err = np.abs(z[both].astype(float) - want[both].astype(float))
                n_compared += int(both.sum())
                n_over += int((err > tol).sum())
                e = float(err.max())
                max_err = max(max_err, e)
                worst.append((t, h, e))
    worst = sorted(worst, key=lambda x: -x[2])[:5]
    return {
        "ok": bool(n_compared > 0 and n_over == 0 and n_missing == 0),
        "n_compared": n_compared, "max_abs_err": max_err, "n_over_tol": n_over,
        "n_not_reproduced": n_missing, "n_origins": int(len(keys)),
        "n_firms": int(len(firms)), "n_targets": len(per_target), "tol": float(tol),
        "worst": worst,
    }


__all__ = [
    "VALUE_COL", "ConversionReport", "UsdConversionWarning", "UsdConverter",
    "iter_usd_to_submission", "load_origin_scale", "round_trip_check", "usd_to_submission",
]
