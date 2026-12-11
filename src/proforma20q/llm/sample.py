"""Draw the LLM evaluation sample from a build's tuple view.

A port of the paper harness's origin enumeration and sampler
(``scripts/llm/llm_tuple_source.py`` and ``origins_fingerprint`` in
``scripts/llm/llm_benchmark.py`` of the companion ``forma-release`` repository). The
design is the paper's:

* **Eligible pool.** Every ``(firm, center quarter)`` in the test window
  ``[2010Q1, 2024Q4)`` at which the ``scale`` account is present, with at least
  ``min_lookback`` (4) quarters of grid history behind it and at least one
  in-file quarter after it. The requested horizon is
  ``min(20, 2024Q4 - center)`` -- bounded by the end of the sample, never by
  the firm's last quarter, so it carries no delisting signal.
* **Var-block sampler.** 133 firms, one block of consecutive eligible origins
  each, block length ``min(20, run remaining)`` from a uniform start with at
  least 4 eligible origins left, block-start years round-robined across the
  test window. Seed ``20260615``.
* **Noise subset.** 200 origins drawn uniformly from the sample (seed + 1),
  the subset the paper re-queried to measure call-to-call dispersion.
* **Fingerprint.** sha256 (first 16 hex) over the sorted
  ``(gvkey, q0_date, max_horizon)`` rows -- order- and dtype-independent.

``present_in_q0`` does not enter the sample: it only scopes which items a
firm's prompt asks for (see :mod:`.prompt`).

Everything here is deterministic in the build's tuple file. Only the
fingerprints below are pinned in this package; the origins themselves are
Compustat-derived and are never distributed -- write them outside the
repository.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CANONICAL_TAG, load_task_config

# ---------------------------------------------------------------------------
# The paper's design constants.
# ---------------------------------------------------------------------------
LLM_ORIGIN_SEED = 20260615       # permanent shared origins seed (model-agnostic)
LLM_N_FIRMS = 133
LLM_MIN_BLOCK = 4
LLM_MAX_BLOCK = 20
LLM_NOISE_N = 200
LLM_NOISE_SEED_OFFSET = 1        # the noise subset is drawn with seed + 1

# The camera-ready LLM sample: this package's recipe run on the canonical
# camera-ready build (tag r14_node_optionD_indfe_val8). NEW in this package --
# it is not the paper's LLM sample (that one was drawn on the paper-submission build;
# see below). A fresh WRDS pull is a different Compustat vintage, so a rebuild can
# fingerprint differently; the check then reports a mismatch rather than
# passing silently.
CAMERA_READY_SAMPLE_FINGERPRINT = "6959e3be8c6674fa"
CAMERA_READY_NOISE_FINGERPRINT = "b90ceafb7fa16058"
CAMERA_READY_SAMPLE_N_ORIGINS = 2081
CAMERA_READY_POOL_N_ORIGINS = 370934     # eligible pool on the canonical camera-ready build
CAMERA_READY_POOL_N_FIRMS = 13299

# The paper's LLM sample (used in the camera-ready LLM column): drawn on the
# paper-submission build, then re-scored on the camera-ready build without
# re-querying (companion repo README, "The LLM column on the camera-ready
# build"). Recorded for
# reference; this package cannot regenerate it from a camera-ready build.
SUBMISSION_SAMPLE_FINGERPRINT = "5715abbe3f9f5c3f"
SUBMISSION_NOISE_FINGERPRINT = "cec4a58adfcda085"

QBASE = "1969Q4"                 # tuple integer-quarter origin (q161 == 2010Q1)
SCALE_ACCOUNT = "scale"


# ---------------------------------------------------------------------------
# Quarter mapping
# ---------------------------------------------------------------------------
_BASE = pd.Period(QBASE, freq="Q")


def q_to_period(q: int) -> pd.Period:
    return _BASE + int(q)


def q_to_qend(q: int) -> pd.Timestamp:
    """Normalized (midnight) quarter-end timestamp for integer quarter ``q``."""
    return (_BASE + int(q)).to_timestamp(how="end").normalize()


def ts_to_q(ts) -> int:
    return (pd.Timestamp(ts).to_period("Q") - _BASE).n


def task_window() -> dict:
    """The tuple-view window parameters, from ``task.yaml``.

    test_start_q / test_end_q: integer quarters of the test split's first and
    last quarter (2010Q1 = 161, 2024Q4 = 220); max_lookback = recent levels +
    YoY changes (12); max_horizon (20); min_lookback (4).
    """
    task = load_task_config()
    fe = task["feature_engineering"]
    start = pd.Period(f"{int(task['splits']['val_end_year']) + 1}Q1", freq="Q")
    end = pd.Period(f"{int(task['universe']['end_year'])}Q4", freq="Q")
    return {
        "test_start_q": (start - _BASE).n,
        "test_end_q": (end - _BASE).n,
        "max_lookback": int(fe["recent_levels"]) + int(fe["yoy_changes"]),
        "max_horizon": int(fe["forecast_horizon"]),
        "min_lookback": int(fe["min_lookback"]),
    }


# ---------------------------------------------------------------------------
# Build artifacts
# ---------------------------------------------------------------------------
def build_suffix(tag: str | None = None, feature_set: str | None = None) -> str:
    fs = feature_set or load_task_config()["benchmark"]["feature_set"]
    return f"{fs}__{tag or CANONICAL_TAG}"


def id_map_path(processed_dir, name: str, suffix: str) -> Path:
    """``{name}__{suffix}.csv`` as ``proforma20q build`` writes it, falling back
    to the unsuffixed ``{name}.csv`` of older (research-pipeline) layouts."""
    processed_dir = Path(processed_dir)
    suffixed = processed_dir / f"{name}__{suffix}.csv"
    plain = processed_dir / f"{name}.csv"
    return plain if (not suffixed.exists() and plain.exists()) else suffixed


@dataclass
class BuildPaths:
    processed_dir: Path
    suffix: str
    tuple_test: Path
    reg_stats: Path
    account_id_map: Path
    firm_id_map: Path
    industry_id_map: Path

    @classmethod
    def resolve(cls, processed_dir, tag: str | None = None,
                feature_set: str | None = None) -> "BuildPaths":
        pdir = Path(processed_dir)
        suffix = build_suffix(tag, feature_set)
        return cls(
            processed_dir=pdir, suffix=suffix,
            tuple_test=pdir / f"tuple_test__{suffix}.parquet",
            reg_stats=pdir / f"regularization_stats__{suffix}.parquet",
            account_id_map=id_map_path(pdir, "account_id_map", suffix),
            firm_id_map=id_map_path(pdir, "firm_id_map", suffix),
            industry_id_map=id_map_path(pdir, "industry_id_map", suffix),
        )

    def require(self, *names: str) -> None:
        missing = [str(getattr(self, n)) for n in names if not getattr(self, n).exists()]
        if missing:
            raise FileNotFoundError(
                "build artifact(s) not found: " + ", ".join(missing)
                + " -- run `proforma20q build --which tuple` (or pass --processed/--tag)")


def load_account_map(path) -> dict[int, str]:
    amap = pd.read_csv(path)
    out = {int(i): str(n) for i, n in zip(amap["account_id"], amap["account_name"])}
    if Path(path).name == "account_id_map.csv":       # the unsuffixed fallback
        check_unsuffixed_account_map(out, path)
    return out


def check_unsuffixed_account_map(amap: dict[int, str], path) -> None:
    """An unsuffixed ``account_id_map.csv`` (research layout) can be shared
    across feature sets -- the camera-ready build's holds 82 accounts, a superset of pf_full's.
    Its ids are what the tuple file is keyed by, so it is the right map to
    use; but every account of the shipped pf_full reference map must be in it,
    or the map belongs to some other build."""
    from ..config import REFERENCE_DIR
    refs = sorted(REFERENCE_DIR.glob("account_id_map__pf_full__*.csv"))
    if not refs:
        return
    want = set(pd.read_csv(refs[0])["account_name"].astype(str))
    missing = sorted(want - set(amap.values()))
    if missing:
        raise ValueError(
            f"{path}: this unsuffixed account map lacks {len(missing)} pf_full account(s) of the "
            f"shipped reference map {refs[0].name} (e.g. {missing[:5]}); it does not belong to "
            "a pf_full build. Point --processed/--tag at the build's own maps.")


def load_firm_map(path) -> dict[int, int]:
    """firm_id_int (the dense id the tuples are keyed by) -> integer gvkey."""
    fmap = pd.read_csv(path, dtype={"firm_id": str})
    return {int(i): int(g) for g, i in zip(fmap["firm_id"], fmap["firm_id_int"])}


def read_tuple(path, columns: list[str], firm_ids=None) -> pd.DataFrame:
    """Read the tuple parquet (fastparquet, row-group streamed), optionally
    keeping only the rows of ``firm_ids`` (dense ``firm_id_int`` values) so a
    prompt build for ~133 firms never holds the whole file."""
    import fastparquet

    pf = fastparquet.ParquetFile(str(path))
    cols = [c for c in columns if c in pf.columns]
    keep = None if firm_ids is None else np.asarray(sorted(set(int(f) for f in firm_ids)),
                                                    dtype=np.int64)
    parts = []
    for rg in pf.iter_row_groups(columns=cols):
        if keep is not None:
            rg = rg[np.isin(rg["firm_id"].to_numpy(np.int64), keep)]
            if rg.empty:
                continue
        parts.append(rg)
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols})
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Origin pool (port of TupleSource.build_origin_pool, vectorized)
# ---------------------------------------------------------------------------
def build_origin_pool(tup: pd.DataFrame, scale_id: int, *, firm_map: dict[int, int] | None,
                      test_start_q: int, test_end_q: int, max_horizon: int,
                      min_lookback: int) -> pd.DataFrame:
    """Eligible ``(firm_id=gvkey, center_q, max_horizon)`` origins.

    ``center_q`` is eligible iff ``test_start_q <= center_q < test_end_q``, the
    scale account is present at ``center_q``, ``center_q >= firm_min_q +
    min_lookback - 1`` and ``firm_max_q > center_q``; ``max_horizon =
    min(max_horizon, test_end_q - center_q)``. ``firm_min_q`` / ``firm_max_q``
    run over every tuple row of the firm, any account. Identical to the
    harness's per-firm loop (which this replaces for speed).
    """
    fid = tup["firm_id"].to_numpy(np.int64)
    q = tup["quarter"].to_numpy(np.int64)
    acc = tup["account_id"].to_numpy(np.int64)
    bounds = pd.DataFrame({"firm_id": fid, "q": q}).groupby("firm_id")["q"].agg(["min", "max"])
    sel = acc == int(scale_id)
    sc = pd.DataFrame({"firm_id": fid[sel], "center_q": q[sel]})
    sc = sc.join(bounds, on="firm_id")
    lo = np.maximum(test_start_q, sc["min"].to_numpy() + min_lookback - 1)
    c = sc["center_q"].to_numpy()
    ok = (c >= lo) & (c < test_end_q) & (sc["max"].to_numpy() > c)
    sc = sc.loc[ok, ["firm_id", "center_q"]].copy()
    sc["max_horizon"] = np.minimum(max_horizon, test_end_q - sc["center_q"].to_numpy()).astype(int)
    if firm_map is not None:
        # The harness's gvkey_of() falls back to the dense id when unmapped.
        sc["firm_id"] = [firm_map.get(int(f), int(f)) for f in sc["firm_id"]]
    sc["firm_id"] = sc["firm_id"].astype(np.int64)
    sc["center_q"] = sc["center_q"].astype(np.int64)
    return sc.sort_values(["firm_id", "center_q"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Var-block sampler and noise subset (verbatim ports)
# ---------------------------------------------------------------------------
def _runs_for_firm(centers: list[int]) -> list[list[int]]:
    """Split a firm's sorted eligible centers into consecutive-quarter runs."""
    runs: list[list[int]] = []
    run: list[int] = []
    for q in centers:
        if run and q == run[-1] + 1:
            run.append(q)
        else:
            if run:
                runs.append(run)
            run = [q]
    if run:
        runs.append(run)
    return runs


def variable_block_sample_origins(pool: pd.DataFrame, n_firms: int, seed: int, *,
                                  min_block: int = LLM_MIN_BLOCK,
                                  max_block: int = LLM_MAX_BLOCK,
                                  calendar_balance: bool = True) -> pd.DataFrame:
    """One variable-length block of consecutive origins per sampled firm.

    For each chosen firm: one of its consecutive-eligible runs, then a start
    with >= ``min_block`` eligible centers remaining (uniform among valid
    starts); the block runs to the end of the run, capped at ``max_block``.
    ``calendar_balance`` round-robins firms over block-start years.
    Deterministic in ``(pool, n_firms, seed, min_block, max_block,
    calendar_balance)``. Returns ``[firm_id, center_q, max_horizon]``.
    """
    pool = pool.sort_values(["firm_id", "center_q"]).reset_index(drop=True)
    mh = {(int(r.firm_id), int(r.center_q)): int(r.max_horizon)
          for r in pool.itertuples(index=False)}

    cand_by_firm: dict[int, list[tuple[int, int, int]]] = {}
    for fid, g in pool.groupby("firm_id", sort=True):
        centers = g["center_q"].tolist()
        entries: list[tuple[int, int, int]] = []
        for run in _runs_for_firm(centers):
            L = len(run)
            if L < min_block:
                continue
            for i in range(0, L - min_block + 1):
                start = run[i]
                block_len = min(max_block, L - i)
                start_year = q_to_period(start).year
                entries.append((start, block_len, start_year))
        if entries:
            cand_by_firm[int(fid)] = entries

    eligible_firms = sorted(cand_by_firm.keys())
    if not eligible_firms:
        raise ValueError(f"No firm has a run of >= {min_block} consecutive eligible origins.")

    rng = np.random.RandomState(seed)
    n_target = min(n_firms, len(eligible_firms))
    chosen: list[tuple[int, int, int]] = []

    if not calendar_balance:
        firms = rng.choice(eligible_firms, size=n_target, replace=False)
        for fid in sorted(int(f) for f in firms):
            entries = cand_by_firm[fid]
            start, block_len, _ = entries[rng.randint(len(entries))]
            chosen.append((fid, start, block_len))
    else:
        firms_by_year: dict[int, set[int]] = {}
        for fid, entries in cand_by_firm.items():
            for (_s, _bl, yr) in entries:
                firms_by_year.setdefault(yr, set()).add(fid)
        firms_by_year_sorted = {yr: sorted(fids) for yr, fids in firms_by_year.items()}
        years = sorted(firms_by_year_sorted.keys())
        used: set[int] = set()
        yi = 0
        guard = 0
        max_guard = len(years) * (n_target + 5) + 10
        while len(chosen) < n_target and guard < max_guard:
            guard += 1
            yr = years[yi % len(years)]
            yi += 1
            avail = [f for f in firms_by_year_sorted[yr] if f not in used]
            if not avail:
                continue
            fid = int(avail[rng.randint(len(avail))])
            used.add(fid)
            year_entries = [e for e in cand_by_firm[fid] if e[2] == yr]
            start, block_len, _ = year_entries[rng.randint(len(year_entries))]
            chosen.append((fid, start, block_len))
        if len(chosen) < n_target:
            remaining = [f for f in eligible_firms if f not in used]
            rng.shuffle(remaining)
            for fid in remaining[: n_target - len(chosen)]:
                entries = cand_by_firm[fid]
                start, block_len, _ = entries[rng.randint(len(entries))]
                chosen.append((int(fid), start, block_len))

    chosen.sort()
    rows = []
    for fid, start, block_len in chosen:
        for c in range(start, start + block_len):
            rows.append((fid, c, mh[(fid, c)]))
    return pd.DataFrame(rows, columns=["firm_id", "center_q", "max_horizon"])


def select_noise_subset(sample: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """``n`` origins uniformly at random (no stratification), in sample order."""
    sample = sample.reset_index(drop=True)
    if len(sample) <= n:
        return sample.copy()
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(sample), size=n, replace=False)
    return sample.iloc[sorted(idx.tolist())].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Fingerprint + file form
# ---------------------------------------------------------------------------
SAMPLE_COLUMNS = ["gvkey", "q0_date", "max_horizon"]


def origins_fingerprint(sample: pd.DataFrame) -> str:
    """sha256 (first 16 hex) over the sorted ``(gvkey, q0_date, max_horizon)``
    rows -- the harness's ``origins_fingerprint``, byte for byte."""
    df = sample[SAMPLE_COLUMNS].copy()
    df["gvkey"] = df["gvkey"].astype(str).str.zfill(6)
    df["q0_date"] = pd.to_datetime(df["q0_date"]).dt.strftime("%Y-%m-%d")
    df["max_horizon"] = df["max_horizon"].astype(int).astype(str)
    rows = df.sort_values(SAMPLE_COLUMNS).itertuples(index=False, name=None)
    text = "\n".join("\t".join(r) for r in rows)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def to_sample_frame(vb: pd.DataFrame) -> pd.DataFrame:
    """``[firm_id, center_q, max_horizon]`` -> the file form
    ``[gvkey (6-char str), q0_date (quarter-end), max_horizon]``."""
    return pd.DataFrame({
        "gvkey": vb["firm_id"].astype(np.int64).astype(str).str.zfill(6),
        "q0_date": [q_to_qend(c) for c in vb["center_q"]],
        "max_horizon": vb["max_horizon"].astype(int).to_numpy(),
    })


def read_sample(path) -> pd.DataFrame:
    """Read a sample CSV (``gvkey, q0_date, max_horizon``; the harness's
    origins-file format is accepted as-is)."""
    df = pd.read_csv(path, dtype={"gvkey": str}, parse_dates=["q0_date"])
    missing = [c for c in SAMPLE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing}; expected {SAMPLE_COLUMNS}")
    df["gvkey"] = df["gvkey"].astype(str).str.zfill(6)
    df["max_horizon"] = df["max_horizon"].astype(int)
    return df[SAMPLE_COLUMNS]


def write_sample(df: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df[SAMPLE_COLUMNS].copy()
    out["q0_date"] = pd.to_datetime(out["q0_date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False)
    return path


def check_fingerprint(got: str, expect: str | None) -> bool:
    """True when ``expect`` is None or ``got`` starts with it (>= 8 hex chars)."""
    if expect is None:
        return True
    want = expect.strip().lower()
    if len(want) < 8:
        raise ValueError("an expected fingerprint must be at least 8 hex characters")
    return got.startswith(want)


# ---------------------------------------------------------------------------
# One-call API
# ---------------------------------------------------------------------------
@dataclass
class LLMSample:
    sample: pd.DataFrame
    noise: pd.DataFrame
    fingerprint: str
    noise_fingerprint: str
    pool_n_origins: int
    pool_n_firms: int
    params: dict = field(default_factory=dict)

    @property
    def matches_camera_ready(self) -> bool:
        return self.fingerprint == CAMERA_READY_SAMPLE_FINGERPRINT


def draw_llm_sample(processed_dir, tag: str | None = None, *, feature_set: str | None = None,
                    n_firms: int = LLM_N_FIRMS, seed: int = LLM_ORIGIN_SEED,
                    min_block: int = LLM_MIN_BLOCK, max_block: int = LLM_MAX_BLOCK,
                    noise_n: int = LLM_NOISE_N, tuple_frame: pd.DataFrame | None = None,
                    ) -> LLMSample:
    """Draw the LLM evaluation sample (and its noise subset) from a build.

    Reads ``tuple_test__{suffix}.parquet`` and the account / firm id maps from
    ``processed_dir``. ``tuple_frame`` (columns ``firm_id, account_id,
    quarter``) bypasses the parquet read -- for tests.
    """
    paths = BuildPaths.resolve(processed_dir, tag, feature_set)
    paths.require("account_id_map", "firm_id_map")
    accounts = load_account_map(paths.account_id_map)
    name_to_id = {n: i for i, n in accounts.items()}
    if SCALE_ACCOUNT not in name_to_id:
        raise KeyError(f"scale account {SCALE_ACCOUNT!r} not in {paths.account_id_map}")
    firm_map = load_firm_map(paths.firm_id_map)
    if tuple_frame is None:
        paths.require("tuple_test")
        tuple_frame = read_tuple(paths.tuple_test, ["firm_id", "account_id", "quarter"])
    w = task_window()
    pool = build_origin_pool(tuple_frame, name_to_id[SCALE_ACCOUNT], firm_map=firm_map,
                             test_start_q=w["test_start_q"], test_end_q=w["test_end_q"],
                             max_horizon=w["max_horizon"], min_lookback=w["min_lookback"])
    vb = variable_block_sample_origins(pool, n_firms, seed, min_block=min_block,
                                       max_block=max_block, calendar_balance=True)
    sample = to_sample_frame(vb)
    noise = select_noise_subset(sample, noise_n, seed + LLM_NOISE_SEED_OFFSET)
    return LLMSample(
        sample=sample, noise=noise,
        fingerprint=origins_fingerprint(sample),
        noise_fingerprint=origins_fingerprint(noise),
        pool_n_origins=int(len(pool)), pool_n_firms=int(pool["firm_id"].nunique()),
        params={"n_firms": n_firms, "seed": seed, "min_block": min_block,
                "max_block": max_block, "noise_n": noise_n,
                "noise_seed": seed + LLM_NOISE_SEED_OFFSET, "suffix": paths.suffix, **w},
    )
