"""WRDS download for the ProForma-20Q raw panel.

Faithful port of the Forma research repo's ``data_collection/data_download.py``.
Produces ``compustat_fundq.parquet`` -- Compustat Fundamentals Quarterly
(``comp.fundq``) with SIC/NAICS industry codes from ``comp.co_industry``,
financial firms (SIC 6000-6999) excluded.

There is no CRSP dependency. Before the camera-ready build the panel was also
merged with the CRSP-Compustat link table and linked firms were trimmed to their
link windows; ``compustat_with_permno.parquet`` was the file name of that
variant, and ``build`` refuses it. The camera-ready build drops that trim: it
removed ~15% of the pull for reasons unrelated to Compustat data quality, and
nothing downstream read the CRSP columns.

NOTHING here is distributed with the benchmark: WRDS/Compustat credentials and
license are the user's responsibility (see docs/data-and-licensing.md). The ``wrds`` client is an
optional dependency, imported lazily so the package installs without it.

Vintage caveat: Compustat is revised. A fresh pull today will not be
bit-identical to the canonical snapshot. Record the download date, keep this
query pinned, and use ``proforma20q build --report-drift`` to quantify any
divergence from the published checksums instead of hard-failing.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .build import required_raw_columns
from .config import load_task_config

# Column names are interpolated into the SELECT, so they must be plain SQL
# identifiers. The list is config-derived, which makes a typo in
# feature_sets.yaml -- not an attacker -- the realistic way something else
# arrives here; either way it must not become part of the query.
_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]*\Z")

# Canonical Compustat query filters (configs/task.yaml -> universe).
_COMPUSTAT_FILTERS = {"indfmt": "INDL", "datafmt": "STD", "consol": "C", "popsrc": "D"}

# The raw panel's file name. The pre-camera-ready name belongs to the CRSP-link-trimmed
# panel; `build` refuses that panel (it carries `permno`), so the two can never
# be mistaken for one another.
RAW_PANEL_NAME = "compustat_fundq.parquet"
LEGACY_RAW_PANEL_NAME = "compustat_with_permno.parquet"

# Postgres declared type -> the dtype a fully-populated column would arrive as.
_PG_NUMERIC = ("double precision", "real", "numeric", "decimal",
               "integer", "bigint", "smallint")
_PG_DATE = ("date", "timestamp without time zone", "timestamp with time zone")


def fundq_projection(feature_set: str | None = None) -> list[str]:
    """The ``comp.fundq`` columns the benchmark consumes (82 of the table's 648).

    ``SELECT f.*`` over 1970-2024 needs ~100 GB peak and cannot complete; the
    projection is ~7.9x smaller. Older rows cost ~3.5x more per row than recent
    ones (early columns are mostly NULL and come back as ``object``), so a job
    sized from a recent slice badly understates the full pull.
    """
    return required_raw_columns(feature_set, include_attached=False,
                                prefer_ytd_source=True)


class WrdsSingleAttemptError(RuntimeError):
    """The installed ``wrds`` cannot be driven with exactly one attempt."""


def _pinned_wrds_version() -> str:
    """The ``wrds`` version pinned in ``requirements-lock.txt`` ('unknown' if absent)."""
    import re  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    for base in Path(__file__).resolve().parents:
        lock = base / "requirements-lock.txt"
        if lock.is_file():
            m = re.search(r"^wrds==([^\s#]+)", lock.read_text(encoding="utf-8"), re.M)
            return m.group(1) if m else "unknown"
    return "unknown"


def _connect_once(wrds_username: str):
    """Open a WRDS connection with **exactly one** authentication attempt.

    ``wrds.Connection(...)`` autoconnects, and ``Connection.connect()`` retries:
    if the first attempt fails it prompts for a username/password and connects a
    second time. A second attempt means a second Duo push, and repeated attempts
    without a Duo response deactivate the account -- the one failure mode this
    package must never cause. So construct with ``autoconnect=False`` and drive
    the client's single-attempt path directly.
    """
    try:
        import wrds  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "the 'wrds' package is required for downloading. Install with "
            "`pip install -e '.[wrds]'` (run from the repository root) and "
            "configure ~/.pgpass.") from e

    db = wrds.Connection(wrds_username=wrds_username, autoconnect=False)
    single = getattr(db, "_Connection__make_sa_engine_conn", None)
    if single is None:
        # No fallback to ``db.connect()``: it prompts and connects a second time,
        # the failure this function exists to prevent. Nothing has connected yet.
        found = getattr(wrds, "__version__", "unknown")
        raise WrdsSingleAttemptError(
            f"the installed 'wrds' version ({found}) does not expose the "
            f"single-attempt connection path, and this package refuses to connect "
            f"without it: the fallback can prompt and connect a second time, and "
            f"repeated attempts without a Duo response get the WRDS account "
            f"deactivated. No connection was made. The version pinned in "
            f"requirements-lock.txt ({_pinned_wrds_version()}) has it. Install "
            f"from the lockfile (`pip install -r requirements-lock.txt`, run from "
            f"the repository root) and retry.")
    print(f"Connecting to WRDS as {wrds_username} (single attempt; if this fails, "
          f"stop and check your credentials -- do NOT re-run in a loop)...")
    single(raise_err=True)
    return db


def _declared_dtypes(db, table: str = "fundq", schema: str = "comp") -> dict[str, str]:
    """Column -> Postgres declared type for a WRDS table ({} if unavailable)."""
    try:
        decl = db.raw_sql(
            "SELECT column_name, data_type FROM information_schema.columns "
            f"WHERE table_schema = '{schema}' AND table_name = '{table}'")
    except Exception as e:  # noqa: BLE001 - purely advisory
        print(f"  (could not read {schema}.{table} column declarations: {e})")
        return {}
    return dict(zip(decl["column_name"].astype(str), decl["data_type"].astype(str)))


def _check_identifiers(names) -> list[str]:
    bad = [c for c in names if not _IDENTIFIER.match(str(c))]
    if bad:
        raise ValueError(
            f"refusing to build a query from non-identifier column name(s): {bad}. "
            "Check the feature-set / YTD config.")
    return list(names)


def _plain_str(s: pd.Series) -> pd.Series:
    """Normalize a key column to plain ``object`` strings.

    ``wrds.raw_sql`` returns ``string[python]`` / ``Float64`` (nullable) dtypes,
    while a chunk round-tripped through parquet comes back as ``object``. Merging
    a resumed panel against a freshly-pulled table then dies with
    ``MergeError: incompatible merge keys``. Normalizing both sides is the
    difference between resume working and resume costing another Duo prompt.
    """
    return s.astype(str).astype(object)


def coerce_declared_dtypes(df: pd.DataFrame, declared: dict[str, str]) -> pd.DataFrame:
    """Cast columns to the dtype their Postgres declaration implies.

    **The chunking trap.** A column that is entirely NULL for one year comes back
    as ``object``; concatenating that chunk with years where the same column is
    numeric produces an ``object`` column, and a later ``astype(str)`` or parquet
    round-trip silently stringifies genuinely numeric data (this bit the audit on
    ``oancfy``, a required YTD source). Take dtypes from the *declarations*, not
    from the chunks -- per chunk, before the concat.
    """
    if not declared:
        return df
    lost: dict[str, int] = {}
    for col in df.columns:
        pg = declared.get(col, "").lower()
        if pg in _PG_NUMERIC and df[col].dtype != np.float64:
            before = df[col].notna().sum()
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        elif pg in _PG_DATE and not pd.api.types.is_datetime64_any_dtype(df[col]):
            before = df[col].notna().sum()
            df[col] = pd.to_datetime(df[col], errors="coerce")
        else:
            continue
        dropped = int(before - df[col].notna().sum())
        if dropped:
            lost[col] = dropped
    if lost:
        # `errors="coerce"` turns anything unparseable into NaN. Postgres should
        # never hand back such a value, so a non-zero count means the input was
        # not what its declaration says -- report it rather than absorb it.
        print(f"  WARNING: coercion nulled values that were present: {lost}")
    return df


def _fallback_numeric_coercion(chunks: list[pd.DataFrame]) -> None:
    """Dtype repair for when the Postgres declarations are unavailable.

    Same trap, weaker evidence: a column that is numeric in ANY chunk is numeric,
    so an all-NULL year that arrived as ``object`` gets coerced instead of
    poisoning the concatenated column. In place, before the concat.
    """
    numeric: set[str] = set()
    for part in chunks:
        numeric |= {c for c in part.columns
                    if pd.api.types.is_numeric_dtype(part[c])}
    for part in chunks:
        for col in numeric:
            if col in part.columns and not pd.api.types.is_numeric_dtype(part[col]):
                part[col] = pd.to_numeric(part[col], errors="coerce")


def _year_chunks(start_year: int, end_year: int, chunk_years: int):
    if chunk_years < 1:
        # `hi = y + chunk_years - 1 < y` makes `y = hi + 1` go backwards and the
        # loop never terminates -- after authenticating.
        raise ValueError(f"chunk_years must be >= 1, got {chunk_years}")
    if start_year > end_year:
        raise ValueError(f"start_year {start_year} is after end_year {end_year}")
    y = start_year
    while y <= end_year:
        hi = min(y + chunk_years - 1, end_year)
        yield y, hi
        y = hi + 1


def _chunk_cache_name(lo: int, hi: int, wanted, filters: dict) -> str:
    """Cache filename keyed on the projection as well as the years.

    A chunk pulled under a different projection (or ``--all-columns``) is not
    interchangeable with this one: reusing it by year alone silently unions two
    schemas, leaving a column populated for some years and NaN for others.
    """
    sig = json.dumps({"cols": sorted(map(str, wanted)), "filters": filters},
                     sort_keys=True)
    return f"fundq_{lo}_{hi}__{hashlib.md5(sig.encode()).hexdigest()[:8]}.parquet"


def download(
    wrds_username: str,
    out_dir="data/raw",
    *,
    start_year: int | None = None,
    end_year: int | None = None,
    intermediate_dir="data",
    connection=None,
    chunk_years: int | None = 1,
    columns: list[str] | None = None,
) -> Path:
    """Download the raw Compustat panel (``comp.fundq`` + SIC/NAICS) from WRDS.

    Args:
        wrds_username: WRDS username. The password is read from ``~/.pgpass`` (or
            ``%APPDATA%\\postgresql\\pgpass.conf`` on Windows), never passed here.
            WRDS also enforces Duo 2FA, and repeated authentication attempts
            without a Duo response **deactivate the account**. This function
            makes exactly one connection attempt and never retries: the ``wrds``
            client's own ``Connection.connect()`` falls back to prompting for
            credentials and connecting a *second* time, which is precisely the
            hazard, so the single-attempt entry point is used instead. If it
            fails, stop and ask a human -- do not re-run in a loop.
        out_dir: directory for the final ``compustat_fundq.parquet``.
        start_year / end_year: calendar download window (defaults from
            ``task.yaml``: 1970-2024).
        intermediate_dir: directory for intermediate pulls. Per-chunk fundq
            parquets land in ``<intermediate_dir>/raw_chunks/`` and are reused on
            a re-run, so an interrupted pull resumes instead of restarting.
        connection: an already-open ``wrds.Connection`` (mainly for testing); if
            None one is opened and closed here. One connection is opened per
            call and reused for every chunk.
        chunk_years: pull ``comp.fundq`` in windows of this many calendar years
            (default 1). Chunking yields the same row *set* as the one-shot pull
            -- ``co_industry`` is fetched in full either way and every
            downstream step runs on the concatenated panel -- and
            it makes an interrupted pull resumable, which matters for a ~1 hour
            job behind a 2FA prompt. It does NOT reduce peak memory: the chunks
            are concatenated in memory, so the peak is ~2x the assembled panel
            (the 7.9x saving comes from the column projection, not from
            chunking). Pass ``None`` or 0 for a single query.
        columns: explicit ``comp.fundq`` projection; defaults to
            :func:`fundq_projection` (the 82 columns the benchmark consumes).
            Pass ``["*"]`` for the old ``SELECT f.*`` behaviour (~100 GB peak
            over 1970-2024 -- it does not complete on an ordinary machine).

    Returns:
        Path to the written ``compustat_fundq.parquet``.
    """
    task = load_task_config()
    uni = task["universe"]
    start_year = start_year or uni["start_year"]
    end_year = end_year or uni["end_year"]
    start_date, end_date = f"{start_year}-01-01", f"{end_year}-12-31"

    # Everything that can be checked without the database is checked before the
    # database is touched: a bad argument must not cost a Duo prompt.
    if start_year > end_year:
        raise ValueError(f"start_year {start_year} is after end_year {end_year}")
    wanted = list(columns) if columns else fundq_projection(
        task["benchmark"]["feature_set"])
    if wanted != ["*"]:
        _check_identifiers(wanted)
    windows = list(_year_chunks(start_year, end_year, chunk_years)) \
        if chunk_years else [(start_year, end_year)]

    out_dir = Path(out_dir)
    intermediate_dir = Path(intermediate_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir = intermediate_dir / "raw_chunks"

    db = connection
    close_db = False
    if db is None:
        db = _connect_once(wrds_username)
        close_db = True

    try:
        f = _COMPUSTAT_FILTERS
        # -- Compustat quarterly fundamentals --
        declared = _declared_dtypes(db)
        if not declared:
            print("  WARNING: comp.fundq column declarations unavailable, so chunk "
                  "dtypes cannot be taken from them. Falling back to cross-chunk "
                  "inference; verify numeric columns in the written panel.")
        if declared and wanted != ["*"]:
            missing = [c for c in wanted if c not in declared]
            if missing:
                # Dropping a projected column silently deletes a benchmark
                # feature: `{base}q` items exist only via their `{base}y` source,
                # so a missing source removes the item from the feature set and
                # changes the artifacts' shape. That is a config/schema bug.
                raise KeyError(
                    f"{len(missing)} projected column(s) absent from comp.fundq: "
                    f"{', '.join(missing)}. Fix the feature-set config, or pass "
                    "an explicit `columns=` list if this is intentional.")
        proj = "f.*" if wanted == ["*"] else ", ".join(f"f.{c}" for c in wanted)
        print(f"Downloading Compustat quarterly ({start_date}..{end_date}); "
              f"{'all' if wanted == ['*'] else len(wanted)} columns"
              + (f", {chunk_years}-year chunks" if chunk_years else ""))

        chunks = []
        for lo, hi in windows:
            cache = chunk_dir / _chunk_cache_name(lo, hi, wanted, f)
            if cache.exists():
                cached = pd.read_parquet(cache, engine="fastparquet")
                age = pd.Timestamp.fromtimestamp(cache.stat().st_mtime)
                print(f"  {lo}-{hi}: reusing {cache.name} "
                      f"(pulled {age:%Y-%m-%d}, {len(cached):,} rows)")
                chunks.append(cached)
                continue
            # ORDER BY is not cosmetic. Postgres row order is unspecified without
            # it, and the input order decides which of a duplicate firm-quarter
            # pair survives `convert_ytd_to_quarterly`'s de-duplication (pandas
            # multi-column sort_values is a stable lexsort, so ties keep input
            # order). Pinning it here is what makes that outcome reproducible --
            # run to run, and between a chunked and a one-shot pull. It also
            # makes cached chunks byte-comparable.
            part = db.raw_sql(f"""
                SELECT {proj}
                FROM comp.fundq AS f
                WHERE f.datadate BETWEEN '{lo}-01-01' AND '{hi}-12-31'
                  AND f.indfmt = '{f['indfmt']}'
                  AND f.datafmt = '{f['datafmt']}'
                  AND f.consol  = '{f['consol']}'
                  AND f.popsrc  = '{f['popsrc']}'
                ORDER BY f.gvkey, f.datadate
            """)
            # Per chunk, BEFORE the concat: a column that is all-NULL in one year
            # arrives as `object` and would poison the concatenated column.
            part = coerce_declared_dtypes(part, declared)
            if len(windows) > 1:
                chunk_dir.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(".parquet.tmp")
                part.to_parquet(tmp, index=False, engine="fastparquet")
                tmp.replace(cache)
            print(f"  {lo}-{hi}: {len(part):,} rows")
            chunks.append(part)
        if not declared:
            _fallback_numeric_coercion(chunks)
        if not any(len(c.columns) for c in chunks):
            raise ValueError(
                f"comp.fundq returned no columns for {start_date}..{end_date} "
                "-- check the year range and the query filters")
        compustat_df = chunks[0] if len(chunks) == 1 else \
            pd.concat(chunks, ignore_index=True)
        del chunks
        # A cached chunk round-trips through parquet, so re-assert the declared
        # dtypes on the assembled panel too.
        compustat_df = coerce_declared_dtypes(compustat_df, declared)
        print(f"Compustat quarterly: {len(compustat_df):,} rows x "
              f"{compustat_df.shape[1]} columns")

        # -- Industry codes (SIC/NAICS), as-of backward merge on datadate --
        print("Downloading industry (SIC/NAICS) codes...")
        naics_sic_df = db.raw_sql(f"""
            SELECT datadate, gvkey, sich, naicsh
            FROM comp.co_industry
            WHERE consol = '{f['consol']}' AND popsrc = '{f['popsrc']}'
        """)
        compustat_df["datadate"] = pd.to_datetime(compustat_df["datadate"])
        naics_sic_df["datadate"] = pd.to_datetime(naics_sic_df["datadate"])
        # `raw_sql` hands back nullable `string[python]` keys; a chunk read back
        # from the cache hands back `object`. Mismatched join-key dtypes make
        # merge_asof raise, so a resumed pull would die here -- after the auth
        # and after re-pulling every uncached year.
        compustat_df["gvkey"] = _plain_str(compustat_df["gvkey"])
        naics_sic_df["gvkey"] = _plain_str(naics_sic_df["gvkey"])
        # Stable sort: the tie order of same-datadate rows differs between a
        # chunked and a one-shot pull, and it decides which of a duplicate
        # firm-quarter pair survives `convert_ytd_to_quarterly`'s de-duplication
        # (the 2-row difference measured in the audit's F26).
        compustat_df = pd.merge_asof(
            compustat_df.sort_values(["datadate"], kind="stable"),
            naics_sic_df.sort_values(["datadate"], kind="stable"),
            by="gvkey", on="datadate", direction="backward",
        )

        # -- Financial-sector exclusion (SIC 6000-6999) --
        for rng in uni["sector_exclusions"]["sic_ranges"]:
            keep = compustat_df["sich"].isna() | ~compustat_df["sich"].between(rng["start"], rng["end"])
            n0 = len(compustat_df)
            compustat_df = compustat_df[keep]
            print(f"Sector filter SIC [{rng['start']},{rng['end']}]: {n0} -> {len(compustat_df)}")
    finally:
        if close_db:
            db.close()

    out_path = out_dir / RAW_PANEL_NAME
    compustat_df.to_parquet(out_path, index=False, engine="fastparquet")
    print(f"Wrote {len(compustat_df):,} rows -> {out_path}")
    return out_path
