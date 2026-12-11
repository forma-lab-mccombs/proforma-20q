"""The ``proforma20q`` command-line interface.

    proforma20q download  --wrds-user <user>          # pull raw Compustat from WRDS
    proforma20q build     [--wrds-user <user>]        # download (if needed) + process + verify
    proforma20q baselines                             # fit reference baselines -> forecast files
    proforma20q evaluate  my_forecasts.parquet [--against baselines]
    proforma20q validate  my_forecasts.parquet        # submission-schema check
    proforma20q report-drift                          # vintage divergence vs canonical checksums
    proforma20q llm sample|prompts|run|score|cost     # evaluate an LLM on the LLM sample

No Compustat-derived data ships with this package. The canonical regularization
statistics, the coverage mask and its row index, and the canonical per-column
drift statistics are fetched on demand from gated Hugging Face repositories
under the Forma Non-Commercial Research Licence (the dataset bundle under its
WRDS-Conditioned variant -- see NOTICE); the code here is Apache-2.0.
`validate` and `evaluate` against `examples/` need no credentials at all; a
build needs the user's own WRDS credentials (see docs/building.md).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import load_task_config


def _default_suffix(tag: str | None = None) -> str:
    from .config import CANONICAL_TAG
    task = load_task_config()
    fs = task["benchmark"]["feature_set"]
    return f"{fs}__{tag or CANONICAL_TAG}"


# --------------------------------------------------------------------------- #
# The `wrds` client surfaces a bad/absent credential as a bare EOFError from the
# input() prompt it falls back to, or as an OperationalError from psycopg2. Both
# reach the user as a traceback that says nothing about credentials.
# NOT KeyboardInterrupt: it is a BaseException, so `except Exception` never sees
# it -- and a Ctrl-C during a ~1-hour pull must not be reported as an auth
# failure, which is the one error here that carries a lockout warning.
_AUTH_ERRORS = (EOFError,)
_AUTH_HINT = (
    "WRDS authentication failed.\n"
    "  - check the username, and that your pgpass file exists and is readable:\n"
    "      Linux/macOS  ~/.pgpass                      (chmod 600)\n"
    "      Windows      %APPDATA%\\postgresql\\pgpass.conf\n"
    "  - WRDS enforces Duo 2FA even with a valid pgpass: a connection may need\n"
    "    you to approve a push.\n"
    "  - DO NOT re-run this in a loop. Repeated attempts without a Duo response\n"
    "    cause WRDS to deactivate the account. Resolve the cause, then retry once."
)


def _auth_failed(e: BaseException) -> bool:
    if isinstance(e, _AUTH_ERRORS):
        return True
    text = f"{type(e).__name__}: {e}".lower()
    return any(k in text for k in
               ("password", "authentication", "pgpass", "no such user", "role \""))


def cmd_download(args) -> int:
    from .download import WrdsSingleAttemptError, download
    try:
        download(args.wrds_user, out_dir=args.out,
                 start_year=args.start_year, end_year=args.end_year,
                 intermediate_dir=args.intermediate_dir,
                 chunk_years=args.chunk_years,
                 columns=["*"] if args.all_columns else None)
    except WrdsSingleAttemptError as e:
        print(f"Refusing to connect: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        if not _auth_failed(e):
            raise
        print(f"{_AUTH_HINT}\n  (underlying error: {type(e).__name__}: {e})",
              file=sys.stderr)
        return 1
    return 0


def cmd_build(args) -> int:
    from .build import build

    raw_path = Path(args.raw)
    if not raw_path.exists():
        if not args.wrds_user:
            print(f"Raw panel not found at {raw_path}. Provide --wrds-user to download it "
                  f"first, or point --raw at an existing compustat_fundq.parquet.",
                  file=sys.stderr)
            return 2
        from .download import WrdsSingleAttemptError, download
        try:
            raw_path = download(args.wrds_user, out_dir=raw_path.parent)
        except WrdsSingleAttemptError as e:
            print(f"Refusing to connect: {e}", file=sys.stderr)
            return 1
        except Exception as e:  # noqa: BLE001
            if not _auth_failed(e):
                raise
            print(f"{_AUTH_HINT}\n  (underlying error: {type(e).__name__}: {e})",
                  file=sys.stderr)
            return 1

    # --reg-stats decides the TARGET SPACE, i.e. the ground truth you will be
    # scored against. Two builds off one panel differing only in this flag share
    # ~0% of target cells. It therefore has an explicit default (canonical) and
    # announces which space is in use rather than deciding silently.
    reg_stats = args.reg_stats
    if reg_stats == "estimate":
        reg_stats = None
        print("Reg-stats: RE-ESTIMATING from this panel's train split. Your targets "
              "will NOT be comparable to the published numbers -- pass "
              "--reg-stats canonical for that.")
    elif reg_stats == "canonical":
        from .config import CANONICAL_TAG, REG_STATS_MD5, ensure_canonical_reg_stats
        from .gated import (GatedArtifactError, HubHTTPError, HubUnreachableError,
                            LocalArtifactMismatchError)
        # `--tag` names the OUTPUT dataset; the canonical statistics are a fixed
        # published artifact. Only look for a tag-specific one if it exists,
        # otherwise pin the published camera-ready set -- building a differently-tagged
        # dataset in the published target space is a legitimate thing to want.
        # The statistics are Compustat-derived and therefore gated rather than
        # bundled; this downloads and md5-verifies them on first use. A local
        # copy is md5-checked against the same pin, so whatever comes back
        # here IS the published file.
        try:
            reg_stats = ensure_canonical_reg_stats(args.tag or CANONICAL_TAG)
        except HubUnreachableError as e:
            # A network problem, not a closed gate and not a changed repository.
            # The remedy is to get the request through -- never to build in a
            # different target space, so no alternative is offered here.
            print(f"The build did not start: could not reach Hugging Face ({e.host}) "
                  f"for the canonical\nregularization statistics.\n\n{e}\n\n"
                  f"Nothing was built. Re-run once the Hub is reachable -- the file "
                  f"is small and is cached\nafter the first successful fetch. If you "
                  f"already hold the published file, pass it as\n`--reg-stats <path>`; "
                  f"the build records whether its md5 matches the published pin.",
                  file=sys.stderr)
            return 2
        except HubHTTPError as e:
            # The Hub answered and refused (a rate limit, a 400, ...). Like the
            # network case, the file is fine and the remedy is to re-run --
            # not to build in a different target space.
            print(f"The build did not start: Hugging Face ({e.host}) answered HTTP "
                  f"{e.status} for the canonical\nregularization statistics.\n\n{e}\n\n"
                  f"Nothing was built. Re-run once the Hub accepts the request.",
                  file=sys.stderr)
            return 2
        except LocalArtifactMismatchError as e:
            print(f"The build did not start.\n\n{e}", file=sys.stderr)
            return 2
        except GatedArtifactError as e:
            print(f"{e}\n\n"
                  f"Alternatively pass `--reg-stats estimate` to re-estimate from your\n"
                  f"own panel -- but those targets are NOT comparable to the published\n"
                  f"numbers, so `report-drift` and the leaderboard will not apply.",
                  file=sys.stderr)
            return 2
        print(f"Reg-stats: PINNED to the published canonical statistics "
              f"({Path(reg_stats).name}, md5 {REG_STATS_MD5} verified).")
    else:
        # An explicit file. Whether it is the published target space is decided
        # by its bytes, not by this flag: the build hashes it against the
        # published pin and records the answer in its provenance sidecar.
        from .config import reg_stats_file_is_canonical
        if not Path(reg_stats).is_file():
            print(f"--reg-stats: no such file: {reg_stats}\n"
                  f"(expected `canonical`, `estimate`, or a path to a "
                  f"regularization_stats parquet)", file=sys.stderr)
            return 2
        matches, got = reg_stats_file_is_canonical(reg_stats)
        if matches:
            print(f"Reg-stats: {reg_stats} (md5 {got}) matches the published "
                  f"canonical pin -- this is the published target space.")
        else:
            print(f"Reg-stats: CUSTOM statistics from {reg_stats} (md5 {got}).\n"
                  f"  This file does NOT match the published canonical pin, so your "
                  f"targets will NOT be\n  comparable to the published numbers -- "
                  f"pass --reg-stats canonical for that.")

    which = tuple(w.strip() for w in args.which.split(",") if w.strip())
    build(raw_path, out_dir=args.out, dataset_tag=args.tag, which=which,
          reg_stats=reg_stats)

    suffix = _default_suffix(args.tag)
    if args.report_drift:
        rc = _print_drift(args.out, suffix, args.reference)
        if rc == 2:
            # The artifacts are on disk; only the report could not be produced.
            print("The build itself completed; the drift report requested with "
                  "--report-drift could not be produced (see above).",
                  file=sys.stderr)
        return rc
    if not args.no_verify:
        _print_verify(args.out, suffix)
    return 0


def cmd_baselines(args) -> int:
    from .baselines import run_baselines
    suffix = _default_suffix(args.tag)
    which = [w.strip() for w in args.which.split(",")] if args.which else None
    try:
        run_baselines(args.processed, suffix, args.out, which=which)
    except FileNotFoundError as e:
        # No build present: print a clean one-liner (like build/evaluate) instead
        # of dumping a raw traceback.
        print(str(e), file=sys.stderr)
        return 2
    return 0


def cmd_evaluate(args) -> int:
    import pandas as pd

    from .baselines.common import load_tabular
    from .evaluate import (ForecastReadError, SampleMaskError, bare_bit_mask_message,
                           evaluate_forecasts)
    from .schema import PARQUET_ENGINE

    suffix = _default_suffix(args.tag)
    # ground truth = the tabular_test artifact (unless an explicit --truth is given)
    truth_path = Path(args.truth) if args.truth else Path(args.processed) / f"tabular_test__{suffix}.parquet"
    if not truth_path.exists():
        print(f"Ground truth not found at {truth_path}. Run `proforma20q build` first, "
              f"or pass --truth.", file=sys.stderr)
        return 2

    # Every refusal below is decided before the truth is read: they are mistakes
    # in the command, and each would otherwise produce a valid-looking score.
    for flag, given in (("--sample-mask", args.sample_mask), ("--grid-rows", args.grid_rows)):
        if given and not Path(given).exists():
            print(f"{flag} file not found: {given}", file=sys.stderr)
            return 2
    # A grid-aligned bit array is matched by row position and only its SIZE can
    # be checked, so a build with the canonical rows in another order would be
    # scored on the wrong cells and exit 0.
    if (args.sample_mask and str(args.sample_mask).endswith(".npy")
            and not args.grid_rows and not args.mask_is_grid_aligned):
        print(f"Refusing to score: {bare_bit_mask_message(args.sample_mask)}",
              file=sys.stderr)
        return 2

    # Models are named by file stem, so two files can claim one name.
    forecasts: dict[str, Path] = {}
    for f in args.forecasts:
        name = Path(f).stem.replace("__predictions", "")
        if not Path(f).exists() and not args.allow_missing:
            print(f"Forecast file not found: {f}", file=sys.stderr)
            return 2
        if name in forecasts:
            print(f"Two forecast files would both be scored as {name!r} ({forecasts[name]} "
                  f"and {f}): the model name is the file stem. Rename one of them.",
                  file=sys.stderr)
            return 2
        forecasts[name] = Path(f)
    baselines: set[str] = set()
    if args.against == "baselines":
        fc_dir = Path(args.baseline_dir)
        for name in ("naive", "fade", "elasticnet", "linear"):
            p = fc_dir / f"{name}__predictions.parquet"
            mine = forecasts.get(name)
            if mine is not None and p.exists() and mine.resolve() != p.resolve():
                # A real collision: the reference file exists and is a different
                # file. It used to win silently (`setdefault`): the leaderboard
                # then showed the submission's score in the baseline's row. With
                # no reference file nothing is added, so there is nothing to take.
                print(f"{mine} would be scored as {name!r}, the name of the reference "
                      f"{name} baseline that `--against baselines` adds"
                      + f" ({p})"
                      + f". The model name is the file stem, so your file would take the "
                      f"baseline's row in the leaderboard. Rename it (e.g. my_{name}.parquet).",
                      file=sys.stderr)
                return 2
            if p.exists():
                forecasts.setdefault(name, p)
                baselines.add(name)
        absent = [n for n in ("naive", "fade", "elasticnet", "linear") if n not in baselines]
        print(f"--against baselines: --baseline-dir is {fc_dir}; looked there for "
              f"<name>__predictions.parquet (naive, fade, elasticnet, linear): "
              + (f"added {', '.join(sorted(baselines))}" if baselines
                 else "found NONE, so no reference baseline is added")
              + (f"; not found: {', '.join(absent)}." if baselines and absent else "."))
        if not baselines:
            print(f"  Your file(s) are scored without a reference. Build them with "
                  f"`proforma20q baselines --which naive,fade --out {fc_dir}`, or point "
                  f"--baseline-dir at the directory that holds them.")
    if not forecasts:
        print("No forecast files to evaluate.", file=sys.stderr)
        return 2

    print(f"Truth: {truth_path}")
    print(f"Scoring {len(forecasts)} forecast file(s):")
    for name, p in forecasts.items():
        print(f"  {name}  <-  {p}" + ("   (reference baseline)" if name in baselines else ""))

    if args.mask_is_grid_aligned and args.grid_rows:
        print("Note: --grid-rows takes precedence; --mask-is-grid-aligned is ignored "
              "(the mask is realigned by (firm, origin) value).")
    truth = load_tabular(truth_path)
    try:
        res = evaluate_forecasts(forecasts, truth, allow_missing=args.allow_missing,
                                 sample_mask=args.sample_mask, grid_rows=args.grid_rows,
                                 mask_is_grid_aligned=args.mask_is_grid_aligned,
                                 min_common_share=args.min_common_share, report=False)
    except ForecastReadError as e:
        # One line, whatever the reader's own message looked like.
        print(f"Cannot score: {' '.join(str(e).split())}", file=sys.stderr)
        return 2
    except SampleMaskError as e:
        print(f"Cannot apply the sample mask: {e}", file=sys.stderr)
        return 2
    print("\n=== Leaderboard (global pool) ===")
    print(res.leaderboard(args.sort).to_string(index=False))

    # Which sample that table is on, repeated under it so it is the last thing
    # read: the numbers mean nothing without it.
    # report_lines() is the sample line, each model's coverage and the warnings.
    # evaluate_forecasts was told not to print them, so this is the only copy.
    lines = res.report_lines() or [res.sample_line()]
    print(f"\n{lines[0]}")
    if not args.sample_mask:
        print("  This is NOT the leaderboard's sample, so these numbers are NOT comparable "
              "with the published\n  leaderboard. To score on the leaderboard's Full sample, "
              "pass the published mask and row index:\n"
              "    --sample-mask data/artifacts/full_sample_mask_bits.npy "
              "--grid-rows data/artifacts/full_sample_grid_rows.parquet\n"
              "  (python scripts/download_artifacts.py --out data/artifacts "
              "--only full_sample_mask_bits.npy full_sample_grid_rows.parquet)")
    for line in lines[1:]:
        print(line)
    if res.n_common == 0:
        print("ERROR: the scored sample is empty -- nothing was scored and every metric "
              "is NaN. See the per-model coverage and unmatched-row lines above.",
              file=sys.stderr)
        return 1
    if args.out:
        written = res.write_csvs(args.out)
        print(f"\nWrote {len(written)} metric CSV(s) to {args.out}")
    return 0 if res.invariant_ok else 1


def cmd_validate(args) -> int:
    from .schema import scan_forecast_file
    # Streamed by row-group: a full-coverage submission is ~550M rows / ~73 GB
    # as a frame, so validation cannot start by reading the file. One pass, not
    # one per kind of finding.
    try:
        problems, n_rows, warnings = scan_forecast_file(args.forecast)
    except Exception as e:  # noqa: BLE001
        if isinstance(e, OSError) and not isinstance(e, FileNotFoundError):
            e = f"not a readable parquet file ({e})"
        print(f"FAILED to read {args.forecast}: {e}", file=sys.stderr)
        return 2
    for w in warnings:
        print(f"  WARNING: {w}", file=sys.stderr)
    if not problems:
        print(f"OK: {args.forecast} conforms to the submission schema ({n_rows:,} rows)"
              + (f", with {len(warnings)} warning(s)." if warnings else "."))
        return 0
    print(f"INVALID: {args.forecast}", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    return 1


def cmd_report_drift(args) -> int:
    return _print_drift(args.processed, _default_suffix(args.tag), args.reference)


# --------------------------------------------------------------------------- #
def _print_verify(processed_dir, suffix) -> None:
    from .checksums import verify_checksums
    rep = verify_checksums(processed_dir, suffix)
    if rep.get("_note"):
        print(f"\nChecksum verify: {rep['_note']} (skipping).")
        return
    print("\n=== Checksum verification (bit-exact) ===")
    not_built, incomplete = set(), set()
    for name, r in rep.items():
        if name == "all_match":
            continue
        status = r.get("status", "?")
        if status == "not_built":
            not_built.add(name.split("_", 1)[0])
        elif status == "incomplete":
            incomplete.add(name.split("_", 1)[0])
        print(f"  {status.replace('_', ' '):>9}  {name}")
    print(f"  ALL MATCH: {rep['all_match']}")
    if incomplete:
        print(f"  ({', '.join(sorted(incomplete))} view INCOMPLETE -- a build call "
              f"started it and did not finish;\n  its files are partial or stale. "
              f"Rebuild it.)")
    if not_built:
        print(f"  ({', '.join(sorted(not_built))} view not built in this directory -- "
              f"`not built` is not a mismatch, but a build without\n  a view cannot "
              f"match the whole published build.)")
    if not rep["all_match"]:
        # Expected on any fresh WRDS pull (Compustat is revised; see docs/reproducing.md).
        # Without this pointer, the last thing a ~50-minute build prints is a
        # wall of "mismatch" with no verdict.
        print("  NOTE: md5 mismatches are EXPECTED on a fresh WRDS pull -- "
              "Compustat is revised, so\n  bit-exact equality with the canonical "
              "snapshot is not achievable and not the target.\n  Run "
              "`proforma20q report-drift` for the calibrated PASS/FAIL verdict.")


def _print_drift(processed_dir, suffix, reference=None) -> int:
    """Print the drift report; return its exit code.

    ====  ==================================================================
    0     PASS -- every view that was built is inside the thresholds
    1     FAIL -- drift beyond a threshold, an artifact missing from a view
          that was built, a view a build call started and did not finish
          (``incomplete``), or an id-map mismatch
    2     nothing was compared -- no build here, a tag the reference does not
          describe, no tabular view to compare, or a reference with nothing
          comparable. A missing precondition, not a verdict on the build
    3     NOT VERIFIED -- the canonical statistics could not be fetched (the
          network, the gate) or do not apply, so no comparison was performed
          (and nothing had definitely failed: a definite failure above is
          still 1, with the reason printed as a note)
    ====  ==================================================================

    Only 0 means the build was checked and passed. 1 is the only code that is
    a finding about the build's contents.
    """
    from .build import provenance_lines, provenance_is_mixed, target_space
    from .checksums import reference_record, report_drift

    published = reference_record(reference, suffix) if reference else None
    rep = report_drift(processed_dir, suffix, published)
    artifacts = {k: v for k, v in rep.items() if not k.startswith("_")}
    # A published artifact with no local file reads as "missing" (or "not_built"
    # for a view never written); anything else is a file that exists on disk.
    # Zero local files == nothing was built, which must be an explicit error,
    # not a green (empty) "no drift" report.
    present = [name for name, r in artifacts.items()
               if r.get("status") not in ("missing", "not_built")]
    if not present:
        if rep.get("_note") and not artifacts:
            # Nothing was compared (a tag the reference does not describe, or an
            # unpopulated reference). That used to exit 0 -- the same code as
            # PASS -- for a run that checked nothing.
            print(f"\nDrift report: NOT COMPARED -- {rep['_note']}\n"
                  f"No drift verdict was produced; this is not a pass.",
                  file=sys.stderr)
            return 2
        print(f"no built artifacts found under {processed_dir} -- run `proforma20q build` "
              f"first", file=sys.stderr)
        return 2

    if reference:
        print(f"\n=== Vintage-drift report (relative to LOCAL reference build "
              f"{reference} -- not the published canonical statistics) ===")
    else:
        print("\n=== Vintage-drift report (vs canonical checksums) ===")

    # Which target space the build says it is in, before any verdict about it.
    if rep.get("_provenance_error"):
        print(f"  this build provenance: UNREADABLE -- {rep['_provenance_error']}\n"
              f"    target space : UNKNOWN")
    else:
        for line in provenance_lines(rep.get("_provenance"), label="this build"):
            print(line)
    if reference:
        if rep.get("_reference_provenance_error"):
            print(f"  reference build provenance: UNREADABLE -- "
                  f"{rep['_reference_provenance_error']}\n    target space : UNKNOWN")
        else:
            for line in provenance_lines(rep.get("_reference_provenance"),
                                         label="reference build"):
                print(line)
    print()

    for name, r in artifacts.items():
        status = r.get("status")
        if status in ("missing", "extra", "not_built", "incomplete"):
            print(f"  {status.replace('_', ' '):>9}  {name}")
            continue
        if "n_cols_over_threshold" in r:
            verdict = "PASS" if r["pass"] else "FAIL"
            print(f"  [{verdict}] {name}")
            print(f"      rows {r['row_count_delta']:+,} ({r['row_count_delta_frac']:.3%}); "
                  f"{r['n_cols_over_threshold']}/{r['n_cols']} columns beyond tolerance")
            if r["n_cols"] == 0:
                print("      NO COLUMNS IN COMMON -- nothing was compared; this is not a pass")
            if r["n_cols_only_here"] or r["n_cols_only_published"]:
                print(f"      column set differs: {r['n_cols_only_here']} only here "
                      f"({', '.join(r['cols_only_here'][:4])}...), "
                      f"{r['n_cols_only_published']} only in the reference "
                      f"({', '.join(r['cols_only_published'][:4])}...)")
            print(f"      worst |delta mean| {r['worst_abs_mean_delta']:.2e} "
                  f"({r['worst_abs_mean_delta_col']}), "
                  f"|delta sd| {r['worst_abs_sd_delta']:.2e}, "
                  f"|delta coverage| {r['worst_abs_coverage_delta']:.2e}; "
                  f"median |delta mean| {r['median_abs_mean_delta']:.2e}")
            if r["cols_over_threshold"]:
                print(f"      first offenders: {', '.join(r['cols_over_threshold'])}")
        elif "frac_diff" in r:
            print(f"  {name}: {r['n_diff']}/{r['n_cols']} cols diverge "
                  f"({r['frac_diff']:.1%}) -- hash metric, not a drift measure; "
                  f"rows {r.get('row_count_delta', 0):+,}")
        else:
            print(f"  {name}: file md5 match={r.get('file_md5_match')}")

    idm = rep.get("_id_maps")
    if idm:
        print("\n  --- id maps (tuple-view embedding orderings) ---")
        for name in ("account_id_map", "industry_id_map"):
            r = idm[name]
            if r["status"] == "ok":
                print(f"  [PASS] {name}: {r['n']} entries match the pinned "
                      f"canonical reference exactly")
            elif r["status"] == "no_reference":
                print(f"  {name}: no pinned reference for this suffix (skipped)")
            elif r["status"] == "missing":
                print(f"  [FAIL] {name}: not found in the build")
            else:
                print(f"  [FAIL] {name}: DIFFERS from the pinned canonical "
                      f"reference ({r['n_built']} vs {r['n_reference']} entries) "
                      f"-- an embedding trained under this map is permuted "
                      f"relative to the canonical ordering")
                for d in r.get("first_diffs", []):
                    print(f"      {d}")
        f = idm["firm_id_map"]
        if f["status"] == "missing":
            print("  [FAIL] firm_id_map: not found in the build")
        else:
            verdict = "PASS" if f["status"] == "ok" else "FAIL"
            if f["delta_frac"] is not None:
                vs_ref = (f"vs {f['n_reference']:,} reference "
                          f"({f['delta_frac']:.3%} delta; gvkey universe drifts "
                          f"by vintage, ids must be re-mapped via gvkey strings, "
                          f"never assumed positionally)")
            else:
                vs_ref = "(no reference count to compare)"
            print(f"  [{verdict}] firm_id_map: {f['n_firms']:,} firms {vs_ref}; "
                  f"ordering rule (sorted gvkeys, ids 0..n-1): "
                  f"{'ok' if f['ordering_rule_ok'] else 'VIOLATED'}")

    if rep.get("_column_stats_source"):
        print(f"\n  reference statistics provenance: {rep['_column_stats_source']}")
    if rep.get("_note"):
        print(f"\n  NOTE: {rep['_note']}")

    # What the verdict below does and does not cover.
    judged = rep.get("_views_judged") or []
    skipped = rep.get("_views_not_built") or []
    incomplete = rep.get("_views_incomplete") or []
    if incomplete:
        # Requested by a build call that did not finish (per the provenance
        # record). Not "not built": its files are partial or stale, so it is a
        # failure of the build, not a view the verdict may leave out.
        print(f"\n  INCOMPLETE: the {' and '.join(incomplete)} view was requested by a "
              f"build call that did not finish.\n  Its files (if any) are partial or "
              f"stale and were NOT compared; this FAILS the build.\n  Rebuild it with "
              f"`proforma20q build --which {','.join(incomplete)}`.")
    if skipped:
        print(f"\n  SKIPPED: the {' and '.join(skipped)} view was not built in this "
              f"directory, so it was NOT checked.\n  The verdict below covers only "
              f"what exists: the {' and '.join(judged) or 'statistics file'}"
              f"{' view' if judged else ''}.")

    if rep.get("_not_verified") and rep.get("_definite_failure"):
        # The build already definitely FAILED (an incomplete view, a missing or
        # mismatched artifact, a bad id map): that is the verdict, exit 1. The
        # reason the canonical statistics were not applied is kept as a note.
        print("\n  NOTE: the canonical per-column statistics could not be applied, "
              "so the remaining drift\n  comparison was NOT performed. Reason:")
        for line in rep["_not_verified"].splitlines():
            print(f"    {line}")
    elif rep.get("_not_verified"):
        # Nothing was compared. Say so in those words and exit non-zero: the
        # published promise is "verified by published checksums", and a
        # reference that could not be reached means UNVERIFIED, not "fine".
        print("\n  VERDICT: NOT VERIFIED")
        if rep.get("_not_verified_kind") == "network":
            # The network, not the build and not the repository. Said first and
            # in those words, because the exit code is shared with every other
            # NOT VERIFIED and the difference decides what the user does next.
            print(f"  Reason: could not reach Hugging Face "
                  f"({rep.get('_hub_host') or 'huggingface.co'}) -- a network "
                  f"problem.\n"
                  "  The canonical per-column statistics were not fetched, so no "
                  "drift comparison was performed.\n"
                  "  This is NOT a pass, and it is NOT a drift failure either -- "
                  "your build has not been checked\n  against the published "
                  "reference at all. Re-run when the Hub is reachable.\n")
        else:
            print("  The canonical per-column statistics could not be fetched, or do\n"
                  "  not apply to this build, so no drift comparison was performed.\n"
                  "  This is NOT a pass -- your build has not been checked against the\n"
                  "  published reference.\n")
        for line in rep["_not_verified"].splitlines():
            print(f"  {line}")
        print("\n  `proforma20q report-drift --reference <dir>` compares against a "
              "build you already hold and\n  needs no network -- but its verdict is "
              "relative to that build. It is not verification\n  against the "
              "published canonical statistics, and does not replace this check.")
        return 3
    if rep.get("_pass") is None:
        # Nothing comparable: the reason is the NOTE above. Not a pass, and not
        # exit 0 -- a run that compared nothing must not look like one that did.
        print("\n  VERDICT: NOT COMPARED (no drift comparison was possible -- see "
              "the NOTE above)\n  This is not a pass.")
        return 2
    th = rep["_thresholds"]
    print(f"\n  thresholds: rows <= {th['max_row_delta_frac']:.1%}, "
          f"per-column |delta mean| <= {th['max_abs_mean_delta']}, "
          f"|delta sd| <= {th['max_abs_sd_delta']}, "
          f"|delta coverage| <= {th['max_abs_coverage_delta']}")
    verdict = "PASS" if rep["_pass"] else "FAIL"
    scope = f" ({' and '.join(judged)} view only)" if skipped and judged else ""
    if incomplete:
        scope += f" -- {' and '.join(incomplete)} view INCOMPLETE"
    # The tabular view's target space -- the view the verdict judges -- not
    # whatever the last build call (perhaps a tuple-only one) asked for.
    space = target_space(rep.get("_provenance"))
    if provenance_is_mixed(rep.get("_provenance")):
        print("  NOTE: this directory is MIXED -- its parts were built against "
              "different regularization statistics\n  (see the provenance lines "
              "above). The target space below is the tabular view's.")
    if reference:
        # A PASS here must not be readable as canonical verification.
        print(f"  VERDICT: {verdict}{scope} -- relative to a local reference, not "
              f"the published canonical statistics")
        ref_space = target_space(rep.get("_reference_provenance"))
        print("  This compares two builds on this machine. It does not check "
              "either against the published benchmark.")
        if space != "canonical" or ref_space != "canonical":
            print(f"  Recorded target spaces: this build {space.upper()}, reference "
                  f"{ref_space.upper()}"
                  + (" -- they DIFFER." if space != ref_space else ".")
                  + " Only CANONICAL is the published target space.")
    else:
        print(f"  VERDICT: {verdict}{scope}")
        if space != "canonical":
            # Drift statistics measure how far the distributions moved, not
            # which target space they are in: a re-estimated build can pass.
            # The verdict stands; what it means is spelled out.
            print(("  NOTE: this build has no usable provenance record, so its "
                   "target space is UNKNOWN.\n" if space == "unknown" else
                   f"  NOTE: this build's recorded target space is {space.upper()}, "
                   f"not the published canonical one.\n") +
                  "  The verdict measures distribution drift only; it does not "
                  "establish that scores from this build are\n  comparable to "
                  "published numbers. Build with `--reg-stats canonical` for that.")
    return 0 if rep["_pass"] else 1


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="proforma20q", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"proforma-20q {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="download raw Compustat panel from WRDS")
    d.add_argument("--wrds-user", required=True)
    d.add_argument("--out", default="data/raw")
    d.add_argument("--start-year", type=int, default=None)
    d.add_argument("--end-year", type=int, default=None)
    d.add_argument("--intermediate-dir", default="data",
                   help="where per-chunk fundq parquets are cached (default: data/)")
    d.add_argument("--chunk-years", type=int, default=1,
                   help="pull comp.fundq in N-year chunks (default 1; 0 = one query). "
                        "Chunks are cached under <intermediate-dir>/raw_chunks so an "
                        "interrupted pull resumes")
    d.add_argument("--all-columns", action="store_true",
                   help="SELECT f.* instead of the 82-column projection "
                        "(~7.9x more data; ~100 GB peak over 1970-2024)")
    d.set_defaults(func=cmd_download)

    b = sub.add_parser("build", help="download (if needed) + process + verify checksums")
    b.add_argument("--wrds-user", default=None, help="download raw first if not present")
    b.add_argument("--raw", default="data/raw/compustat_fundq.parquet")
    b.add_argument("--out", default="data/processed")
    b.add_argument("--tag", default=None, help="dataset tag (default: canonical camera-ready tag)")
    b.add_argument("--reg-stats", default="canonical",
                   help="which regularization statistics define the TARGET SPACE. "
                        "'canonical' (default) pins the published camera-ready statistics, so your "
                        "targets match the leaderboard's; 'estimate' re-estimates them from "
                        "your own train split, which produces a DIFFERENT ground truth and "
                        "non-comparable scores; or a path to a regularization_stats parquet")
    b.add_argument("--which", default="tabular,tuple")
    b.add_argument("--report-drift", action="store_true",
                   help="quantify divergence from the canonical checksums instead of bit-verify; "
                        "exits non-zero if the divergence exceeds the published thresholds")
    b.add_argument("--reference", default=None,
                   help="compare against a reference build directory instead of the "
                        "published checksums")
    b.add_argument("--no-verify", action="store_true")
    b.set_defaults(func=cmd_build)

    bl = sub.add_parser("baselines", help="fit reference baselines -> forecast parquets")
    bl.add_argument("--processed", default="data/processed")
    bl.add_argument("--out", default="results/forecasts")
    bl.add_argument("--tag", default=None)
    bl.add_argument("--which", default=None, help="comma list; default all four")
    bl.set_defaults(func=cmd_baselines)

    e = sub.add_parser("evaluate", help="score forecast file(s) against the test truth")
    e.add_argument("forecasts", nargs="*", help="forecast parquet path(s)")
    e.add_argument("--processed", default="data/processed")
    e.add_argument("--truth", default=None, help="explicit truth parquet (default: tabular_test)")
    e.add_argument("--tag", default=None)
    e.add_argument("--against", choices=["baselines"], default=None,
                   help="also score the reference baselines from --baseline-dir")
    e.add_argument("--baseline-dir", default="results/forecasts")
    e.add_argument("--out", default=None, help="write per-level metric CSVs here")
    e.add_argument("--sort", default="r2", help="leaderboard sort metric")
    e.add_argument("--allow-missing", action="store_true")
    e.add_argument("--sample-mask", default=None,
                   help="restrict scoring to a pooled-sample mask (parquet of firm/target/"
                        "origin/horizon keys, or the grid-aligned .npy bit array), e.g. "
                        "the paper's Full 379.9M-cell sample. A .npy mask also needs "
                        "--grid-rows (or --mask-is-grid-aligned). Without a mask the "
                        "score is on the models' own common sample and is not "
                        "comparable with the leaderboard")
    e.add_argument("--grid-rows", default=None,
                   help="canonical row index (full_sample_grid_rows.parquet) that lets a "
                        "grid-aligned --sample-mask apply to a vintage-drifted rebuild; "
                        "the bitmap is realigned by (firm, origin) value")
    e.add_argument("--mask-is-grid-aligned", action="store_true",
                   help="assert that the truth file is row-for-row identical (same rows, "
                        "same order) to the one a .npy --sample-mask was built on, and "
                        "apply the mask by row position without --grid-rows. Only the "
                        "mask's size can be checked; a wrong assertion scores the wrong "
                        "cells")
    e.add_argument("--min-common-share", type=float, default=0.99,
                   help="warn when the common sample is below this share of the mask "
                        "(of the truth grid with no mask); default 0.99. Reporting only")
    e.set_defaults(func=cmd_evaluate)

    v = sub.add_parser("validate", help="check a forecast file against the submission schema")
    v.add_argument("forecast")
    v.set_defaults(func=cmd_validate)

    r = sub.add_parser("report-drift", help="vintage divergence of a build vs canonical checksums")
    r.add_argument("--processed", default="data/processed")
    r.add_argument("--tag", default=None)
    r.add_argument("--reference", default=None,
                   help="compare against a reference build directory instead of the "
                        "published checksums")
    r.set_defaults(func=cmd_report_drift)

    # The LLM track. Its parser imports nothing heavy; provider clients are
    # imported only when `llm run` actually calls a model.
    from .llm.cli import add_llm_parser
    add_llm_parser(sub)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
