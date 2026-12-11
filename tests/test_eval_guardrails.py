"""Scoring guardrails: a plausible mistake must be loud, not a valid-looking score.

Each test pins one way `evaluate` used to exit 0 with a number that was not the
one the user thought they were getting: an unnamed sample, a positionally
matched mask on a reordered build, rows that matched nothing, one partial model
shrinking everyone's sample, a submission taking a baseline's row, a traceback
where the documented exit code is 2.

Everything runs on the synthetic fixtures. No metric VALUE is changed by any of
this; `test_metrics_match_an_independent_implementation` holds the scorer to a
from-scratch pandas computation so that stays true.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fixtures import forecast_from_truth, synthetic_truth
from proforma20q.cli import main
from proforma20q.evaluate import (
    ForecastReadError,
    SampleMaskError,
    evaluate_forecasts,
)
from proforma20q.schema import normalize_columns, write_forecast_blocks
from proforma20q.truth_grid import TruthGrid, canon_firm_ids

KEYS = ["firm", "target", "origin", "horizon"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _write_truth(truth, path):
    truth.to_parquet(path, engine="fastparquet", index=False)
    return path


def _write_fc(fc, path, rows_per_group=4_000_000):
    """Write a forecast as-is (no validation: several tests need a bad file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = [fc.iloc[i:i + rows_per_group] for i in range(0, len(fc), rows_per_group)]
    write_forecast_blocks(blocks, path, rows_per_group=rows_per_group, validate=False)
    return path


def _cli(capsys, *argv):
    """Run the CLI in-process. A traceback fails the test: every outcome here is
    supposed to be an exit code and a message."""
    capsys.readouterr()
    rc = main([str(a) for a in argv])
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def _r2(res, model):
    return float(res.leaderboard()[lambda d: d.model == model]["r2"].iloc[0])


def _grid_rows(truth, path):
    """The published row index for ``truth``: grid_row, firm, origin (ISO date)."""
    pd.DataFrame({
        "grid_row": np.arange(len(truth), dtype=np.int64),
        "firm": truth["firm"].to_numpy(),
        "origin": pd.to_datetime(truth["origin"]).dt.strftime("%Y-%m-%d").to_numpy(),
    }).to_parquet(path, index=False)
    return path


@pytest.fixture
def world(tmp_path):
    """A truth file, a full-coverage forecast of it, and the paths to both."""
    truth = synthetic_truth(n_firms=20, n_q=8, seed=3)
    fc = forecast_from_truth(truth, noise=0.4, seed=1)
    return {
        "truth": truth,
        "truth_path": _write_truth(truth, tmp_path / "truth.parquet"),
        "fc": fc,
        "fc_path": _write_fc(fc, tmp_path / "mine.parquet"),
        "n_cells": len(fc),
        "tmp": tmp_path,
    }


# --------------------------------------------------------------------------- #
# F19 -- the output says which sample was scored
# --------------------------------------------------------------------------- #
def test_f19_no_mask_says_the_score_is_not_comparable_and_names_the_flags(world, capsys):
    rc, out, _ = _cli(capsys, "evaluate", world["fc_path"], "--truth", world["truth_path"])
    assert rc == 0
    assert "NO sample mask" in out
    assert "NOT comparable" in out and "leaderboard" in out
    # the flags that make it comparable, by name
    assert "--sample-mask" in out and "--grid-rows" in out
    # and the sample itself: cells scored, out of what
    assert f"{world['n_cells']:,} of the truth grid's {world['n_cells']:,} scoreable" in out


def test_f19_with_a_mask_names_the_file_its_form_and_the_cells(world, capsys):
    keys = world["fc"][world["fc"]["horizon"] == 1][KEYS]
    mask_path = world["tmp"] / "h1_keys.parquet"
    keys.to_parquet(mask_path, index=False)

    rc, out, _ = _cli(capsys, "evaluate", world["fc_path"], "--truth", world["truth_path"],
                      "--sample-mask", mask_path)
    assert rc == 0
    assert str(mask_path) in out                       # the mask file
    assert "keys, matched by (firm, target, origin, horizon) value" in out   # its form
    assert f"{len(keys):,} of the mask's {len(keys):,} cell(s)" in out       # scored / in mask
    assert "NOT comparable" not in out                 # that line is for the no-mask case

    res = evaluate_forecasts({"m": world["fc"]}, world["truth"], sample_mask=mask_path,
                             verbose=False)
    assert res.sample["mask"]["path"] == str(mask_path)
    assert res.sample["mask"]["n_cells"] == len(keys)
    assert res.sample["n_common"] == res.n_common == len(keys)
    assert res.sample["common_share"] == 1.0


def test_f19_library_result_carries_the_sample_without_a_mask(world):
    res = evaluate_forecasts({"m": world["fc"]}, world["truth"], verbose=False)
    assert res.sample["mask"] is None
    assert res.sample["n_denominator"] == res.sample["n_scoreable"] == world["n_cells"]
    assert res.sample["n_common"] == world["n_cells"]
    assert res.warnings == []
    assert "NO sample mask" in res.sample_line()


# --------------------------------------------------------------------------- #
# F20 -- a bare .npy mask is matched by position; only its size was checked
# --------------------------------------------------------------------------- #
@pytest.fixture
def reordered(tmp_path):
    """One row SET in two row ORDERS, and a mask built on the canonical one.

    ``canon`` is ordered (year, firm, quarter) as the canonical file is;
    ``mine`` holds the same rows ordered (firm, quarter), as this package's
    build writes them. The mask keeps half the ROWS -- so applied by position
    to ``mine`` it has the right size and selects the wrong firm-quarters.
    """
    mine = synthetic_truth(n_firms=20, n_q=8, seed=3)
    canon = (mine.assign(_y=pd.to_datetime(mine["origin"]).dt.year)
             .sort_values(["_y", "firm", "origin"]).drop(columns="_y")
             .reset_index(drop=True))
    assert not canon[["firm", "origin"]].equals(mine[["firm", "origin"]])
    grid = TruthGrid(normalize_columns(canon))
    row_in = np.random.default_rng(0).random(grid.n_wide) < 0.5
    bits = np.tile(row_in, len(grid.targets) * grid.n_h)

    npy = tmp_path / "mask_bits.npy"
    np.save(npy, np.packbits(bits))
    fc = forecast_from_truth(mine, noise=0.4, seed=1)
    keys = fc.merge(canon.loc[row_in, ["firm", "origin"]], on=["firm", "origin"])[KEYS]
    right = evaluate_forecasts({"mine": fc}, mine, sample_mask=keys, verbose=False)
    return {
        "mine": mine, "canon": canon, "fc": fc, "npy": npy, "bits": bits,
        "mine_path": _write_truth(mine, tmp_path / "truth_mine.parquet"),
        "canon_path": _write_truth(canon, tmp_path / "truth_canon.parquet"),
        "fc_path": _write_fc(fc, tmp_path / "mine.parquet"),
        "rows_path": _grid_rows(canon, tmp_path / "grid_rows.parquet"),
        "right_r2": _r2(right, "mine"), "right_n": right.n_common,
    }


def test_f20_positional_mask_on_a_reordered_build_scores_the_wrong_cells(reordered):
    """The failure itself, so the tests below are known to distinguish it: same
    row set, same mask size, same cell COUNT -- different cells, different R^2."""
    r = reordered
    wrong = evaluate_forecasts({"mine": r["fc"]}, r["mine"], sample_mask=str(r["npy"]),
                               mask_is_grid_aligned=True, verbose=False)
    assert wrong.n_common == r["right_n"]
    assert not np.isclose(_r2(wrong, "mine"), r["right_r2"])


def test_f20_cli_refuses_a_bare_npy_mask_and_says_what_to_pass(reordered, capsys):
    r = reordered
    rc, out, err = _cli(capsys, "evaluate", r["fc_path"], "--truth", r["mine_path"],
                        "--sample-mask", r["npy"])
    assert rc == 2
    assert "Leaderboard" not in out                    # nothing was scored
    assert "--grid-rows" in err and "--mask-is-grid-aligned" in err
    assert "ROW POSITION" in err


def test_f20_grid_rows_scores_the_right_cells_whatever_the_row_order(reordered, capsys):
    r = reordered
    rc, out, _ = _cli(capsys, "evaluate", r["fc_path"], "--truth", r["mine_path"],
                      "--sample-mask", r["npy"], "--grid-rows", r["rows_path"])
    assert rc == 0
    res = evaluate_forecasts({"mine": r["fc"]}, r["mine"], sample_mask=str(r["npy"]),
                             grid_rows=str(r["rows_path"]), verbose=False)
    assert res.n_common == r["right_n"]
    assert _r2(res, "mine") == r["right_r2"]
    assert res.warnings == []
    assert f"{r['right_n']:,} of the mask's {r['right_n']:,} cell(s)" in out


def test_f20_opt_in_flag_applies_the_mask_by_position(reordered, capsys):
    """--mask-is-grid-aligned is the user asserting row identity; on the truth
    file the mask was built on, that is true and gives the right sample."""
    r = reordered
    rc, out, _ = _cli(capsys, "evaluate", r["fc_path"], "--truth", r["canon_path"],
                      "--sample-mask", r["npy"], "--mask-is-grid-aligned")
    assert rc == 0
    assert "asserted row-identical" in out
    res = evaluate_forecasts({"mine": r["fc"]}, r["canon"], sample_mask=str(r["npy"]),
                             mask_is_grid_aligned=True, verbose=False)
    assert res.n_common == r["right_n"]
    assert np.isclose(_r2(res, "mine"), r["right_r2"], rtol=1e-12, atol=0)
    assert res.warnings == []


def test_f20_library_default_still_scores_but_warns(reordered):
    """Backwards compatible: a bit array with no row index is still applied by
    position by default -- but the result now says so."""
    r = reordered
    res = evaluate_forecasts({"mine": r["fc"]}, r["canon"], sample_mask=r["bits"],
                             verbose=False)
    assert res.n_common == r["right_n"]
    assert any("ROW POSITION" in w and "grid_rows" in w for w in res.warnings)
    assert "NOT verified" in res.sample["mask"]["form"]

    with pytest.raises(SampleMaskError, match="--grid-rows"):
        evaluate_forecasts({"mine": r["fc"]}, r["canon"], sample_mask=r["bits"],
                           mask_is_grid_aligned=False, verbose=False)
    assert issubclass(SampleMaskError, ValueError)     # existing `except ValueError` holds


def test_f20_missing_mask_or_row_index_file_exits_2(world, capsys):
    for flag in ("--sample-mask", "--grid-rows"):
        rc, _, err = _cli(capsys, "evaluate", world["fc_path"], "--truth",
                          world["truth_path"], flag, world["tmp"] / "absent.parquet")
        assert rc == 2
        assert flag in err and "not found" in err


# --------------------------------------------------------------------------- #
# F21 -- rows that match no truth cell vanish silently
# --------------------------------------------------------------------------- #
def test_f21_canon_firm_ids_converts_per_value():
    mixed = canon_firm_ids(pd.Series(["001045", "nan", "7", "ABC", None, "1.5"]))
    assert mixed.tolist()[:4] == [1045, "nan", 7, "ABC"]
    assert pd.isna(mixed.iloc[4]) and mixed.iloc[5] == "1.5"
    # the canonical all-numeric case is exactly what it was
    clean = canon_firm_ids(pd.Series(["001045", "7", None]))
    assert str(clean.dtype) == "Int64"
    assert clean.tolist()[:2] == [1045, 7] and clean.isna().tolist() == [False, False, True]


def test_f21_one_bad_firm_id_costs_one_row_not_its_row_group(world):
    import fastparquet

    bad = world["fc"].copy()
    bad.loc[5, "firm"] = "nan"                      # what a stringified NaN leaves behind
    path = _write_fc(bad, world["tmp"] / "one_bad_id.parquet",
                     rows_per_group=len(bad) // 4 + 1)
    assert len(fastparquet.ParquetFile(str(path)).row_groups) == 4

    res = evaluate_forecasts({"m": path}, world["truth"], verbose=False)
    assert res.n_common == world["n_cells"] - 1     # used to be minus a whole row group
    d = res.models["m"]
    assert d["n_unmatched"] == 1
    assert d["unmatched_reasons"] == {"firm not in the truth file": 1}
    assert d["unmatched_examples"][0]["firm"] == "nan"
    # every other cell scores exactly as it does in the clean file
    keys = world["fc"].drop(index=5)[KEYS]
    clean = evaluate_forecasts({"m": world["fc_path"]}, world["truth"], sample_mask=keys,
                               verbose=False)
    assert _r2(res, "m") == _r2(clean, "m")


def test_f21_a_non_numeric_truth_id_does_not_unmatch_the_numeric_ones(world):
    """The same all-or-nothing conversion, from the truth side: one non-numeric
    id in the truth left every truth id a string, so a forecast whose ids were
    all numeric (cast to integers) matched nothing."""
    truth = world["truth"].copy()
    truth.loc[truth["firm"] == "000000", "firm"] = "ABC123"
    fc = world["fc"][world["fc"]["firm"] != "000000"]
    res = evaluate_forecasts({"m": fc}, truth, verbose=False)
    assert res.models["m"]["n_unmatched"] == 0
    assert res.n_common == len(fc)


def test_f21_unmatched_rows_are_reported_per_model(world, capsys):
    off = world["fc"].copy()
    late = off["firm"] == "000003"                   # one firm's origins are off the grid
    off.loc[late, "origin"] = pd.to_datetime(off.loc[late, "origin"]) + pd.DateOffset(years=20)
    off.loc[off["firm"] == "000004", "firm"] = "999999"      # and one firm is unknown
    n_off = int(late.sum()) * 2
    path = _write_fc(off, world["tmp"] / "partly_off_grid.parquet")

    rc, out, _ = _cli(capsys, "evaluate", path, "--truth", world["truth_path"])
    assert rc == 0
    share = n_off / len(off)
    assert (f"partly_off_grid: {n_off:,} of {len(off):,} row(s) ({share:.2%}) matched no "
            f"truth cell") in out
    assert "origin quarter not in the truth file" in out and "firm not in the truth file" in out
    assert "firm='000003'" in out and "origin='2030Q1'" in out      # example keys
    assert "*** WARNING: partly_off_grid" in out                    # 10% of the file: loud

    res = evaluate_forecasts({"m": path}, world["truth"], verbose=False)
    assert res.models["m"]["n_unmatched"] == n_off
    assert res.models["m"]["n_unmatched_share"] == pytest.approx(share)
    assert res.models["m"]["unmatched_reasons"] == {
        "firm not in the truth file": n_off // 2,
        "origin quarter not in the truth file": n_off // 2}
    assert 0 < len(res.models["m"]["unmatched_examples"]) <= 5


def test_f21_in_memory_and_streamed_paths_report_the_same_rows(world):
    off = world["fc"].copy()
    off.loc[off["firm"] == "000004", "firm"] = "999999"
    off.loc[off.index[::7], "prediction"] = np.nan
    path = _write_fc(off, world["tmp"] / "off.parquet", rows_per_group=500)
    a = evaluate_forecasts({"m": off}, world["truth"], verbose=False).models["m"]
    b = evaluate_forecasts({"m": path}, world["truth"], verbose=False).models["m"]
    assert a["path"] is None and b["path"] == str(path)
    for k in ("n_file_rows", "n_unmatched", "unmatched_reasons", "unmatched_examples",
              "n_duplicate", "n_nonfinite_prediction", "n_covered"):
        assert a[k] == b[k], k


def test_f21_validate_warns_about_ids_that_are_not_gvkey_shaped(world, capsys):
    bad = world["fc"].copy()
    bad.loc[5, "firm"] = "nan"
    bad.loc[9, "firm"] = "AAPL"
    path = _write_fc(bad, world["tmp"] / "bad_ids.parquet", rows_per_group=700)

    rc, out, err = _cli(capsys, "validate", path)
    assert rc == 0                                   # a warning: the file is still valid
    assert "with 1 warning(s)" in out
    assert "not a gvkey" in err and "will not match" in err
    assert "'nan'" in err and "'AAPL'" in err
    assert "2 of 2,400 rows" in err

    rc, out, err = _cli(capsys, "validate", world["fc_path"])
    assert rc == 0 and "not a gvkey" not in err and "warning(s)" not in out

    # categorical ids (what SUBMISSION.md recommends writing) are checked too
    from proforma20q.schema import forecast_warnings
    cat = bad.assign(firm=bad["firm"].astype("category"))
    assert any("not a gvkey" in w for w in forecast_warnings(cat))
    assert forecast_warnings(world["fc"]) == []


def test_f21_empty_scored_sample_exits_nonzero(world, capsys):
    off = world["fc"].copy()
    off["origin"] = pd.to_datetime(off["origin"]) + pd.DateOffset(years=20)
    path = _write_fc(off, world["tmp"] / "all_off_grid.parquet")
    out_dir = world["tmp"] / "metrics"

    rc, out, err = _cli(capsys, "evaluate", path, "--truth", world["truth_path"],
                        "--out", out_dir)
    assert rc == 1
    assert "scored sample is empty" in err
    assert "EMPTY" in out and "matched no truth cell" in out
    assert not out_dir.exists()                      # no leaderboard.csv of NaNs left behind

    res = evaluate_forecasts({"m": path}, world["truth"], verbose=False)
    assert res.n_common == 0
    assert any("EMPTY" in w for w in res.warnings)


# --------------------------------------------------------------------------- #
# F22 / F23 -- one partial model silently shrinks every model's sample
# --------------------------------------------------------------------------- #
@pytest.fixture
def partial(world):
    part = world["fc"][world["fc"]["horizon"] <= 2].reset_index(drop=True)
    world["part"] = part
    world["part_path"] = _write_fc(part, world["tmp"] / "partial.parquet")
    return world


def test_f22_partial_model_is_named_and_the_shrunken_sample_is_loud(partial, capsys):
    w = partial
    rc, out, _ = _cli(capsys, "evaluate", w["fc_path"], w["part_path"],
                      "--truth", w["truth_path"])
    assert rc == 0                                   # scoring semantics are unchanged
    n, n_part = w["n_cells"], len(w["part"])
    assert "Coverage by model" in out
    cov = {ln.split()[0]: ln for ln in out.splitlines() if "file row(s)" in ln}
    assert "100.00%" in cov["mine"] and "BINDS" not in cov["mine"]
    assert "40.00%" in cov["partial"] and "BINDS the common sample" in cov["partial"]
    assert f"*** WARNING: the common sample is only 40.00% of the truth grid's scoreable " \
           f"cells ({n_part:,} of {n:,} cells; threshold 99%)" in out
    assert "partial binds it" in out
    # the "invariant holds" line can no longer be read as "the sample is complete"
    assert "says nothing about how LARGE" in out


def test_f22_mask_realignment_line_cannot_be_read_as_scored_coverage(partial, capsys):
    w = partial
    grid = TruthGrid(normalize_columns(w["truth"]))
    npy = w["tmp"] / "all.npy"
    np.save(npy, np.packbits(np.ones(grid.n_cells, dtype=bool)))
    rows = _grid_rows(w["truth"], w["tmp"] / "rows.parquet")

    rc, out, _ = _cli(capsys, "evaluate", w["fc_path"], w["part_path"], "--truth",
                      w["truth_path"], "--sample-mask", npy, "--grid-rows", rows)
    assert rc == 0
    assert "usable" not in out.replace(str(w["tmp"]), "")    # was "100.0000% usable"
    assert "mask REALIGNMENT only" in out
    assert "as a share of the mask" in out
    assert "*** WARNING: the common sample is only 40.00% of the mask" in out
    assert f"{len(w['part']):,} of the mask's {w['n_cells']:,} cell(s) (40.00%)" in out


def test_f22_result_object_carries_coverage_and_the_binding_model(partial):
    w = partial
    res = evaluate_forecasts({"mine": w["fc"], "partial": w["part"]}, w["truth"],
                             verbose=False)
    assert res.invariant_ok
    assert res.models["mine"]["n_covered"] == w["n_cells"]
    assert res.models["mine"]["coverage"] == 1.0
    assert res.models["partial"]["n_covered"] == len(w["part"])
    assert res.models["partial"]["coverage"] == pytest.approx(0.4)
    assert res.sample["binding_model"] == "partial"
    assert res.sample["common_share"] == pytest.approx(0.4)
    assert len(res.warnings) == 1 and "partial binds it" in res.warnings[0]


def test_f22_models_missing_different_cells_no_single_one_binds(world):
    fc = world["fc"]
    a = fc[fc["horizon"] != 1]
    b = fc[fc["horizon"] != 2]
    res = evaluate_forecasts({"a": a, "b": b}, world["truth"], verbose=False)
    assert res.n_common == len(fc) * 3 // 5
    assert res.models["a"]["n_covered"] == res.models["b"]["n_covered"] == len(fc) * 4 // 5
    assert any("No single model accounts for it" in w for w in res.warnings)


def test_f22_threshold_is_configurable_and_silent_above_it(world, capsys):
    fc = world["fc"]
    nearly = fc.drop(index=fc.index[:12])            # 99.5% coverage
    assert evaluate_forecasts({"m": nearly}, world["truth"], verbose=False).warnings == []
    res = evaluate_forecasts({"m": nearly}, world["truth"], min_common_share=0.999,
                             verbose=False)
    assert len(res.warnings) == 1 and "threshold 100%" in res.warnings[0]

    path = _write_fc(nearly, world["tmp"] / "nearly.parquet")
    rc, out, _ = _cli(capsys, "evaluate", path, "--truth", world["truth_path"])
    assert rc == 0 and "WARNING" not in out
    rc, out, _ = _cli(capsys, "evaluate", path, "--truth", world["truth_path"],
                      "--min-common-share", "0.999")
    assert rc == 0 and "*** WARNING: the common sample is only 99.50%" in out


def test_f23_non_finite_predictions_are_counted_per_model(world, capsys):
    holed = world["fc"].copy()
    holed.loc[holed.index[::5], "prediction"] = np.nan       # e.g. unparsed LLM answers
    holed.loc[holed.index[1], "prediction"] = np.inf
    n_bad = len(holed.index[::5]) + 1
    path = _write_fc(holed, world["tmp"] / "llm.parquet")

    rc, out, _ = _cli(capsys, "evaluate", world["fc_path"], path, "--truth",
                      world["truth_path"])
    assert rc == 0
    line = next(ln for ln in out.splitlines()
                if ln.split()[:1] == ["llm"] and "file row(s)" in ln)
    assert f"{n_bad:,} row(s) with a non-finite prediction" in line
    assert "BINDS the common sample" in line

    res = evaluate_forecasts({"mine": world["fc"], "llm": path}, world["truth"],
                             verbose=False)
    assert res.models["llm"]["n_nonfinite_prediction"] == n_bad
    assert res.models["mine"]["n_nonfinite_prediction"] == 0
    assert res.models["llm"]["n_covered"] == world["n_cells"] - n_bad == res.n_common


# --------------------------------------------------------------------------- #
# F24 -- a submission named like a baseline takes the baseline's row
# --------------------------------------------------------------------------- #
@pytest.fixture
def with_baselines(world):
    bdir = world["tmp"] / "forecasts"
    world["bdir"] = bdir
    world["fade"] = _write_fc(forecast_from_truth(world["truth"], noise=0.2, seed=7),
                              bdir / "fade__predictions.parquet")
    world["naive"] = _write_fc(forecast_from_truth(world["truth"], noise=0.3, seed=8),
                               bdir / "naive__predictions.parquet")
    return world


def test_f24_submission_named_like_a_baseline_is_refused(with_baselines, capsys):
    w = with_baselines
    sub = _write_fc(forecast_from_truth(w["truth"], noise=2.0, seed=9),
                    w["tmp"] / "sub" / "fade.parquet")
    rc, out, err = _cli(capsys, "evaluate", sub, "--truth", w["truth_path"],
                        "--against", "baselines", "--baseline-dir", w["bdir"])
    assert rc == 2
    assert "Leaderboard" not in out
    assert str(sub) in err and "'fade'" in err and "Rename" in err
    assert str(w["fade"]) in err                     # the baseline it would have replaced

    # the same name with NO such baseline on disk adds nothing and overwrites
    # nothing, so it is not a collision (it used to exit 2)
    lin = _write_fc(w["fc"], w["tmp"] / "sub" / "linear.parquet")
    rc, out, _ = _cli(capsys, "evaluate", lin, "--truth", w["truth_path"],
                      "--against", "baselines", "--baseline-dir", w["bdir"])
    assert rc == 0 and "Leaderboard" in out

    # without --against baselines the name is just a name
    rc, out, _ = _cli(capsys, "evaluate", sub, "--truth", w["truth_path"])
    assert rc == 0 and "Leaderboard" in out


def test_f24_naming_the_baseline_file_itself_is_not_a_collision(with_baselines, capsys):
    w = with_baselines
    rc, out, _ = _cli(capsys, "evaluate", w["fade"], "--truth", w["truth_path"],
                      "--against", "baselines", "--baseline-dir", w["bdir"])
    assert rc == 0
    assert out.count(str(w["fade"])) == 1


def test_f24_two_files_with_one_stem_are_refused(world, capsys):
    other = _write_fc(world["fc"], world["tmp"] / "elsewhere" / "mine.parquet")
    rc, _, err = _cli(capsys, "evaluate", world["fc_path"], other, "--truth",
                      world["truth_path"])
    assert rc == 2
    assert "'mine'" in err and str(other) in err and str(world["fc_path"]) in err


def test_f24_every_forecast_path_is_printed(with_baselines, capsys):
    w = with_baselines
    rc, out, _ = _cli(capsys, "evaluate", w["fc_path"], "--truth", w["truth_path"],
                      "--against", "baselines", "--baseline-dir", w["bdir"])
    assert rc == 0
    assert "Scoring 3 forecast file(s):" in out
    assert f"mine  <-  {w['fc_path']}" in out
    for name in ("fade", "naive"):
        assert f"{name}  <-  {w[name]}   (reference baseline)" in out
    assert f"Truth: {w['truth_path']}" in out


def test_against_baselines_says_which_baselines_were_added(with_baselines, capsys):
    w = with_baselines
    rc, out, _ = _cli(capsys, "evaluate", w["fc_path"], "--truth", w["truth_path"],
                      "--against", "baselines", "--baseline-dir", w["bdir"])
    assert rc == 0
    line = next(ln for ln in out.splitlines() if ln.startswith("--against baselines"))
    assert str(w["bdir"]) in line and "<name>__predictions.parquet" in line
    assert "added fade, naive" in line and "not found: elasticnet, linear" in line


def test_against_baselines_says_plainly_when_none_is_found(world, capsys):
    empty = world["tmp"] / "no_baselines_here"
    rc, out, _ = _cli(capsys, "evaluate", world["fc_path"], "--truth", world["truth_path"],
                      "--against", "baselines", "--baseline-dir", empty)
    assert rc == 0 and "Leaderboard" in out        # exit code and scores unchanged
    line = next(ln for ln in out.splitlines() if ln.startswith("--against baselines"))
    assert str(empty) in line and "found NONE" in line


# --------------------------------------------------------------------------- #
# F10 -- unreadable forecast: exit 2 and one line, not a traceback
# --------------------------------------------------------------------------- #
def test_f10_unreadable_forecast_exits_2_with_one_line(world, capsys):
    garbage = world["tmp"] / "garbage.parquet"
    garbage.write_bytes(b"this is not a parquet file")
    rc, out, err = _cli(capsys, "evaluate", garbage, "--truth", world["truth_path"])
    assert rc == 2
    assert "Leaderboard" not in out
    assert len(err.strip().splitlines()) == 1
    assert "Cannot score" in err and str(garbage) in err and "Traceback" not in err

    # a readable parquet that is not a forecast is the same precondition failure
    not_fc = world["tmp"] / "not_a_forecast.parquet"
    world["fc"].drop(columns="prediction").to_parquet(not_fc, engine="fastparquet", index=False)
    rc, _, err = _cli(capsys, "evaluate", not_fc, "--truth", world["truth_path"])
    assert rc == 2 and "prediction" in err and len(err.strip().splitlines()) == 1


def _raise_oserror_for(monkeypatch, name):
    """Make fastparquet raise the raw OSError a non-parquet file can produce
    ([Errno 22] on Windows) for one file name; other files read normally."""
    import fastparquet

    real = fastparquet.ParquetFile

    def pf(path, *a, **k):
        if str(path).endswith(name):
            raise OSError(22, "Invalid argument")
        return real(path, *a, **k)

    monkeypatch.setattr(fastparquet, "ParquetFile", pf)


def test_unreadable_file_says_it_is_not_a_parquet_file(world, capsys, monkeypatch):
    bad = world["tmp"] / "text_not_parquet.parquet"
    bad.write_text("hello\n")
    _raise_oserror_for(monkeypatch, "text_not_parquet.parquet")

    rc, _, err = _cli(capsys, "validate", bad)
    assert rc == 2
    assert "not a readable parquet file" in err and str(bad) in err

    rc, out, err = _cli(capsys, "evaluate", bad, "--truth", world["truth_path"])
    assert rc == 2 and "Leaderboard" not in out
    assert "not a readable parquet file" in err and str(bad) in err


def test_f10_missing_forecast_file_exits_2(world, capsys):
    rc, _, err = _cli(capsys, "evaluate", world["tmp"] / "nope.parquet", "--truth",
                      world["truth_path"])
    assert rc == 2
    assert "not found" in err and "nope.parquet" in err

    # --allow-missing keeps meaning what it did: score the readable ones, and say so
    rc, out, _ = _cli(capsys, "evaluate", world["fc_path"], world["tmp"] / "nope.parquet",
                      "--truth", world["truth_path"], "--allow-missing")
    assert rc == 0
    assert "WARNING (allow_missing)" in out and "Scoring 2 forecast file(s)" in out
    assert "Coverage by model" in out and "nope " not in out.split("Coverage by model")[1]


def test_f10_library_error_is_still_a_runtime_error(world):
    with pytest.raises(RuntimeError, match="failed to read"):
        evaluate_forecasts({"bad": world["tmp"] / "nope.parquet"}, world["truth"],
                           verbose=False)
    assert issubclass(ForecastReadError, RuntimeError)


# --------------------------------------------------------------------------- #
# the constraint: no metric value moves
# --------------------------------------------------------------------------- #
def test_metrics_match_an_independent_implementation(world):
    """Strict-common-sample R^2 / MAE / MSE, computed from scratch with a pandas
    join, for a full model next to a partial one with non-finite rows, under a
    mask. The guardrails only count and report; this pins that they do."""
    truth, fc = world["truth"], world["fc"]
    rng = np.random.default_rng(11)
    other = forecast_from_truth(truth, noise=0.8, seed=5)
    other = other[other["horizon"] != 4].reset_index(drop=True)
    other.loc[rng.choice(len(other), 150, replace=False), "prediction"] = np.nan
    keep = rng.random(len(fc)) < 0.7
    mask = fc.loc[keep, KEYS]

    res = evaluate_forecasts({"full": fc, "other": other}, truth, sample_mask=mask,
                             verbose=False)

    long = truth.melt(id_vars=["firm", "origin"], var_name="col", value_name="actual")
    long = long[long["col"].str.contains(r"_t\d+$")]
    long["target"] = long["col"].str.replace(r"_t\d+$", "", regex=True)
    long["horizon"] = long["col"].str.extract(r"_t(\d+)$")[0].astype(int)
    base = truth.melt(id_vars=["firm", "origin"], var_name="col", value_name="base")
    base = base[base["col"].str.endswith("_level_0")]
    base["target"] = base["col"].str.replace("_level_0", "", regex=False)
    j = (mask.merge(long[KEYS + ["actual"]], on=KEYS)
         .merge(base[["firm", "origin", "target", "base"]], on=["firm", "origin", "target"])
         .merge(fc.rename(columns={"prediction": "p_full"}), on=KEYS)
         .merge(other.rename(columns={"prediction": "p_other"}), on=KEYS))
    j = j[np.isfinite(j[["actual", "base", "p_full", "p_other"]]).all(axis=1)]
    assert res.n_common == len(j) > 0

    # R^2 is against the variance of realized changes within each (target,
    # horizon) block, pooled: 1 - sum(ss_res) / sum(block ss_total).
    change = j["actual"] - j["base"]
    ss_tot = change.groupby([j["target"], j["horizon"]]).apply(
        lambda c: ((c - c.mean()) ** 2).sum())
    by_block = res.metrics["by_target_horizon"]
    glob = res.metrics["global"].set_index("model")
    for model, col in (("full", "p_full"), ("other", "p_other")):
        err = (j[col] - j["actual"]).astype(np.float32).astype(np.float64)
        assert glob.loc[model, "n_complete"] == len(j)
        np.testing.assert_allclose(glob.loc[model, "mae"], err.abs().mean(), rtol=1e-6)
        np.testing.assert_allclose(glob.loc[model, "mse"], (err ** 2).mean(), rtol=1e-6)
        blk = by_block[by_block["model"] == model].set_index(["target", "horizon"])
        ss_res = (err ** 2).groupby([j["target"], j["horizon"]]).sum()
        np.testing.assert_allclose(blk.loc[ss_res.index, "r2"].to_numpy(),
                                   (1.0 - ss_res / ss_tot).to_numpy(), rtol=1e-6)
    # per-model coverage is the model's own finite cells inside the mask
    assert res.models["full"]["n_covered"] == int(keep.sum())
    assert res.models["other"]["n_covered"] == len(j)
    assert res.sample["binding_model"] == "other"


# --------------------------------------------------------------------------- #
# review fixes on the guardrails
# --------------------------------------------------------------------------- #
def test_fix1_validate_does_not_warn_about_ids_that_canonicalise_to_a_gvkey(world, capsys):
    ok = world["fc"].copy()
    ok["firm"] = ok["firm"].astype(str)
    firms = sorted(ok["firm"].unique())[:3]
    spell = {firms[0]: firms[0] + ".0", firms[1]: firms[1].zfill(8), firms[2]: " " + firms[2]}
    ok["firm"] = ok["firm"].replace(spell)
    path = _write_fc(ok, world["tmp"] / "spelled.parquet")
    rc, out, err = _cli(capsys, "validate", path)
    assert rc == 0 and "not a gvkey" not in err and "warning(s)" not in out
    from proforma20q.schema import forecast_warnings, non_gvkey_firm_ids
    assert non_gvkey_firm_ids(ok["firm"]) == (0, [])
    assert not any("gvkey" in w for w in forecast_warnings(ok))


def test_fix1_examples_are_capped_at_five_across_row_groups(world, capsys):
    bad = world["fc"].copy()
    bad["firm"] = bad["firm"].astype(str)
    for i in range(9):
        bad.loc[i * 100, "firm"] = f"TICK{i}"
    path = _write_fc(bad, world["tmp"] / "many_bad.parquet", rows_per_group=300)
    rc, _, err = _cli(capsys, "validate", path)
    assert rc == 0 and "9 of" in err
    assert err.count("'TICK") == 5


def test_fix2_directory_forecast_reaches_the_reader(world, capsys):
    d = world["tmp"] / "dataset_dir"
    d.mkdir()
    rc, _, err = _cli(capsys, "evaluate", d, "--truth", world["truth_path"])
    assert "Forecast file not found" not in err          # it used to be refused here
    assert rc == 2 and "Cannot score" in err


def test_fix4_sample_line_says_what_the_count_is(world):
    res = evaluate_forecasts({"m": world["fc"]}, world["truth"], verbose=False,
                             sample_mask=world["fc"][world["fc"]["horizon"] == 1][KEYS])
    line = res.sample_line()
    assert "finite truth and a finite baseline" in line and "a finite truth value" not in line


def test_fix4_sample_line_and_warnings_print_once(partial, capsys):
    w = partial
    rc, out, _ = _cli(capsys, "evaluate", w["fc_path"], w["part_path"],
                      "--truth", w["truth_path"])
    assert rc == 0
    assert out.count("Scored sample:") == 1
    assert out.count("*** WARNING: the common sample is only") == 1
    assert out.count("Coverage by model") == 1


def test_fix4_library_verbose_still_prints_the_report(world, capsys):
    capsys.readouterr()
    evaluate_forecasts({"m": world["fc"]}, world["truth"], verbose=True)
    assert "Scored sample:" in capsys.readouterr().out


def test_fix4_unmatched_reasons_can_exceed_the_row_count_and_the_output_says_so(world, capsys):
    bad = world["fc"].copy()
    bad["firm"] = bad["firm"].astype(str)
    bad.loc[5, "firm"] = "nan"
    path = _write_fc(bad, world["tmp"] / "unmatched.parquet")
    rc, out, _ = _cli(capsys, "evaluate", path, "--truth", world["truth_path"])
    assert rc == 0
    assert "matched no truth cell and were NOT scored" in out
    assert "a row can have several reasons" in out


def test_fix4_mask_is_grid_aligned_with_grid_rows_prints_a_precedence_note(reordered, capsys):
    r = reordered
    rc, out, _ = _cli(capsys, "evaluate", r["fc_path"], "--truth", r["mine_path"],
                      "--sample-mask", r["npy"], "--grid-rows", r["rows_path"],
                      "--mask-is-grid-aligned")
    assert rc == 0
    assert "--grid-rows takes precedence" in out
    rc, out, _ = _cli(capsys, "evaluate", r["fc_path"], "--truth", r["mine_path"],
                      "--sample-mask", r["npy"], "--grid-rows", r["rows_path"])
    assert rc == 0 and "takes precedence" not in out


def test_fix4_low_share_with_full_coverage_blames_mask_cells_off_the_grid(world):
    on = world["fc"][world["fc"]["horizon"] == 1][KEYS]
    off = on.assign(origin=pd.to_datetime(on["origin"]) + pd.DateOffset(years=20))
    mask = pd.concat([on, off], ignore_index=True)
    res = evaluate_forecasts({"m": world["fc"]}, world["truth"], sample_mask=mask,
                             verbose=False)
    assert res.models["m"]["n_covered"] == res.sample["n_scoreable"] == len(on)
    msg = next(w for w in res.warnings if "the common sample is only" in w)
    assert "absent from this build's grid" in msg
    assert f"only {len(on):,} of the mask's {len(mask):,} cells are on it" in msg
    assert "binds it" not in msg
