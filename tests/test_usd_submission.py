"""Dollar forecasts -> a submission (``proforma20q.usd``), and the transform
arguments it rests on.

The conversion's whole risk is that a wrong one is silent: the output is a
schema-valid file of plausible z-scores either way. So the anchor here is the
round trip -- REALIZED dollar values, converted, must be the truth file's
regularized targets -- run on a real (synthetic) build whose statistics and
size proxy vary by quarter, so that reading either at the wrong quarter fails.
The rest pins what the helper refuses, what it counts and what it warns about.

Synthetic data only.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fixtures import synthetic_raw

import proforma20q
from proforma20q import usd
from proforma20q.baselines import predict_naive
from proforma20q.baselines.common import load_tabular
from proforma20q.baselines.naive import seasonal_lag
from proforma20q.build import _computed_definitions, _regularize, _ytd_bases, build
from proforma20q.config import pf_full_targets
from proforma20q.schema import (
    SubmissionError,
    forecast_warnings,
    read_forecast,
    validate_forecast,
    write_forecast_blocks,
)
from proforma20q.transforms import de_regularize, regularize, transform

ROOT = Path(__file__).resolve().parents[1]
TAG = "usd"
SUFFIX = f"pf_full__{TAG}"
BASE = pd.Period("1969Q4", freq="Q")          # the tuple view's integer-quarter origin


# ---------------------------------------------------------------------------
# A real build on the synthetic panel
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("usd_build")
    raw_path = tmp / "compustat_fundq.parquet"
    synthetic_raw().to_parquet(raw_path, engine="fastparquet", index=False)
    build(raw_path, tmp / "processed", dataset_tag=TAG, verbose=False)
    return tmp / "processed"


@pytest.fixture(scope="module")
def tuple_values(built):
    """The tuple view as (gvkey, account name, calendar quarter) -> USD millions."""
    tup = pd.read_parquet(built / f"tuple_test__{SUFFIX}.parquet", engine="fastparquet")
    acc = pd.read_csv(built / f"account_id_map__{SUFFIX}.csv")
    fm = pd.read_csv(built / f"firm_id_map__{SUFFIX}.csv", dtype={"firm_id": str})
    tup = tup.rename(columns={"firm_id": "firm_id_int"}).merge(fm, on="firm_id_int")
    tup = tup.merge(acc, on="account_id")
    tup["q"] = [BASE + int(q) for q in tup["quarter"]]
    return tup.set_index(["firm_id", "account_name", "q"])["value"]


def _truth(built, cols):
    return pd.read_parquet(built / f"tabular_test__{SUFFIX}.parquet", engine="fastparquet",
                           columns=["firm_id", "quarter"] + list(cols))


def _dollars(truth, tuple_values, target, horizon, shift=None):
    """Dollar frame for every test origin: the tuple view's value of ``target``
    at origin + ``shift`` (default: the realized value, shift = horizon)."""
    shift = horizon if shift is None else shift
    at = truth["quarter"].dt.to_period("Q") + shift
    idx = pd.MultiIndex.from_arrays([truth["firm_id"], [target] * len(truth), at])
    return pd.DataFrame({
        "firm": truth["firm_id"].to_numpy(), "target": target,
        "origin": truth["quarter"].to_numpy(), "horizon": horizon,
        "prediction_musd": tuple_values.reindex(idx).to_numpy(),
    })


def test_round_trip_reproduces_the_truth_file(built):
    """The self-test: every realized dollar value, converted, is the truth
    file's regularized target -- 10 items (three de-cumulated from a
    year-to-date source, two computed) x every horizon the fixture has."""
    r = usd.round_trip_check(built, TAG)
    assert r["ok"], r
    assert r["n_compared"] > 20_000 and r["n_targets"] == 10
    assert r["n_not_reproduced"] == 0 and r["n_over_tol"] == 0
    assert r["max_abs_err"] <= 5e-7            # one float32 step at the clamp
    print(f"round trip: {r['n_compared']:,} cells, max |err| = {r['max_abs_err']:.3g}")


def test_round_trip_fails_when_the_rule_is_wrong(built, monkeypatch):
    """The check must be able to fail. A size proxy measured one quarter late
    -- the smallest version of 'deflated at the wrong quarter' -- is caught."""
    real = usd.load_origin_scale

    def one_quarter_late(*a, **k):
        sc = real(*a, **k)
        sc["quarter"] = (sc["quarter"].dt.to_period("Q") - 1).dt.to_timestamp(how="end")
        return sc

    monkeypatch.setattr(usd, "load_origin_scale", one_quarter_late)
    r = usd.round_trip_check(built, TAG)
    assert not r["ok"] and r["n_over_tol"] > 0.5 * r["n_compared"]


@pytest.mark.parametrize("target,horizon", [("revtq", 1), ("oancfq", 3), ("fcfq", 4),
                                            ("atq", 8)])
def test_realized_dollars_convert_to_the_truth(built, tuple_values, target, horizon):
    """The same statement without ``round_trip_check``: dollars assembled here,
    converted by the public one-call function, compared cell by cell."""
    truth = _truth(built, [f"{target}_t{horizon}"])
    fc = _dollars(truth, tuple_values, target, horizon)
    out, report = usd.usd_to_submission(fc, built, tag=TAG, return_report=True)
    want = truth[f"{target}_t{horizon}"].to_numpy()
    got = out["prediction"].to_numpy().astype(np.float32)
    have = np.isfinite(want)
    assert have.sum() > 100
    np.testing.assert_allclose(got[have], want[have], rtol=0, atol=5e-7)
    assert list(out.columns) == ["firm", "target", "origin", "horizon", "prediction"]
    assert report.n_rows == len(fc) and report.n_no_scale == 0 and report.n_no_stats == 0
    # origins too close to the end of the panel have no realized value yet
    assert report.n_nonfinite_input == int(fc["prediction_musd"].isna().sum())
    assert not validate_forecast(out, strict=False)
    assert not forecast_warnings(out[out["prediction"].notna()])


def test_a_dollar_seasonal_naive_is_the_shipped_naive_baseline(built, tuple_values):
    """A seasonal random walk built in dollars -- the value of the same fiscal
    quarter at or before the origin -- converts to exactly the shipped ``naive``
    baseline: the two differ only in which space the level was carried in."""
    targets = ["revtq", "oancfq", "gpq"]
    path = built / f"tabular_test__{SUFFIX}.parquet"
    truth = pd.read_parquet(path, engine="fastparquet", columns=["firm_id", "quarter"])
    shipped = predict_naive(load_tabular(path), targets).set_index(["target", "horizon"])
    conv = usd.UsdConverter.from_build(built, TAG)
    for t in targets:
        for h in (1, 2, 3, 4, 7):
            fc = _dollars(truth, tuple_values, t, h, shift=-seasonal_lag(h))
            got = conv.convert(fc)["prediction"].to_numpy().astype(np.float32)
            want = shipped.loc[(t, h), "prediction"].to_numpy()
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, want, rtol=0, atol=5e-7)


def test_statistics_and_deflator_are_read_at_the_origin(built, tuple_values):
    """Relabelling each forecast with the quarter being FORECAST (the F13
    mistake: deflator and statistics at the target quarter) still converts
    without error -- and misses the truth. Only the documentation can stop it,
    so this pins that the fixture would notice."""
    h = 4
    truth = _truth(built, [f"revtq_t{h}"])
    fc = _dollars(truth, tuple_values, "revtq", h)
    fc["origin"] = (fc["origin"].dt.to_period("Q") + h).dt.to_timestamp(how="end")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", usd.UsdConversionWarning)
        got = usd.usd_to_submission(fc, built, tag=TAG)["prediction"].to_numpy()
    want = truth[f"revtq_t{h}"].to_numpy()
    both = np.isfinite(got) & np.isfinite(want)
    assert both.sum() > 100
    assert np.median(np.abs(got[both] - want[both])) > 1e-3


# ---------------------------------------------------------------------------
# Hand-sized inputs: statistics and a size proxy that differ at every quarter
# ---------------------------------------------------------------------------
QUARTERS = pd.period_range("2010Q1", "2012Q4", freq="Q")
ITEMS = ("revtq", "atq", "capxq", "niq")


def _stats() -> pd.DataFrame:
    return pd.DataFrame([
        {"feature": f, "quarter": q.to_timestamp(how="end"), "k": 2.0 + i,
         "mu": 0.10 + 0.05 * j, "sigma": 1.50 - 0.02 * j}
        for i, f in enumerate(ITEMS) for j, q in enumerate(QUARTERS)])


def _scale() -> pd.DataFrame:
    return pd.DataFrame([
        {"firm": firm, "quarter": q.to_timestamp(how="end"), "scale": base * (1 + 0.25 * j)}
        for firm, base in (("001045", 800.0), ("002000", 50.0))
        for j, q in enumerate(QUARTERS)])


def _fc(**over) -> pd.DataFrame:
    row = {"firm": "001045", "target": "revtq", "origin": pd.Timestamp("2010-03-31"),
           "horizon": 4, "prediction_musd": 120.0}
    n = max([len(v) for v in over.values() if isinstance(v, (list, tuple, np.ndarray))] or [1])
    return pd.DataFrame({k: (list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v] * n)
                         for k, v in {**row, **over}.items()})


@pytest.fixture
def conv():
    return usd.UsdConverter(_stats(), _scale())


def test_the_rule_on_one_cell(conv):
    """z = (asinh(k * v / S_origin) - mu_origin) / sigma_origin, by hand. The
    origin is 2010Q1 (S = 800, mu = 0.10, sigma = 1.50); the quarter being
    forecast, 2011Q1, has S = 1600, mu = 0.30, sigma = 1.42 and must not be read."""
    z = conv.convert(_fc())["prediction"].iloc[0]
    assert z == pytest.approx((np.arcsinh(2.0 * 120.0 / 800.0) - 0.10) / 1.50, abs=1e-12)
    assert z == pytest.approx(0.1304487, abs=1e-7)
    at_target_quarter = (np.arcsinh(2.0 * 120.0 / 1600.0) - 0.30) / 1.42
    assert abs(z - at_target_quarter) > 0.2


def test_the_clamp_is_applied(conv):
    out = conv.convert(_fc(prediction_musd=[1e9, -1e9, 120.0]))
    assert out["prediction"].tolist()[:2] == [6.0, -6.0]
    assert conv.report.n_clipped == 2 and conv.report.n_converted == 3


def test_origin_may_be_a_period_a_timestamp_or_a_date_string(conv):
    a = conv.convert(_fc(origin=pd.Timestamp("2010-03-31")))["prediction"].iloc[0]
    b = conv.convert(_fc(origin=pd.Period("2010Q1", freq="Q")))["prediction"].iloc[0]
    c = conv.convert(_fc(origin="2010-03-31"))["prediction"].iloc[0]
    d = conv.convert(_fc(origin=pd.Period("2010Q1").to_timestamp(how="end")))["prediction"].iloc[0]
    assert a == b == c == d


def test_firm_ids_match_with_or_without_zero_padding(conv):
    a = conv.convert(_fc(firm="001045"))["prediction"].iloc[0]
    b = conv.convert(_fc(firm="1045"))["prediction"].iloc[0]
    assert a == b and np.isfinite(a)


def test_firm_ids_agree_with_the_evaluators_canonicalisation(conv):
    """int, zero-padded string and float-like string are one firm, as in
    ``truth_grid.canon_firm_ids`` (the evaluator's own function)."""
    from proforma20q.truth_grid import canon_firm_ids
    ids = [1045, "001045", "1045.0", " 1045 ", 1045.0]
    assert len(set(usd._firm_keys(ids))) == 1
    assert list(usd._firm_keys(["ABC", "nan"])) == ["ABC", "nan"]
    assert set(canon_firm_ids(pd.Series(ids[:3], dtype=object)).tolist()) == {1045}
    out = conv.convert(_fc(firm=ids))["prediction"]
    assert np.isfinite(out).all() and out.nunique() == 1
    assert conv.report.n_no_scale == 0


def test_a_nan_mu_or_sigma_is_counted_and_warned():
    st = _stats()
    bad = (st["feature"] == "revtq") & (st["quarter"] == QUARTERS[0].to_timestamp(how="end"))
    st.loc[bad, "sigma"] = np.nan
    c = usd.UsdConverter(st, _scale())
    with pytest.warns(usd.UsdConversionWarning, match="NaN mean or standard deviation"):
        out = c.convert(_fc(prediction_musd=[120.0, 130.0]))
    assert out["prediction"].isna().all()
    assert c.report.n_nan_stats == 2 and c.report.n_no_stats == 0
    # finite statistics: no such warning, output unchanged
    ok = usd.UsdConverter(_stats(), _scale())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z = ok.convert(_fc())["prediction"].iloc[0]
    assert ok.report.n_nan_stats == 0 and np.isfinite(z)


def test_missing_scale_at_the_origin_is_nan_and_counted():
    """An unknown firm, and a known firm at a quarter the table does not have."""
    sc = _scale()
    q2 = QUARTERS[1].to_timestamp(how="end")
    conv = usd.UsdConverter(_stats(), sc[~((sc["firm"] == "001045") & (sc["quarter"] == q2))])
    fc = _fc(firm=["001045", "009999", "001045"],
             origin=[pd.Timestamp("2010-03-31")] * 2 + [pd.Timestamp("2010-06-30")])
    with pytest.warns(usd.UsdConversionWarning, match="no usable size proxy"):
        out = conv.convert(fc)
    assert np.isfinite(out["prediction"].iloc[0])
    assert out["prediction"].iloc[1:].isna().all()
    assert conv.report.n_no_scale == 2 and conv.report.n_converted == 1
    assert len(out) == 3                       # rows are kept, keyed, with a NaN


def test_non_positive_scale_is_no_scale():
    sc = _scale()
    sc.loc[sc["quarter"] == sc["quarter"].min(), "scale"] = [0.0, -5.0]
    c = usd.UsdConverter(_stats(), sc)
    with pytest.warns(usd.UsdConversionWarning):
        out = c.convert(_fc(firm=["001045", "002000"]))
    assert out["prediction"].isna().all() and c.report.n_no_scale == 2


def test_an_origin_quarter_without_statistics_is_nan_not_a_neighbour(conv):
    """The LLM harness borrows the nearest quarter's statistics; the build has
    none there and so no truth, so the conversion does not invent one."""
    st = _stats()
    st = st[st["quarter"] != QUARTERS[1].to_timestamp(how="end")]
    c = usd.UsdConverter(st, _scale())
    with pytest.warns(usd.UsdConversionWarning, match="no regularization statistics"):
        out = c.convert(_fc(origin=[pd.Timestamp("2010-03-31"), pd.Timestamp("2010-06-30")]))
    assert np.isfinite(out["prediction"].iloc[0]) and np.isnan(out["prediction"].iloc[1])
    assert c.report.n_no_stats == 1


def test_non_finite_dollars_are_counted(conv):
    out = conv.convert(_fc(prediction_musd=[np.nan, np.inf, 120.0]))
    assert out["prediction"].isna().tolist() == [True, True, False]
    assert conv.report.n_nonfinite_input == 2


# -- refusals -----------------------------------------------------------------
def test_unknown_target_is_refused(conv):
    with pytest.raises(SubmissionError, match="oancfy"):
        conv.convert(_fc(target=["revtq", "oancfy"]))


def test_a_bare_quarter_column_is_refused(conv):
    """F14. ``quarter`` is the origin in a submission and the realized quarter
    in the dollar truth panel; the converter will not guess."""
    fc = _fc().rename(columns={"origin": "quarter"})
    with pytest.raises(SubmissionError, match="explicit `origin`") as e:
        conv.convert(fc)
    assert "ambiguous" in str(e.value)


def test_quarter_alongside_an_explicit_origin_is_fine(conv):
    fc = _fc()
    fc["quarter"] = pd.Timestamp("2011-03-31")          # e.g. the realized quarter
    assert np.isfinite(conv.convert(fc)["prediction"].iloc[0])


def test_forma_style_firm_and_horizon_aliases_are_accepted(conv):
    fc = _fc().rename(columns={"firm": "firm_id", "horizon": "forecast_horizon"})
    out = conv.convert(fc)
    assert list(out.columns) == ["firm", "target", "origin", "horizon", "prediction"]


def test_target_quarter_must_be_origin_plus_horizon_calendar_quarters(conv):
    ok = _fc()
    ok["target_quarter"] = pd.Timestamp("2011-03-31")
    assert np.isfinite(conv.convert(ok)["prediction"].iloc[0])
    bad = _fc()
    bad["target_quarter"] = pd.Timestamp("2011-06-30")   # five quarters on, horizon 4
    with pytest.raises(SubmissionError, match="calendar quarters"):
        conv.convert(bad)


def test_a_sigma_column_is_refused(conv):
    fc = _fc()
    fc["sigma"] = 15.0
    with pytest.raises(SubmissionError, match="standard deviation in dollars"):
        conv.convert(fc)


def test_a_prediction_column_is_not_taken_for_dollars(conv):
    fc = _fc().rename(columns={"prediction_musd": "prediction"})
    with pytest.raises(SubmissionError, match="prediction_musd") as e:
        conv.convert(fc)
    assert "already" in str(e.value)
    assert np.isfinite(conv.convert(fc, value_col="prediction")["prediction"].iloc[0])


@pytest.mark.parametrize("h", [0, 21, 2.5, None])
def test_horizon_out_of_range_is_refused(conv, h):
    with pytest.raises(SubmissionError, match="horizon"):
        conv.convert(_fc(horizon=[h, 1]))


def test_null_keys_are_refused(conv):
    with pytest.raises(SubmissionError, match="null"):
        conv.convert(_fc(firm=["001045", None]))


def test_duplicate_scale_rows_are_refused():
    sc = pd.concat([_scale(), _scale().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        usd.UsdConverter(_stats(), sc)


def test_duplicate_statistics_rows_are_refused():
    st = pd.concat([_stats(), _stats().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        usd.UsdConverter(st, _scale())


def test_inputs_must_come_from_somewhere():
    with pytest.raises(ValueError, match="processed build directory"):
        usd.usd_to_submission(_fc(), reg_stats=_stats())


# -- sanity warnings ----------------------------------------------------------
def _plausible(n=60, seed=0) -> pd.DataFrame:
    """Forecasts of the right order of magnitude for a firm with S ~ 800-3000."""
    rng = np.random.default_rng(seed)
    origins = [q.to_timestamp(how="end") for q in QUARTERS[:6]]
    rows = []
    for i in range(n):
        o = origins[i % len(origins)]
        rows += [
            {"target": "revtq", "prediction_musd": 200.0 * rng.lognormal(0, 0.2)},
            {"target": "atq", "prediction_musd": 900.0 * rng.lognormal(0, 0.2)},
            {"target": "capxq", "prediction_musd": 12.0 * rng.lognormal(0, 0.3)},
            {"target": "niq", "prediction_musd": 15.0 * rng.standard_normal()},
        ]
        for r in rows[-4:]:
            r |= {"firm": "001045", "origin": o, "horizon": 1 + i % 20}
    return pd.DataFrame(rows)


def test_plausible_millions_raise_no_warning(conv):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = conv.convert(_plausible())
    assert np.isfinite(out["prediction"]).all() and not conv.report.problems()


def test_values_in_thousands_warn(conv):
    fc = _plausible()
    fc["prediction_musd"] *= 1_000.0
    with pytest.warns(usd.UsdConversionWarning, match="not in USD millions") as rec:
        out = conv.convert(fc)
    assert "units_large" in conv.report.problems()
    assert len([w for w in rec if "not in USD millions" in str(w.message)]) == 1
    # ... and the result still validates: this is why it has to be a warning here.
    assert not validate_forecast(out, strict=False) and not forecast_warnings(out)


def test_values_in_billions_warn_through_total_assets(conv):
    fc = _plausible()
    fc["prediction_musd"] /= 1_000.0
    with pytest.warns(usd.UsdConversionWarning, match="billions"):
        conv.convert(fc)
    assert "units_small" in conv.report.problems()
    assert "units_large" not in conv.report.problems()


def test_flipped_outflow_sign_warns(conv):
    fc = _plausible()
    fc.loc[fc["target"] == "capxq", "prediction_musd"] *= -1.0
    with pytest.warns(usd.UsdConversionWarning, match="capxq 100% negative"):
        conv.convert(fc)
    # a signed item being negative is not a finding
    assert list(conv.report.problems()) == ["sign"]


def test_a_warning_is_raised_once_per_converter_not_once_per_block(conv):
    fc = _plausible()
    fc["prediction_musd"] *= 1_000.0
    with pytest.warns(usd.UsdConversionWarning) as rec:
        for _ in range(3):
            conv.convert(fc)
    assert len(rec) == 1
    assert conv.report.n_rows == 3 * len(fc)
    assert "WARNING" in conv.report.summary()


# -- block-wise ----------------------------------------------------------------
def test_blocks_compose_with_write_forecast_blocks(tmp_path):
    """The full-coverage path: (target, horizon) blocks in, row-groups out, and
    nothing is converted until the writer pulls it."""
    fc = _plausible(n=40)
    pulled = []

    def blocks():
        for (t, h), g in fc.groupby(["target", "horizon"], sort=True):
            pulled.append((t, h))
            yield g

    conv = usd.UsdConverter(_stats(), _scale())
    it = usd.iter_usd_to_submission(blocks(), converter=conv)
    assert pulled == [] and conv.report.n_rows == 0          # lazy
    n = write_forecast_blocks(it, tmp_path / "blocks.parquet")
    assert n == len(fc) == conv.report.n_rows and len(pulled) > 4

    whole = usd.usd_to_submission(fc, reg_stats=_stats(), scale=_scale(),
                                  out=tmp_path / "whole.parquet")
    key = ["firm", "target", "origin", "horizon"]
    a = read_forecast(tmp_path / "blocks.parquet").sort_values(key, ignore_index=True)
    b = read_forecast(tmp_path / "whole.parquet").sort_values(key, ignore_index=True)
    pd.testing.assert_frame_equal(a, b)
    assert a["prediction"].dtype == np.float32
    np.testing.assert_allclose(
        b["prediction"], whole.sort_values(key)["prediction"].astype(np.float32))


def test_convert_blocks_is_the_same_iterator(conv):
    fc = _plausible(n=10)
    parts = list(conv.convert_blocks(g for _, g in fc.groupby("target")))
    assert sum(len(p) for p in parts) == len(fc) and len(parts) == 4


def test_an_empty_block_converts_to_an_empty_block(conv):
    out = conv.convert(_plausible(n=2).iloc[:0])
    assert len(out) == 0 and list(out.columns)[-1] == "prediction"
    assert conv.report.n_rows == 0 and not conv.report.problems()


def test_categorical_keys_are_kept(conv):
    fc = _plausible(n=10)
    fc["firm"] = fc["firm"].astype("category")
    fc["target"] = fc["target"].astype("category")
    out = conv.convert(fc)
    assert isinstance(out["target"].dtype, pd.CategoricalDtype)
    assert np.isfinite(out["prediction"]).all()


# -- the LLM track converts by the same rule ------------------------------------
def test_agrees_with_the_llm_tracks_conversion(tmp_path):
    """``llm.score.reg_value`` is the LLM track's dollars -> z. The two paths
    share the statistics lookup and the size proxy (the tuple view's ``scale``
    at the origin) and differ only by the harness's ``sigma + 1e-8``."""
    from llm_synth import TAG as LLM_TAG
    from llm_synth import write_build

    from proforma20q.llm.score import RegStatLookup, reg_value

    proc, _tup = write_build(tmp_path / "proc", n_firms=12)
    scale = usd.load_origin_scale(proc, LLM_TAG)
    assert list(scale.columns) == ["firm", "quarter", "scale"]
    assert scale["firm"].str.fullmatch(r"\d{6}").all()
    conv = usd.UsdConverter.from_build(proc, LLM_TAG)
    reg = RegStatLookup.from_parquet(
        proc / f"regularization_stats__pf_full__{LLM_TAG}.parquet")

    rng = np.random.default_rng(5)
    pick = scale.sample(200, random_state=1).reset_index(drop=True)
    fc = pd.DataFrame({
        "firm": pick["firm"], "target": rng.choice(["revtq", "niq", "atq", "capxq"], len(pick)),
        "origin": pick["quarter"], "horizon": rng.integers(1, 21, len(pick)),
        "prediction_musd": pick["scale"] * rng.standard_normal(len(pick)) * 3.0,
    })
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", usd.UsdConversionWarning)
        got = conv.convert(fc)["prediction"].to_numpy()
    want = np.array([reg_value(v, s, *reg.get(t, o)) for v, s, t, o in
                     zip(fc["prediction_musd"], pick["scale"], fc["target"], fc["origin"])])
    assert np.isfinite(want).all() and (np.abs(want) < 6).any()
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-7)


def test_regstatlookup_nearest_fallback_is_unchanged_by_default():
    from proforma20q.llm.score import RegStatLookup

    reg = RegStatLookup(_stats())
    beyond = pd.Timestamp("2013-06-30")
    assert reg.get("revtq", beyond) == reg.get("revtq", QUARTERS[-1].to_timestamp(how="end"))
    assert reg.get("revtq", beyond, nearest=False) is None
    assert reg.get("revtq", pd.Timestamp("2010-03-31"), nearest=False) == (2.0, 0.10, 1.50)


# ---------------------------------------------------------------------------
# Package surface
# ---------------------------------------------------------------------------
def test_exported_from_the_package():
    assert proforma20q.usd_to_submission is usd.usd_to_submission
    assert proforma20q.iter_usd_to_submission is usd.iter_usd_to_submission
    assert {"usd_to_submission", "iter_usd_to_submission"} <= set(proforma20q.__all__)
    with pytest.raises(AttributeError):
        proforma20q.no_such_name


def test_importing_the_package_stays_light():
    """The export is resolved on first use; ``import proforma20q`` must not
    start importing pandas and the LLM track."""
    code = ("import sys, proforma20q; "
            "assert 'proforma20q.usd' not in sys.modules and 'pandas' not in sys.modules; "
            "from proforma20q import usd_to_submission; "
            "assert 'proforma20q.usd' in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT / "src"))


# ---------------------------------------------------------------------------
# transforms: what `k` is (F12)
# ---------------------------------------------------------------------------
def _arrays(n=500, seed=3):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n) * 400.0                 # USD millions
    scale = rng.lognormal(6, 1.5, n)                   # size proxy, USD millions
    k_item = rng.choice([0.5, 2.0, 37.0], n)           # per-item asinh constants
    mu = rng.normal(0.1, 0.3, n)
    sigma = rng.uniform(0.4, 2.0, n)
    return v, scale, k_item, mu, sigma


def test_default_numerics_are_bit_for_bit_the_port():
    """No argument added here may move an existing number."""
    v, scale, k, mu, sigma = _arrays()
    r = v / scale
    assert np.array_equal(transform(r, k), np.arcsinh(r * k))
    assert np.array_equal(regularize(r, k, mu, sigma), (np.arcsinh(r * k) - mu) / (sigma + 1e-8))
    z = regularize(r, k, mu, sigma)
    assert np.array_equal(de_regularize(z, k, mu, sigma),
                          np.sinh(z * sigma + mu) / (k + 1e-8))
    assert transform(np.sinh(2.0), 1.0) == np.arcsinh(np.sinh(2.0))      # scalars too


def test_scale_argument_is_k_item_over_scale():
    """The two documented ways to pass dollars agree: ``k = k_item / scale``,
    or ``k = k_item`` with ``scale=``."""
    v, scale, k, mu, sigma = _arrays()
    a = regularize(v, k, mu, sigma, scale=scale)
    b = regularize(v, k / scale, mu, sigma)
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    assert a.shape == v.shape
    # broadcasting: one item's constants against a column of firms
    c = regularize(v, 2.0, 0.1, 1.5, scale=scale)
    np.testing.assert_allclose(c, (np.arcsinh(2.0 * v / scale) - 0.1) / (1.5 + 1e-8),
                               rtol=1e-12)


def test_statistics_k_alone_on_dollars_is_not_the_regularized_value():
    """The call the old docstring invited. It returns finite numbers of the
    wrong space, which is why the docstring now says what ``k`` must be."""
    v, scale, k, mu, sigma = _arrays()
    wrong = regularize(v, k, mu, sigma)
    right = regularize(v, k, mu, sigma, scale=scale, clip=6.0)
    assert np.isfinite(wrong).all()
    assert np.median(np.abs(wrong - right)) > 1.0
    assert np.abs(wrong).max() > 6.0 >= np.abs(right).max()


def test_clip_and_eps_reproduce_the_builds_own_arithmetic():
    v, scale, k, mu, sigma = _arrays()
    for k_item in (0.5, 37.0):
        mine = regularize(v, k_item, mu, sigma, scale=scale, clip=6.0, eps=0)
        assert np.array_equal(mine, _regularize(v, scale, k_item, mu, sigma, 6.0))
    assert np.abs(regularize(v * 1e6, k, mu, sigma, scale=scale, clip=6.0)).max() == 6.0
    unclipped = regularize(v * 1e6, k, mu, sigma, scale=scale)
    assert np.abs(unclipped).max() > 6.0


def test_unusable_scale_is_nan_not_a_number():
    z = regularize(np.array([1.0, 1.0, 1.0, 1.0]), 2.0, 0.0, 1.0,
                   scale=np.array([0.0, -3.0, np.nan, 10.0]))
    assert np.isnan(z[:3]).all() and np.isfinite(z[3])


def test_de_regularize_inverts_with_a_scale():
    v, scale, k, mu, sigma = _arrays()
    z = regularize(v, k, mu, sigma, scale=scale, eps=0)
    back = de_regularize(z, k, mu, sigma, scale=scale)
    np.testing.assert_allclose(back, v, rtol=1e-6, atol=1e-6)
    # The size-folded form k = k_item / scale divides by (k_item / scale + 1e-8):
    # the epsilon the docstring warns about, which grows with the firm's size.
    folded = de_regularize(z, k / scale, mu, sigma)
    np.testing.assert_allclose(folded * (k + 1e-8 * scale) / (k + 1e-8), back, rtol=1e-12)
    assert np.abs(folded / back - 1).max() > 1e-5


# ---------------------------------------------------------------------------
# scripts/build_usd_truth.py: an unambiguous name for the realized quarter (F14)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def usd_truth():
    spec = importlib.util.spec_from_file_location(
        "build_usd_truth", ROOT / "scripts" / "build_usd_truth.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pull() -> pd.DataFrame:
    raw = synthetic_raw(n_firms=3, start="2010Q1", end="2011Q4")
    return raw.assign(indfmt="INDL", datafmt="STD", consol="C", popsrc="D")


def test_truth_panel_can_name_the_realized_quarter_unambiguously(usd_truth):
    default = usd_truth.build_usd_truth(_pull(), targets=["revtq", "oancfq"])
    named = usd_truth.build_usd_truth(_pull(), targets=["revtq", "oancfq"],
                                      quarter_col="target_quarter")
    assert list(default.columns) == ["firm_id", "quarter", "target", "actual_musd"]
    assert list(named.columns) == ["firm_id", "target_quarter", "target", "actual_musd"]
    pd.testing.assert_frame_equal(default, named.rename(columns={"target_quarter": "quarter"}))


def test_a_frame_keyed_like_the_truth_panel_is_not_converted_silently(usd_truth, conv):
    """The F14 path end to end: forecasts keyed on the truth panel's ``quarter``
    (the realized quarter) are refused instead of being read as origins."""
    panel = usd_truth.build_usd_truth(_pull(), targets=["revtq"])
    fc = panel.rename(columns={"actual_musd": "prediction_musd"}).assign(horizon=1)
    with pytest.raises(SubmissionError, match="explicit `origin`"):
        conv.convert(fc)


def test_truth_script_quarter_column_flag(tmp_path):
    src = tmp_path / "pull.parquet"
    _pull().to_parquet(src, engine="fastparquet", index=False)
    out = tmp_path / "truth.parquet"
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_usd_truth.py"), "--compustat", str(src),
         "--out", str(out), "--targets", "revtq", "--quarter-column", "target_quarter"],
        capture_output=True, text=True, cwd=str(ROOT))
    assert done.returncode == 0, done.stderr
    assert "truth.target_quarter" in done.stdout and "REALIZED" in done.stdout
    cols = list(pd.read_parquet(out, engine="fastparquet").columns)
    assert cols == ["firm_id", "target_quarter", "target", "actual_musd"]


# ---------------------------------------------------------------------------
# docs/dollar-forecasts.md cannot drift from the code it describes
# ---------------------------------------------------------------------------
def test_the_doc_page_lists_the_derived_targets_the_code_derives():
    doc = (ROOT / "docs" / "dollar-forecasts.md").read_text(encoding="utf-8")
    targets = set(pf_full_targets())
    ytd = [f"{b}q" for b in _ytd_bases() if f"{b}q" in targets]
    computed = [c for c in _computed_definitions() if c in targets]
    assert len(targets) == 78 and len(ytd) == 20 and len(computed) == 6
    for name in ytd + computed + list(usd.POSITIVE_OUTFLOW_ITEMS):
        assert f"`{name}`" in doc, f"{name} is missing from docs/dollar-forecasts.md"
    # the worked example's number is the one the code produces
    z = float(regularize(120.0, 2.0, 0.10, 1.50, scale=800.0, clip=6.0, eps=0))
    assert f"{z:.4f}" in doc
