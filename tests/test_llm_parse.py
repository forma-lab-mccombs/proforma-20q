"""Completion parsing, the identities, and the raw -> regularized map."""
from __future__ import annotations

import math

import pandas as pd

from llm_synth import no_network  # noqa: F401,E402
from proforma20q.llm.identities import PRIMITIVES, derive_all
from proforma20q.llm.parse import min_required_horizons, parse_response
from proforma20q.llm.prompt import PreparedOrigin
from proforma20q.llm.score import RegStatLookup, origin_rows, reg_value


def test_parse_basic_and_preamble():
    text = ("Here is my forecast.\n```\nQ1: revtq=100.5, cogsq=60\n"
            "Q02: revtq=-1e3, cogsq=abc\nnot a line\nQ3:revtq=7\n```")
    out = parse_response(text)
    assert out == {"Q1": {"revtq": 100.5, "cogsq": 60.0},
                   "Q2": {"revtq": -1000.0},            # cogsq unparseable -> dropped
                   "Q3": {"revtq": 7.0}}


def test_parse_drops_thousands_separated_value():
    out = parse_response("Q1: revtq=1,234.5, cogsq=10")
    assert out == {"Q1": {"cogsq": 10.0}}               # never keep revtq=1.0


def test_parse_empty():
    assert parse_response("") == {}
    assert parse_response(None) == {}


def test_min_required_horizons():
    assert [min_required_horizons(h) for h in (1, 2, 3, 20)] == [1, 1, 1, 10]


def test_derive_all_identities():
    p = {"revtq": 100.0, "cogsq": 60.0, "xsgaq": 20.0, "xrdq": 5.0, "dpq": 4.0,
         "xintq": 2.0, "nopiq": 1.0, "spiq": -1.0, "txtq": 3.0, "miiq": 0.5, "xidoq": 0.0,
         "cheq": 10, "rectq": 5, "invtq": 5, "acoq": 1, "ppentq": 30, "aoq": 9,
         "apq": 4, "dlcq": 1, "txpq": 1, "lcoq": 2, "dlttq": 10, "txditcq": 1, "loq": 3,
         "cstkq": 1, "capsq": 10, "req": 20, "tstkq": 2, "pstkq": 0,
         "oancfq": 12, "capxq": 5}
    d, missing = derive_all(p)
    assert d["gpq"] == 40 and d["oibdpq"] == 20 and d["oiadpq"] == 16
    assert d["piq"] == 14 and d["ibq"] == 10.5 and d["niq"] == 10.5
    assert d["atq"] == 21 + 39 and d["ltq"] == 8 + 10 + 1 + 3
    assert d["seqq"] == 29 and d["fcfq"] == 7 and d["xsgaq_ex_rd"] == 15
    assert "dpactq" in missing                           # absent primitive -> 0, flagged
    assert all(d[k] == v for k, v in p.items())         # primitives pass through
    assert set(d) >= {"gpq", "atq", "ltq", "niq"} and "revtq" in PRIMITIVES


def test_reg_value_matches_formula_and_clips():
    k, mu, sg = 2.0, 0.1, 1.5
    v = reg_value(30.0, 300.0, k, mu, sg)
    assert math.isclose(v, (math.asinh(2.0 * 0.1) - 0.1) / (1.5 + 1e-8))
    assert reg_value(1e12, 1.0, 1.0, 0.0, 0.1) == 6.0
    assert math.isnan(reg_value(float("nan"), 1.0, 1.0, 0.0, 1.0))
    assert math.isnan(reg_value(1.0, 0.0, 1.0, 0.0, 1.0))


def _reg():
    qs = pd.period_range("2009Q1", "2025Q4", freq="Q").to_timestamp(how="end")
    rows = [(q, 0.0, 1.0, f, 1.0) for f in ("revtq", "cogsq", "gpq", "niq") for q in qs]
    return RegStatLookup(pd.DataFrame(rows, columns=["quarter", "mu", "sigma", "feature", "k"]))


def test_reg_lookup_nearest_quarter_fallback():
    stats = pd.DataFrame({"quarter": pd.to_datetime(["2010-03-31", "2011-03-31"]),
                          "mu": [1.0, 2.0], "sigma": [1.0, 1.0], "feature": ["x", "x"],
                          "k": [3.0, 3.0]})
    r = RegStatLookup(stats)
    assert r.get("x", "2010-03-31") == (3.0, 1.0, 1.0)
    assert r.get("x", "2010-06-30") == (3.0, 1.0, 1.0)    # nearest
    assert r.get("x", "2011-06-30") == (3.0, 2.0, 1.0)
    assert r.get("y", "2010-03-31") is None


def _origin(max_h=4):
    return PreparedOrigin(custom_id="000007_20120331", gvkey="000007",
                          q0=pd.Timestamp("2012-03-31"), max_horizon=max_h, scale_q0=100.0,
                          active_list=["revtq", "cogsq"], user_msg="")


def test_origin_rows_strips_absent_items_and_skips_empty_horizons():
    text = "Q1: revtq=110, cogsq=70, xrdq=5\nQ2: revtq=120\nQ4: foo=1\n"
    rows, why, info = origin_rows(_origin(4), text, _reg(), {"revtq", "cogsq", "gpq", "niq"})
    assert why is None
    keys = {(r["target"], r["horizon"]) for r in rows}
    assert ("revtq", 1) in keys and ("gpq", 1) in keys and ("revtq", 2) in keys
    assert not any(h in (3, 4) for _, h in keys)          # Q3 absent, Q4 only non-active -> unscored
    gpq1 = next(r for r in rows if r["target"] == "gpq" and r["horizon"] == 1)
    assert gpq1["pred_raw"] == 40.0                        # xrdq stripped; gp = rev - cogs
    assert math.isclose(gpq1["prediction"], math.asinh(0.4) / (1 + 1e-8))
    assert {r["target"] for r in rows} <= {"revtq", "cogsq", "gpq", "niq"}


def test_origin_rows_drops_truncated_completion():
    # max_horizon 20 needs >= 10 parsed horizons; a truncated answer with 3 is dropped
    text = "\n".join(f"Q{h}: revtq=1" for h in range(1, 4))
    rows, why, _ = origin_rows(_origin(20), text, _reg())
    assert rows == [] and why == "too_few_horizons"


def test_origin_rows_never_beyond_max_horizon():
    text = "\n".join(f"Q{h}: revtq=1, cogsq=1" for h in range(1, 21))
    rows, _, _ = origin_rows(_origin(3), text, _reg())
    assert max(r["horizon"] for r in rows) == 3
