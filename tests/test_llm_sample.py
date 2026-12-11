"""The LLM sample: pool eligibility, the var-block sampler, fingerprint."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from llm_synth import TAG, synthetic_tuple, write_build, no_network  # noqa: F401

from proforma20q.llm import sample as S


def _reference_pool(tup, scale_id, firm_map, test_start_q, test_end_q, max_horizon, min_lookback):
    """The harness's per-firm loop (TupleSource.build_origin_pool), verbatim
    in logic, to pin the vectorized port against."""
    rows = []
    tup = tup.sort_values(["firm_id", "quarter"], kind="stable")
    for fid, g in tup.groupby("firm_id", sort=False):
        qs = g["quarter"].to_numpy()
        accs = g["account_id"].to_numpy()
        fmin, fmax = int(qs[0]), int(qs[-1])
        lo = max(test_start_q, fmin + min_lookback - 1)
        for c in qs[accs == scale_id]:
            c = int(c)
            if c < lo or c >= test_end_q or fmax <= c:
                continue
            rows.append((firm_map.get(int(fid), int(fid)), c, min(max_horizon, test_end_q - c)))
    return (pd.DataFrame(rows, columns=["firm_id", "center_q", "max_horizon"])
            .sort_values(["firm_id", "center_q"]).reset_index(drop=True))


def test_task_window_matches_harness_constants():
    w = S.task_window()
    assert w == {"test_start_q": 161, "test_end_q": 220, "max_lookback": 12,
                 "max_horizon": 20, "min_lookback": 4}
    assert S.q_to_qend(161) == pd.Timestamp("2010-03-31")
    assert S.ts_to_q("2024-12-31") == 220


def test_vectorized_pool_equals_harness_loop():
    tup, acc, gv = synthetic_tuple(n_firms=40, seed=11)
    fmap = {i: int(g) for i, g in gv.items()}
    kw = dict(test_start_q=161, test_end_q=220, max_horizon=20, min_lookback=4)
    got = S.build_origin_pool(tup, acc["scale"], firm_map=fmap, **kw)
    want = _reference_pool(tup, acc["scale"], fmap, **kw)
    pd.testing.assert_frame_equal(got.astype("int64"), want.astype("int64"))
    # eligibility rules
    assert got["center_q"].between(161, 219).all()
    assert (got["max_horizon"] == np.minimum(20, 220 - got["center_q"])).all()
    assert got["max_horizon"].min() >= 1


def test_pool_respects_min_lookback_and_future():
    acc = {"scale": 0, "revtq": 1}
    # firm 0: data 158..165 -> centers need q >= 158+3 = 161 and fmax(165) > c
    rows = [(0, 0, q, 1.0) for q in range(158, 166)]
    tup = pd.DataFrame(rows, columns=["firm_id", "account_id", "quarter", "value"])
    pool = S.build_origin_pool(tup, acc["scale"], firm_map=None, test_start_q=161,
                               test_end_q=220, max_horizon=20, min_lookback=4)
    assert pool["center_q"].tolist() == [161, 162, 163, 164]  # 165 has no future


def test_sampler_deterministic_and_seed_sensitive(tmp_path):
    pdir, tup = write_build(tmp_path, n_firms=40)
    a = S.draw_llm_sample(pdir, TAG, n_firms=12, noise_n=15)
    b = S.draw_llm_sample(pdir, TAG, n_firms=12, noise_n=15)
    c = S.draw_llm_sample(pdir, TAG, n_firms=12, noise_n=15, seed=1)
    assert a.fingerprint == b.fingerprint and a.noise_fingerprint == b.noise_fingerprint
    pd.testing.assert_frame_equal(a.sample, b.sample)
    assert a.fingerprint != c.fingerprint
    assert a.sample["gvkey"].nunique() == 12
    assert len(a.noise) == 15
    # noise is a subset of the sample, in sample order
    keys = list(zip(a.sample["gvkey"], a.sample["q0_date"]))
    nkeys = list(zip(a.noise["gvkey"], a.noise["q0_date"]))
    assert set(nkeys) <= set(keys)
    assert sorted(nkeys, key=keys.index) == nkeys
    # blocks: consecutive quarters, 4..20 long per firm
    for _, g in a.sample.groupby("gvkey"):
        q = [S.ts_to_q(t) for t in g["q0_date"]]
        assert q == list(range(q[0], q[0] + len(q)))
        assert 4 <= len(q) <= 20
    # the in-memory tuple frame path agrees with the parquet path
    d = S.draw_llm_sample(pdir, TAG, n_firms=12, noise_n=15,
                          tuple_frame=tup[["firm_id", "account_id", "quarter"]])
    assert d.fingerprint == a.fingerprint


def test_fingerprint_is_order_and_dtype_invariant():
    df = pd.DataFrame({"gvkey": ["001234", "000007", "001234"],
                       "q0_date": ["2012-03-31", "2015-06-30", "2012-06-30"],
                       "max_horizon": [20, 20, 18]})
    fp = S.origins_fingerprint(df)
    shuffled = df.iloc[[2, 0, 1]].copy()
    shuffled["gvkey"] = shuffled["gvkey"].astype(int)          # 1234, not "001234"
    shuffled["q0_date"] = pd.to_datetime(shuffled["q0_date"])
    assert S.origins_fingerprint(shuffled) == fp
    assert len(fp) == 16
    df2 = df.copy()
    df2.loc[0, "max_horizon"] = 19
    assert S.origins_fingerprint(df2) != fp


def test_fingerprint_matches_harness_formula():
    import hashlib
    df = pd.DataFrame({"gvkey": ["000007"], "q0_date": ["2015-06-30"], "max_horizon": [20]})
    want = hashlib.sha256("000007\t2015-06-30\t20".encode()).hexdigest()[:16]
    assert S.origins_fingerprint(df) == want


def test_sample_file_roundtrip(tmp_path):
    pdir, _ = write_build(tmp_path / "b", n_firms=20)
    s = S.draw_llm_sample(pdir, TAG, n_firms=6, noise_n=5)
    p = S.write_sample(s.sample, tmp_path / "out" / "s.csv")
    back = S.read_sample(p)
    assert S.origins_fingerprint(back) == s.fingerprint
    assert back["gvkey"].str.len().eq(6).all()


def test_check_fingerprint():
    assert S.check_fingerprint("6959e3be8c6674fa", None)
    assert S.check_fingerprint("6959e3be8c6674fa", "6959e3be")
    assert not S.check_fingerprint("6959e3be8c6674fa", "5715abbe")
    with pytest.raises(ValueError):
        S.check_fingerprint("6959e3be8c6674fa", "6959")


def test_pinned_constants_shape():
    for fp in (S.CAMERA_READY_SAMPLE_FINGERPRINT, S.CAMERA_READY_NOISE_FINGERPRINT,
               S.SUBMISSION_SAMPLE_FINGERPRINT, S.SUBMISSION_NOISE_FINGERPRINT):
        assert len(fp) == 16 and int(fp, 16) >= 0
    assert S.CAMERA_READY_SAMPLE_FINGERPRINT != S.SUBMISSION_SAMPLE_FINGERPRINT
    assert (S.LLM_N_FIRMS, S.LLM_ORIGIN_SEED, S.LLM_MIN_BLOCK, S.LLM_MAX_BLOCK, S.LLM_NOISE_N) == \
        (133, 20260615, 4, 20, 200)


def test_unsuffixed_id_maps_fallback(tmp_path):
    pdir, _ = write_build(tmp_path, n_firms=10)
    for name in ("account_id_map", "firm_id_map"):
        (pdir / f"{name}__pf_full__{TAG}.csv").rename(pdir / f"{name}.csv")
    paths = S.BuildPaths.resolve(pdir, TAG)
    assert paths.account_id_map.name == "account_id_map.csv"
    assert S.draw_llm_sample(pdir, TAG, n_firms=4, noise_n=3).fingerprint
