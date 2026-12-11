"""Run -> archive -> forecast -> score, end to end on a synthetic build with a
fake provider. No network, no keys, no real data."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from llm_synth import SUFFIX, TAG, write_build, no_network  # noqa: F401

from proforma20q.llm import run as R
from proforma20q.llm.cost import load_rates, rate_for, summarize_cost
from proforma20q.llm.identities import PRIMITIVES
from proforma20q.llm.providers import AnthropicProvider, Completion
from proforma20q.llm.sample import draw_llm_sample, write_sample
from proforma20q.llm.score import build_forecast, load_sample_truth, score, write_llm_forecast
from proforma20q.schema import validate_forecast

MODEL = "claude-test-model-1"


def _answer(max_h: int = 20) -> str:
    body = ", ".join(f"{a}=100" for a in PRIMITIVES)
    return "\n".join(f"Q{h}: {body}" for h in range(1, max_h + 1))


class FakeProvider(AnthropicProvider):
    """Answers every prompt; records what it was asked. Batch calls are
    in-memory; ``polls_until_done`` simulates a batch still running."""

    def __init__(self, polls_until_done: int = 0, fail_ids=(), problem=None, **kw):
        kw.setdefault("api_key", "sk-test")
        super().__init__(model=MODEL, **kw)
        self.problem = problem
        self.calls: list[str] = []
        self.submitted: list[list[str]] = []
        self.polls = 0
        self.polls_until_done = polls_until_done
        self.fail_ids = set(fail_ids)

    def _completion(self, cid):
        if cid in self.fail_ids:
            return Completion(cid, error="overloaded")
        return Completion(cid, text=_answer(), stop_reason="end_turn",
                          usage={"input_tokens": 1000, "output_tokens": 2000,
                                 "cache_read_input_tokens": 500,
                                 "cache_creation_input_tokens": 0})

    def complete(self, system, user, custom_id):
        self.calls.append(custom_id)
        return self._completion(custom_id)

    def submit_batch(self, requests):
        ids = [cid for cid, _s, _u in requests]
        self.submitted.append(ids)
        return {"batch_id": f"b{len(self.submitted)}", "n_requests": len(ids)}

    def poll_batch(self, batch_id, max_polls=None):
        self.polls += 1
        return {"id": batch_id, "done": self.polls > self.polls_until_done}

    def batch_done(self, status):
        return status["done"]

    def batch_problem(self, status):
        return self.problem

    def download_batch_outputs(self, batch_id, status, run_dir):
        """The runner saves a batch's output to disk and parses the saved
        file: write it as a real Message Batches results file."""
        if self.problem:
            return []
        from pathlib import Path

        from proforma20q.llm.providers import batch_file_name
        self.downloads = getattr(self, "downloads", 0) + 1
        name = batch_file_name("output", batch_id)
        lines = [json.dumps(self._batch_line(cid))
                 for cid in self.submitted[int(batch_id[1:]) - 1]]
        (Path(run_dir) / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return [name]

    def _batch_line(self, cid):
        c = self._completion(cid)
        if c.text is None:
            return {"custom_id": cid, "result": {"type": "errored", "error": {
                "type": "error", "error": {"type": "overloaded_error", "message": c.error}}}}
        return {"custom_id": cid, "result": {"type": "succeeded", "message": {
            "content": [{"type": "text", "text": c.text}], "stop_reason": c.stop_reason,
            "usage": c.usage}}}


@pytest.fixture()
def build(tmp_path):
    pdir, tup = write_build(tmp_path / "processed", n_firms=15)
    s = draw_llm_sample(pdir, TAG, n_firms=4, noise_n=3)
    sp = write_sample(s.sample, tmp_path / "sample.csv")
    return pdir, tup, s, sp, tmp_path


def _cfg(build, **kw):
    pdir, _tup, _s, sp, tmp = build
    return R.RunConfig(processed=str(pdir), tag=TAG, sample=str(sp), out=str(tmp / "runs"), **kw)


def test_sync_run_archives_and_resumes(build):
    p = FakeProvider(fail_ids=set())
    s1 = R.run(_cfg(build, mode="sync", limit=3), p)
    assert s1["n_todo"] == 3 and len(p.calls) == 3
    run_dir = R.run_dir_for(build[4] / "runs", "unstructured", MODEL)
    recs = R.read_archive(run_dir / R.RESPONSES)
    assert len(recs) == 3 and recs[0]["model"] == MODEL and recs[0]["effort"] == "high"
    assert recs[0]["system_prompt_sha"] == s1["meta"]["system_prompt_sha"]
    assert recs[0]["usage"]["output_tokens"] == 2000 and "user_msg" in recs[0]
    meta = json.loads((run_dir / R.RUN_META).read_text())
    assert meta["sample_fingerprint"] == build[2].fingerprint
    assert meta["sample_matches_camera_ready_pin"] is False and len(meta["system_prompt_sha256"]) == 64

    p2 = FakeProvider()
    s2 = R.run(_cfg(build, mode="sync"), p2)
    assert s2["already_done"] == 3 and not set(p2.calls) & set(p.calls)
    assert s2["answered"] == s2["n_prompted"]
    p3 = FakeProvider()
    R.run(_cfg(build, mode="sync"), p3)
    assert p3.calls == []                                   # nothing left to send


def test_failed_calls_are_retried_by_the_next_run(build):
    first = FakeProvider()
    cids = [o.custom_id for o in R.prepare_origins(
        R.BuildPaths.resolve(build[0], TAG), build[2].sample)[0]]
    p = FakeProvider(fail_ids={cids[0]})
    R.run(_cfg(build, mode="sync"), p)
    p2 = FakeProvider()
    s = R.run(_cfg(build, mode="sync"), p2)
    assert p2.calls == [cids[0]] and s["answered"] == s["n_prompted"]
    del first


def test_settings_change_refuses_to_append(build):
    R.run(_cfg(build, mode="sync", limit=1), FakeProvider())
    with pytest.raises(SystemExit, match="different settings"):
        R.run(_cfg(build, mode="sync", limit=1), FakeProvider(effort="low"))
    R.run(_cfg(build, mode="sync", limit=1, overwrite=True), FakeProvider(effort="low"))
    run_dir = R.run_dir_for(build[4] / "runs", "unstructured", MODEL)
    assert list(run_dir.glob("responses.jsonl.*.bak"))             # paid results kept


def test_dry_run_makes_no_calls(build):
    p = FakeProvider()
    s = R.run(_cfg(build, dry_run=True), p)
    assert p.calls == [] and p.submitted == [] and s["approx_input_tokens"] > 0
    run_dir = R.run_dir_for(build[4] / "runs", "unstructured", MODEL)
    req = json.loads((run_dir / R.DRY_RUN_REQUEST).read_text(encoding="utf-8"))
    assert req["example_request"]["params"]["thinking"]["type"] == "adaptive"
    assert not (run_dir / R.RESPONSES).exists() and not (run_dir / R.RUN_META).exists()


def test_fingerprint_guard(build):
    with pytest.raises(SystemExit, match="does not match"):
        R.run(_cfg(build, mode="sync", expect_fingerprint="deadbeefdeadbeef"), FakeProvider())


def test_batch_resume_never_resubmits(build):
    p = FakeProvider(polls_until_done=1)
    s1 = R.run(_cfg(build, mode="batch", max_polls=1), p)
    assert len(p.submitted) == 1 and s1["answered"] == 0
    run_dir = R.run_dir_for(build[4] / "runs", "unstructured", MODEL)
    sc = json.loads((run_dir / R.BATCH_SIDECAR).read_text())
    assert sc["batches"][0]["batch_id"] == "b1" and not sc["batches"][0]["collected"]

    # rerun: picks the sidecar's batch up, polls, collects; submits nothing new
    p2 = FakeProvider()
    p2.submitted = p.submitted
    s2 = R.run(_cfg(build, mode="batch"), p2)
    assert len(p2.submitted) == 1 and s2["batches_collected"] == 1
    assert s2["answered"] == s2["n_prompted"]
    sc = json.loads((run_dir / R.BATCH_SIDECAR).read_text())
    assert sc["batches"][0]["collected"] and sc["batches"][0]["n_succeeded"] == s2["n_prompted"]
    recs = R.read_archive(run_dir / R.RESPONSES)
    assert {r["batch_id"] for r in recs} == {"b1"}

    p3 = FakeProvider()
    R.run(_cfg(build, mode="batch"), p3)
    assert p3.submitted == []


def test_no_wait_submits_and_exits(build):
    p = FakeProvider()
    s = R.run(_cfg(build, mode="batch", wait=False), p)
    assert len(p.submitted) == 1 and p.polls == 0 and s["answered"] == 0


def test_archive_tolerates_a_torn_last_line(tmp_path):
    f = tmp_path / "r.jsonl"
    f.write_text('{"custom_id": "a", "completion": "x"}\n{"custom_id": "b", "compl', "utf-8")
    recs = R.read_archive(f)
    assert [r["custom_id"] for r in recs] == ["a"]
    assert set(R.successful(recs)) == {"a"}


def _synthetic_truth(build, targets=("revtq", "cogsq", "atq")):
    pdir, _tup, s, _sp, _tmp = build
    rng = np.random.default_rng(0)
    rows = []
    for r in s.sample.itertuples():
        row = {"firm": int(r.gvkey), "origin": pd.Timestamp(r.q0_date)}
        for t in targets:
            row[f"{t}_level_0"] = float(rng.normal())
            for h in range(1, 21):
                row[f"{t}_t{h}"] = float(rng.normal())
        rows.append(row)
    # plus rows that are not in the sample: must be filtered away
    rows.append({**rows[0], "firm": 999999})
    truth = pd.DataFrame(rows)
    path = pdir / f"tabular_test__{SUFFIX}.parquet"
    truth.to_parquet(path, engine="fastparquet", index=False, row_group_offsets=3)
    return path


def test_forecast_parquet_and_scoring(build):
    pdir, _tup, s, sp, tmp = build
    R.run(_cfg(build, mode="sync"), FakeProvider())
    run_dir = R.run_dir_for(tmp / "runs", "unstructured", MODEL)
    df, rep = build_forecast(run_dir, pdir, TAG, sp)
    assert rep["n_origins_scored"] == len(s.sample) and rep["origins_dropped"] == {}
    assert rep["n_prompt_sha_mismatch"] == 0 and rep["n_truncated_completions"] == 0
    assert df["horizon"].between(1, 20).all() and df["prediction"].abs().le(6).all()
    # the regularized map: asinh(k * v / scale) with flat stats mu=.1 sigma=1.5 k=2
    one = df.iloc[0]
    assert np.isclose(one["prediction"], np.clip(
        (np.arcsinh(2.0 * one["pred_raw"] / _scale(build, one)) - 0.1) / (1.5 + 1e-8), -6, 6))
    fc = write_llm_forecast(df, tmp / "fc.parquet")
    validate_forecast(pd.read_parquet(fc))

    truth_path = _synthetic_truth(build)
    truth = load_sample_truth(truth_path, s.sample)
    assert len(truth) == len(s.sample)
    res = score({"llm": fc}, truth, verbose=False)
    lb = res.leaderboard("r2")
    assert list(lb["model"]) == ["llm"] and lb["n_complete"].iloc[0] > 0


def _scale(build, row):
    from proforma20q.llm.prompt import OriginBuilder
    from proforma20q.llm.sample import BuildPaths
    s = build[2].sample
    r = s[(s["gvkey"].astype(int) == int(row["firm"]))].iloc[0]
    b = OriginBuilder(BuildPaths.resolve(build[0], TAG), [r.gvkey])
    sub = s[(s["gvkey"] == r.gvkey) &
            (pd.to_datetime(s["q0_date"]).dt.to_period("Q") ==
             pd.Timestamp(row["origin"]).to_period("Q"))].iloc[0]
    o, _ = b.prepare(sub.gvkey, sub.q0_date, int(sub.max_horizon))
    return o.scale_q0


def test_cli_score_end_to_end(build, capsys):
    from proforma20q.cli import main
    pdir, _tup, s, sp, tmp = build
    R.run(_cfg(build, mode="sync"), FakeProvider())
    _synthetic_truth(build)
    rc = main(["llm", "score", "--model", MODEL, "--out", str(tmp / "runs"), "--sample", str(sp),
               "--processed", str(pdir), "--tag", TAG])
    assert rc == 0
    run_dir = R.run_dir_for(tmp / "runs", "unstructured", MODEL)
    rep = json.loads((run_dir / "score_report.json").read_text())
    assert rep["leaderboard"][0]["model"].startswith("llm_unstructured__")
    assert rep["cost"]["cost_usd"] is None                     # unknown model: no guess
    assert (run_dir / "metrics").is_dir()
    out = capsys.readouterr().out
    assert "no rate for" in out


def test_cli_score_refuses_two_forecasts_under_one_name(build, capsys):
    """A --compare file named like a baseline (or like another --compare file)
    used to replace it on the leaderboard without a word."""
    import shutil

    from proforma20q.cli import main
    pdir, _tup, _s, sp, tmp = build
    R.run(_cfg(build, mode="sync"), FakeProvider())
    _synthetic_truth(build)
    base = ["llm", "score", "--model", MODEL, "--out", str(tmp / "runs"), "--sample", str(sp),
            "--processed", str(pdir), "--tag", TAG]
    assert main(base) == 0
    run_dir = R.run_dir_for(tmp / "runs", "unstructured", MODEL)
    own = next(run_dir.glob("*__predictions.parquet"))
    report = run_dir / "score_report.json"
    for d in ("baselines", "mine", "theirs"):
        (tmp / d).mkdir()
        shutil.copy(own, tmp / d / "naive__predictions.parquet")
    capsys.readouterr()

    def refused(extra):
        report.unlink(missing_ok=True)
        assert main(base + extra) == 2
        err = capsys.readouterr().err
        assert "both named 'naive'" in err and "nothing was scored" in err
        assert not report.exists()

    baselines = ["--against", "baselines", "--baseline-dir", str(tmp / "baselines")]
    refused(["--compare", str(tmp / "mine" / "naive__predictions.parquet")] + baselines)
    refused(["--compare", str(tmp / "mine" / "naive__predictions.parquet"),
             str(tmp / "theirs" / "naive__predictions.parquet")])
    # distinct names still score together
    assert main(base + baselines) == 0
    models = {r["model"] for r in json.loads(report.read_text())["leaderboard"]}
    assert "naive" in models and len(models) == 2
    # the run's own name is protected too
    shutil.copy(own, tmp / "mine" / own.name)
    report.unlink()
    assert main(base + ["--compare", str(tmp / "mine" / own.name)]) == 2
    assert "both named" in capsys.readouterr().err and not report.exists()


def test_cli_prompts_and_dry_run(build, capsys):
    from proforma20q.cli import main
    pdir, _tup, _s, sp, tmp = build
    assert main(["llm", "prompts"]) == 0
    rc = main(["llm", "run", "--model", "gpt-5.5", "--sample", str(sp), "--processed", str(pdir),
               "--tag", TAG, "--out", str(tmp / "runs"), "--dry-run"])
    assert rc == 0
    req = json.loads((R.run_dir_for(tmp / "runs", "unstructured", "gpt-5.5")
                      / R.DRY_RUN_REQUEST).read_text(encoding="utf-8"))
    assert req["example_request"]["body"]["reasoning_effort"] == "medium"
    assert req["meta"]["provider"] == "openai"


# ---------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------
def test_rates_defaults_prefix_and_override(tmp_path):
    rates, disc = load_rates()
    assert disc == 0.5
    r = rate_for("claude-opus-5-5", rates)
    assert r["input"] == 4.0 and r["output"] == 20.0 and r["cache_read"] == 0.2
    assert rate_for("claude-opus-5-5-20990101", rates)["input"] == 4.0     # prefix match
    assert rate_for("totally-new-model", rates) is None
    y = tmp_path / "rates.yaml"
    y.write_text("batch_discount: 0.4\nmodels:\n  totally-new-model: {input: 1, output: 2}\n")
    rates, disc = load_rates(y)
    r = rate_for("totally-new-model", rates)
    assert disc == 0.4 and r["cache_read"] == pytest.approx(0.1) and r["cache_write"] == 1.25


def test_summarize_cost_counts_every_billed_call(tmp_path):
    recs = [{"usage": {"input_tokens": 1_000_000, "output_tokens": 1_000_000}},
            {"usage": {"input_tokens": 0, "output_tokens": 60_000}},
            {"usage": None, "error": "network"}]
    c = summarize_cost(recs, "claude-opus-5-5", batch=True, max_tokens=64000)
    assert c["billed_calls"] == 2 and c["near_max_tokens_calls"] == 1
    assert c["cost_usd"] == pytest.approx(0.5 * (4 + 20 + 20 * 0.06))
    u = summarize_cost(recs, "unknown-x", batch=False)
    assert u["cost_usd"] is None and "--rates" in u["note"]


# ---------------------------------------------------------------------------
# review regressions
# ---------------------------------------------------------------------------
def _run_dir(build):
    return R.run_dir_for(build[4] / "runs", "unstructured", MODEL)


def test_overwrite_requeries_everything(build):
    first = R.run(_cfg(build, mode="sync"), FakeProvider())
    assert first["answered"] == first["n_prompted"]
    p = FakeProvider(effort="low")
    s = R.run(_cfg(build, mode="sync", overwrite=True), p)
    assert len(p.calls) == first["n_prompted"] and s["already_done"] == 0
    assert s["answered"] == s["n_prompted"]
    meta = json.loads((_run_dir(build) / R.RUN_META).read_text())
    assert meta["effort"] == "low"


def test_sync_refused_while_a_batch_is_uncollected(build):
    R.run(_cfg(build, mode="batch", wait=False), FakeProvider())
    p = FakeProvider()
    with pytest.raises(SystemExit, match="uncollected batch"):
        R.run(_cfg(build, mode="sync"), p)
    assert p.calls == []


def test_overwrite_refused_while_a_batch_is_uncollected(build):
    R.run(_cfg(build, mode="batch", wait=False), FakeProvider())
    with pytest.raises(SystemExit, match="Collect it first"):
        R.run(_cfg(build, mode="batch", overwrite=True), FakeProvider(effort="low"))
    assert not list(_run_dir(build).glob("*.bak"))


def test_matching_meta_is_not_rewritten_and_batch_calls_priced_as_batch(build):
    R.run(_cfg(build, mode="batch"), FakeProvider())
    meta_before = (_run_dir(build) / R.RUN_META).read_text()
    p = FakeProvider()
    R.run(_cfg(build, mode="sync"), p)                       # no-op rerun in sync mode
    assert p.calls == []
    assert (_run_dir(build) / R.RUN_META).read_text() == meta_before
    recs = R.read_archive(_run_dir(build) / R.RESPONSES)
    rates = tmp_rates(build)
    c = summarize_cost(recs, MODEL, batch=False, rates_path=rates)   # meta mode ignored
    assert c["pricing"] == "batch"
    n = len(recs)
    assert c["cost_usd"] == pytest.approx(0.5 * n * (1000 * 1 + 2000 * 2 + 500 * 0.1) / 1e6)


def tmp_rates(build):
    f = build[4] / "rates.yaml"
    f.write_text(f"models:\n  {MODEL}: {{input: 1, output: 2}}\n")
    return f


def test_mixed_batch_and_sync_records_priced_separately(tmp_path):
    u = {"input_tokens": 1_000_000, "output_tokens": 0}
    recs = [{"custom_id": "a", "batch_id": "b1", "usage": u},
            {"custom_id": "a", "batch_id": "b1", "usage": u},      # collected twice: billed once
            {"custom_id": "b", "batch_id": None, "usage": u}]
    c = summarize_cost(recs, "claude-opus-5-5")
    assert c["billed_calls"] == 2 and c["pricing"] == "mixed"
    assert c["cost_usd"] == pytest.approx(4.0 * 0.5 + 4.0)


def test_missing_key_fails_once_up_front(build, capsys):
    from proforma20q.cli import main
    pdir, _tup, _s, sp, tmp = build
    for mode in ("sync", "batch"):
        rc = main(["llm", "run", "--model", "claude-opus-5-5", "--sample", str(sp),
                   "--processed", str(pdir), "--tag", TAG, "--out", str(tmp / "runs"),
                   "--mode", mode])
        assert rc == 2
        err = capsys.readouterr().err
        assert "ANTHROPIC_API_KEY is not set" in err and "Traceback" not in err
    run_dir = R.run_dir_for(tmp / "runs", "unstructured", "claude-opus-5-5")
    assert not (run_dir / R.RESPONSES).exists() and not (run_dir / R.BATCH_SIDECAR).exists()
    # a dry run needs no key
    assert main(["llm", "run", "--model", "claude-opus-5-5", "--sample", str(sp), "--processed",
                 str(pdir), "--tag", TAG, "--out", str(tmp / "runs"), "--dry-run"]) == 0


def test_failed_batch_is_blocked_until_released_then_resubmitted(build, capsys):
    """A batch the provider reports as failed, with no result at all, is never
    marked collected on the strength of the status alone; its origins are
    resubmitted only after --resubmit-failed-batch."""
    p = FakeProvider(problem="batch failed: invalid_request bad model (line 1)")
    with pytest.raises(SystemExit, match="--resubmit-failed-batch") as ei:
        R.run(_cfg(build, mode="batch"), p)
    assert "bad model" in str(ei.value) and "no result for any" in str(ei.value)
    sc = json.loads((_run_dir(build) / R.BATCH_SIDECAR).read_text())
    assert "bad model" in sc["batches"][0]["problem"] and not sc["batches"][0]["collected"]
    with pytest.raises(SystemExit, match="--resubmit-failed-batch"):   # a rerun: still blocked
        R.run(_cfg(build, mode="batch"), p)
    assert len(p.submitted) == 1
    s = R.run(_cfg(build, mode="batch", resubmit_failed_batch=("b1",)), p)
    out = capsys.readouterr().out
    assert "did not complete normally" in out and "released" in out
    assert s["batch_problems"] and s["answered"] == 0 and len(p.submitted) == 1
    sc = json.loads((_run_dir(build) / R.BATCH_SIDECAR).read_text())
    assert sc["batches"][0]["collected"] and sc["batches"][0]["released_by"]
    p2 = FakeProvider()
    s2 = R.run(_cfg(build, mode="batch"), p2)
    assert len(p2.submitted) == 1 and s2["answered"] == s2["n_prompted"]


def test_collect_is_idempotent_per_batch_and_origin(build):
    p = FakeProvider(polls_until_done=1)
    R.run(_cfg(build, mode="batch", max_polls=1), p)
    run_dir = _run_dir(build)
    # simulate a collect that died half-way: one result already archived
    origins = {o.custom_id: o for o in R.prepare_origins(
        R.BuildPaths.resolve(build[0], TAG), build[2].sample)[0]}
    first = p.submitted[0][0]
    meta = json.loads((run_dir / R.RUN_META).read_text())
    R.Archive(run_dir / R.RESPONSES, meta, True).write(origins[first], p._completion(first),
                                                       batch_id="b1")
    p2 = FakeProvider()
    p2.submitted = p.submitted
    R.run(_cfg(build, mode="batch"), p2)
    recs = R.read_archive(run_dir / R.RESPONSES)
    assert len(recs) == len(p.submitted[0])
    assert len({r["custom_id"] for r in recs}) == len(recs)


def test_stale_submit_marker_is_detected(build):
    R.run(_cfg(build, mode="sync", limit=1), FakeProvider())      # creates the run dir + meta
    run_dir = _run_dir(build)
    (run_dir / R.BATCH_SIDECAR).write_text(json.dumps({"batches": [
        {"batch_id": None, "started_at": "2026-12-10T00:00:00Z", "collected": False}]}))
    p = FakeProvider()
    with pytest.raises(SystemExit, match="MAY have accepted"):
        R.run(_cfg(build, mode="batch"), p)
    assert p.submitted == []


def test_rejected_submit_leaves_no_marker(build):
    from proforma20q.llm.providers import ProviderError

    class Rejecting(FakeProvider):
        def submit_batch(self, requests):
            list(requests)
            e = ProviderError("batch create failed: HTTP 400 -- nope")
            e.batch_maybe_created = False                   # a definite rejection
            raise e
    with pytest.raises(ProviderError):
        R.run(_cfg(build, mode="batch"), Rejecting())
    sc = json.loads((_run_dir(build) / R.BATCH_SIDECAR).read_text())
    assert sc["batches"] == []
    s = R.run(_cfg(build, mode="batch"), FakeProvider())          # and a rerun just works
    assert s["answered"] == s["n_prompted"]


def test_an_ambiguous_submit_failure_keeps_the_marker(build):
    """An error that does not say the provider accepted nothing keeps the
    marker: the next run stops instead of resubmitting."""
    from proforma20q.llm.providers import ProviderError

    class Ambiguous(FakeProvider):
        def submit_batch(self, requests):
            list(requests)
            raise ProviderError("batch create failed: HTTP 502")
    with pytest.raises(ProviderError):
        R.run(_cfg(build, mode="batch"), Ambiguous())
    (b,) = json.loads((_run_dir(build) / R.BATCH_SIDECAR).read_text())["batches"]
    assert b["batch_id"] is None and "HTTP 502" in b["submit_error"]
    p = FakeProvider()
    with pytest.raises(SystemExit, match="never got an id"):
        R.run(_cfg(build, mode="batch"), p)
    assert p.submitted == []


def test_dry_run_checks_settings(build):
    R.run(_cfg(build, mode="sync", limit=1), FakeProvider())
    with pytest.raises(SystemExit, match="different settings"):
        R.run(_cfg(build, dry_run=True), FakeProvider(effort="low"))
    R.run(_cfg(build, dry_run=True, overwrite=True), FakeProvider(effort="low"))
    assert not list(_run_dir(build).glob("*.bak"))              # a dry run moves nothing


def test_refusal_counts_as_answered_and_is_not_resent(build):
    class Refuser(FakeProvider):
        def _completion(self, cid):
            return Completion(cid, error="refusal", stop_reason="refusal",
                              usage={"input_tokens": 1, "output_tokens": 1})
    R.run(_cfg(build, mode="sync", limit=1), Refuser())
    p = FakeProvider()
    s = R.run(_cfg(build, mode="sync"), p)
    assert s["already_done"] == 1 and len(p.calls) == s["n_prompted"] - 1
    df, rep = build_forecast(_run_dir(build), build[0], TAG, build[3])
    assert rep["origins_dropped"] == {"refusal": 1}


def test_identity_keys_include_the_build(build):
    assert "build_suffix" in R.IDENTITY_KEYS
    s = R.run(_cfg(build, dry_run=True), FakeProvider())
    assert s["meta"]["build_suffix"] == SUFFIX


def test_score_refuses_a_different_sample(build):
    pdir, _tup, s, sp, tmp = build
    R.run(_cfg(build, mode="sync"), FakeProvider())
    other = write_sample(s.sample.iloc[1:], tmp / "other.csv")
    with pytest.raises(ValueError, match="Pass the sample file the run used"):
        build_forecast(_run_dir(build), pdir, TAG, other)


def test_unsuffixed_account_map_validated_against_reference(tmp_path):
    from proforma20q.llm.sample import load_account_map
    from proforma20q.config import REFERENCE_DIR
    ref = pd.read_csv(sorted(REFERENCE_DIR.glob("account_id_map__pf_full__*.csv"))[0])
    ok = tmp_path / "ok" / "account_id_map.csv"
    ok.parent.mkdir()
    pd.concat([ref, pd.DataFrame({"account_id": [900], "account_name": ["dvpq"]})]).to_csv(
        ok, index=False)                                 # a superset (the camera-ready 82-entry case)
    assert len(load_account_map(ok)) == len(ref) + 1
    bad = tmp_path / "bad" / "account_id_map.csv"
    bad.parent.mkdir()
    ref.iloc[:-3].to_csv(bad, index=False)
    with pytest.raises(ValueError, match="lacks 3 pf_full account"):
        load_account_map(bad)


@pytest.mark.parametrize("model,priced", [
    ("claude-opus-5-5", True), ("claude-opus-5-5-20260101", True), ("gpt-5.5-2026-03-01", True),
    ("gw/claude-opus-5-5", True), ("gpt-5.5-pro", False), ("gpt-5.5-mini", False),
    ("claude-opus-5-6", False), ("claude-opus-5-5-fast", False), ("claude-opus-5-55", False)])
def test_rate_match_is_exact_or_date_suffix(model, priced):
    rates, _ = load_rates()
    assert (rate_for(model, rates) is not None) is priced
