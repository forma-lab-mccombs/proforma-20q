"""A run directory written by the previous version (c46b809) resumes, scores
and costs the same with this one. The files below are in the shape that
version wrote (captured from its own output on this synthetic build); only the
origin ids and the prompt hashes come from the fixture. Fake transports only."""
from __future__ import annotations

import json

import pytest

httpx = pytest.importorskip("httpx")

from llm_synth import TAG, no_network  # noqa: F401,E402
from test_llm_raw_archive import (  # noqa: F401,E402
    ANSWER,
    CLAUDE,
    AnthropicBatchWire,
    _cfg,
    _msg_line,
    _resp,
    _run_dir,
    build,
)
from test_llm_review_fixes import _stale_run  # noqa: F401,E402

from proforma20q.llm import run as R  # noqa: E402
from proforma20q.llm.cost import summarize_cost  # noqa: E402
from proforma20q.llm.prompt import load_system_prompt, sha256_hex, short_sha  # noqa: E402
from proforma20q.llm.sample import origins_fingerprint, read_sample  # noqa: E402
from proforma20q.llm.score import build_forecast  # noqa: E402

OLD_META = {
    "provider": "anthropic", "model": CLAUDE, "effort": "high", "max_tokens": 64000,
    "base_url": "https://api.anthropic.com", "extra_header_names": [],
    "thinking": {"type": "adaptive", "display": "summarized"}, "effort_sent": "high",
    "anthropic_version": "2023-06-01", "sdk_version": "0.97.0", "batch_route": "auto",
    "api_mode": None, "prompt_version": "unstructured", "sample_matches_camera_ready_pin": False,
    "industry": True, "present_in_q0": True, "mode": "batch", "package_version": "0.2.0"}


def _old_batch(bid, n, part, **extra):
    return {"batch_id": bid, "provider": "anthropic", "model": CLAUDE,
            "started_at": "2026-12-11T23:09:22.789364+00:00", "collected": False, "n_requests": n,
            "part": part, "batch_route": "auto",
            "submitted_at": "2026-12-11T23:09:22.794374+00:00", **extra}


def _old_record(o, **kw):
    return {"ts": "2026-12-11T23:09:22.898303+00:00", "custom_id": o.custom_id, "gvkey": o.gvkey,
            "q0": o.q0.strftime("%Y-%m-%d"), "max_horizon": o.max_horizon, "provider": "anthropic",
            "model": CLAUDE, "effort": "high", "prompt_version": "unstructured",
            "system_prompt_sha": "x", "user_msg_sha": "y", "completion": ANSWER, "thinking": "hm",
            "usage": {"input_tokens": 1000, "output_tokens": 2000, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 500},
            "stop_reason": "end_turn", "error": None, "batch_id": "msgbatch_1", "raw_id": None,
            "http_status": None, "unparsed": False, "no_text": False, **kw}


def test_a_directory_written_by_the_previous_version_resumes_scores_and_costs_the_same(build):
    pdir, _tup, _s, sp, _tmp = build
    assert R.IDENTITY_KEYS == ("provider", "model", "effort", "thinking", "max_tokens", "api_mode",
                               "prompt_version", "system_prompt_sha256", "sample_fingerprint",
                               "industry", "present_in_q0", "build_suffix")
    origins = R.prepare_origins(R.BuildPaths.resolve(pdir, TAG), build[2].sample)[0]
    n = len(origins)
    a, b = 4, 9                         # batch 1: origins[:a] (collected); batch 2: origins[a:b]
    ids = [o.custom_id for o in origins]
    run_dir = _run_dir(build, CLAUDE)
    run_dir.mkdir(parents=True)
    system = load_system_prompt("unstructured")
    meta = {**OLD_META, "system_prompt_sha256": sha256_hex(system),
            "system_prompt_sha": short_sha(system),
            "sample_fingerprint": origins_fingerprint(read_sample(sp)), "sample_n_origins": n,
            "build_suffix": f"pf_full__{TAG}"}
    (run_dir / R.RUN_META).write_text(json.dumps(meta, indent=2))
    (run_dir / "batch_output__msgbatch_1.jsonl").write_text(
        "".join(json.dumps(_msg_line(c)) + "\n" for c in ids[:a]))
    (run_dir / R.BATCH_SIDECAR).write_text(json.dumps({"batches": [
        _old_batch("msgbatch_1", a, "1/2", collected=True, collected_at="2026-12-11T23:09:22.9+00:00",
                   output_files=["batch_output__msgbatch_1.jsonl"],
                   final_status={"id": "msgbatch_1", "processing_status": "ended",
                                 "request_counts": {"succeeded": a}},
                   n_succeeded=a, n_errored=0, n_unparsed=0, n_no_text=0, n_processed_reported=a),
        _old_batch("msgbatch_2", b - a, "2/2")]}, indent=2))
    (run_dir / R.RESPONSES).write_text(
        "".join(json.dumps(_old_record(o)) + "\n" for o in origins[:a]))

    def report():
        df, rep = build_forecast(run_dir, str(pdir), TAG, str(sp))
        return df, rep, summarize_cost(_resp(run_dir), CLAUDE, batch=True, max_tokens=64000)
    df0, rep0, cost0 = report()         # what the previous version's files score and cost
    assert rep0["n_origins_scored"] == a and cost0["billed_calls"] == a

    wire = AnthropicBatchWire()
    wire.submits = [ids[:a], ids[a:b]]  # the provider's side of the two batches
    s = R.run(_cfg(build, mode="batch"), wire.provider)      # resumes batch 2, sends nothing new
    assert len(wire.submits) == 2 and s["answered"] == b
    assert (run_dir / R.RUN_META).read_text() == json.dumps(meta, indent=2)   # left as written
    s = R.run(_cfg(build, mode="batch"), wire.provider)      # only the origins without an answer
    assert wire.submits[2] == ids[b:] and s["answered"] == n
    df1, rep1, cost1 = report()
    assert rep1["n_origins_scored"] == n and cost1["billed_calls"] == n
    assert cost1["tokens"]["input_tokens"] == cost0["tokens"]["input_tokens"] * n // a
    assert len(df1) > len(df0)
    assert [x["collected"] for x in json.loads((run_dir / R.BATCH_SIDECAR).read_text())["batches"]] \
        == [True, True, True]


def test_a_submission_marker_written_by_the_previous_version_still_stops_the_run(build):
    wire, run_dir = _stale_run(build)   # the marker is the previous version's own format
    marker = json.loads((run_dir / R.BATCH_SIDECAR).read_text())["batches"][0]
    assert {"batch_id", "started_at", "collected", "n_requests", "submit_error"} <= set(marker)
    with pytest.raises(SystemExit, match="never got an id"):
        R.run(_cfg(build, mode="batch"), wire.provider)
