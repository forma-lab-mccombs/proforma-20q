"""Small leftovers of the LLM track: the adoption guards, a stream that drops
after its final message_delta, the pending count of a --limit'ed --no-wait
rerun, and run directories written by the previous version. Fake transports
only -- no network, no keys, no spend."""
from __future__ import annotations

import json

import pandas as pd
import pytest

httpx = pytest.importorskip("httpx")

from llm_synth import TAG, no_network  # noqa: F401,E402
from test_llm_raw_archive import (  # noqa: F401,E402
    ANSWER,
    CLAUDE,
    AnthropicBatchWire,
    _batch_entry,
    _cfg,
    _client,
    _events,
    _n_origins,
    _raw,
    _resp,
    _run_dir,
    _sse,
    build,
    no_calls,
)
from test_llm_review_fixes import FlakyCreate, _stale_run  # noqa: F401,E402

from proforma20q.llm import archive as A  # noqa: E402
from proforma20q.llm import providers as PV  # noqa: E402
from proforma20q.llm import run as R  # noqa: E402


# ---------------------------------------------------------------------------
# --adopt-batch: the id must not belong to another run, and the batch must have
# been created after this submission started (and within 24 hours of it)
# ---------------------------------------------------------------------------
def _with_status(wire, **extra):
    """Add ``extra`` (a dict, or a callable returning one) to every batch status
    the fake provider answers."""
    real = wire.handle

    def handle(req):
        r = real(req)
        if req.method == "GET" and "/v1/messages/batches/" in req.url.path \
                and not req.url.path.endswith("/results"):
            j = json.loads(r.content)
            j.update(extra() if callable(extra) else extra)
            return httpx.Response(200, json=j)
        return r
    wire.provider.http_client = _client(handle)


def _started(run_dir) -> pd.Timestamp:
    return pd.Timestamp(_batch_entry(run_dir)["started_at"])


def test_adopt_refuses_an_id_that_belongs_to_a_sibling_run_directory(build, capsys):
    wire, run_dir = _stale_run(build)
    other = run_dir.parent / "unstructured__some_other_model"       # a run under the same --out
    other.mkdir()
    (other / R.BATCH_SIDECAR).write_text(json.dumps({"batches": [
        {"batch_id": "msgbatch_1", "n_requests": _n_origins(build)},
        {"batch_id": "msgbatch_8", "previous_adopted_ids": ["msgbatch_6"]}]}))
    polls = wire.polls
    before = (run_dir / R.BATCH_SIDECAR).read_text()
    for bid in ("msgbatch_1", "msgbatch_8", "msgbatch_6"):
        with pytest.raises(SystemExit, match="another run directory") as ei:
            R.run(_cfg(build, mode="batch", adopt_batch=bid), wire.provider)
        assert "unstructured__some_other_model" in str(ei.value)
    assert wire.polls == polls                                    # refused before any request
    assert (run_dir / R.BATCH_SIDECAR).read_text() == before      # unchanged
    # an id that is in no sibling is adopted, and what was compared is printed
    (other / R.BATCH_SIDECAR).write_text(json.dumps({"batches": [{"batch_id": "msgbatch_77"}]}))
    capsys.readouterr()
    s = R.run(_cfg(build, mode="batch", adopt_batch="msgbatch_1"), wire.provider)
    assert s["answered"] == _n_origins(build)
    assert "not in the batch.json of 1 other run directory" in capsys.readouterr().out


@pytest.mark.parametrize("when, ok", [
    (pd.Timedelta(minutes=-16), False),            # earlier than the clock-skew tolerance
    (pd.Timedelta(seconds=-30), True),             # local clock a little ahead: still adopted
    (pd.Timedelta(hours=25), False),               # created a day after it
    (pd.Timedelta(seconds=30), True),
    (pd.Timedelta(hours=23), True),
], ids=["16min-before", "30s-before", "after-24h", "just-after", "within-24h"])
@pytest.mark.parametrize("fmt", ["iso", "unix"])
def test_adopt_checks_the_creation_time_when_the_status_has_one(build, capsys, when, ok, fmt):
    wire, run_dir = _stale_run(build)
    at = _started(run_dir) + when
    stamp = at.strftime("%Y-%m-%dT%H:%M:%S.%fZ") if fmt == "iso" else int(at.timestamp())
    _with_status(wire, created_at=stamp)
    before = (run_dir / R.BATCH_SIDECAR).read_text()
    if ok:
        s = R.run(_cfg(build, mode="batch", adopt_batch="msgbatch_1"), wire.provider)
        assert s["answered"] == _n_origins(build) and wire.creates == 1
        assert "between 15 minutes before and 24 hours after" in capsys.readouterr().out
    else:
        with pytest.raises(SystemExit, match="does not match") as ei:
            R.run(_cfg(build, mode="batch", adopt_batch="msgbatch_1"), wire.provider)
        assert "the submission started" in str(ei.value)           # what was compared
        assert (run_dir / R.BATCH_SIDECAR).read_text() == before


def test_adopt_without_a_creation_time_still_works_and_says_so(build, capsys):
    wire, _run_dir_ = _stale_run(build)                            # the fake status has no created_at
    R.run(_cfg(build, mode="batch", adopt_batch="msgbatch_1"), wire.provider)
    assert "the status gives no creation time" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Anthropic sync: a connection that drops after the final message_delta
# ---------------------------------------------------------------------------
def _dropping(body: str, cut: str):
    """A handler whose stream delivers ``body`` up to (and including) the
    first occurrence of ``cut``, then dies."""
    head = (body[: body.index(cut) + len(cut)] + "\r\n\r\n").encode("utf-8")   # whole events

    def stream():
        yield head
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message")

    def handler(req):
        return httpx.Response(200, content=stream(), headers={"content-type": "text/event-stream"})
    return handler, head


def _provider(handler, sink=None):
    p = PV.AnthropicProvider(model=CLAUDE, api_key="sk-test-key-0001", http_client=_client(handler))
    p._sleep = lambda s: None
    p.raw_sink = sink
    return p


def test_a_stream_that_drops_after_the_final_message_delta_is_a_complete_answer(tmp_path):
    raw = A.RawArchive(tmp_path / R.RAW_RESPONSES, {"provider": "anthropic", "model": CLAUDE})
    body = _sse(_events({"type": "text_delta", "text": "Q1: a=1"}))
    handler, head = _dropping(body, '"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}}')
    assert b"message_stop" not in head                       # the closing event never arrived
    c = _provider(handler, raw.write).complete("SYS", "USER", "cid1")
    assert c.text == "Q1: a=1" and c.error is None and not c.unparsed and not c.truncated
    assert c.stop_reason == "end_turn" and c.usage["output_tokens"] == 9
    (rec,) = [r for r in A.iter_jsonl(tmp_path / R.RAW_RESPONSES)]
    assert rec["outcome"] == "final" and rec["raw_id"] == c.raw_id and rec["http_status"] == 200
    assert A.unpack_lines(rec["sse_gzip_b64"])[-1] == "" and not any("message_stop" in x for x in A.unpack_lines(rec["sse_gzip_b64"]))


def test_a_stream_that_drops_before_a_stop_reason_is_still_interrupted(tmp_path):
    raw = A.RawArchive(tmp_path / R.RAW_RESPONSES, {"provider": "anthropic", "model": CLAUDE})
    body = _sse(_events({"type": "text_delta", "text": "Q1: a=1"}))
    handler, _ = _dropping(body, '"text": "Q1: a=1"}')              # after output began, before message_delta
    with pytest.raises(PV.ProviderError, match=PV.STREAM_INTERRUPTED):
        _provider(handler, raw.write).complete("SYS", "USER", "cid1")
    (rec,) = [r for r in A.iter_jsonl(tmp_path / R.RAW_RESPONSES)]
    assert rec["outcome"] == "failed"
    # a message_delta whose stop_reason is still null is not a final one
    body = body.replace('"stop_reason": "end_turn"', '"stop_reason": null')
    handler, _ = _dropping(body, '"usage": {"output_tokens": 9}}')
    with pytest.raises(PV.ProviderError, match=PV.STREAM_INTERRUPTED):
        _provider(handler, None).complete("SYS", "USER", "cid2")


def test_run_records_the_answer_of_a_dropped_closing_event_and_does_not_resend_it(build):
    n = _n_origins(build)
    body = _sse(_events({"type": "text_delta", "text": ANSWER}))
    handler, _ = _dropping(body, '"usage": {"output_tokens": 9}}')
    s = R.run(_cfg(build, mode="sync"), _provider(handler))
    assert s["answered"] == n and s["sync_errors"] == 0 and s["sync_stream_interrupted"] == 0
    assert all(r["completion"] == ANSWER and not r["error"] for r in _resp(_run_dir(build, CLAUDE)))
    assert R.run(_cfg(build, mode="sync"), no_calls(CLAUDE))["n_todo"] == 0


# ---------------------------------------------------------------------------
# --no-wait rerun with --limit: the count of origins pending in the batches
# ---------------------------------------------------------------------------
def test_no_wait_rerun_with_limit_reports_what_sits_in_the_batches(build, capsys):
    wire = AnthropicBatchWire()
    n = _n_origins(build)
    R.run(_cfg(build, mode="batch", wait=False, max_batch_requests=-(-n // 2)), wire.provider)
    k = len(json.loads((_run_dir(build, CLAUDE) / R.BATCH_SIDECAR).read_text())["batches"])
    assert k == 2
    capsys.readouterr()
    wire.provider.poll_batch = lambda bid, max_polls=None: {"id": bid, "processing_status": "in_progress"}
    R.run(_cfg(build, mode="batch", wait=False, limit=3), wire.provider)
    out = capsys.readouterr().out
    assert f"{n:,} without an answer yet, pending in 2 uncollected batch(es)" in out
    assert " 3 without an answer yet" not in out

