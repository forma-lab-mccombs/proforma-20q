"""Review fixes to the LLM track's batch bookkeeping: no batch is submitted
twice, none is given up on the strength of a status alone, one process per
run directory, and the usage of every paid reply is counted. Fake
transports only -- no network, no keys, no spend."""
from __future__ import annotations

import json
import os
import socket

import pytest

httpx = pytest.importorskip("httpx")

from llm_synth import TAG, no_network  # noqa: F401,E402
from test_llm_raw_archive import (  # noqa: F401,E402
    CLAUDE,
    ENV,
    GPT,
    AnthropicBatchWire,
    PortkeyWire,
    _batch_entry,
    _cfg,
    _client,
    _msg_line,
    _n_origins,
    _raw_all,
    _resp,
    _run_dir,
    build,
    chat_body,
    no_calls,
    openai_sync,
    portkey_env,
)

from proforma20q.llm import providers as PV  # noqa: E402
from proforma20q.llm import run as R  # noqa: E402
from proforma20q.llm.cost import DEFAULT_RATES, summarize_cost  # noqa: E402


def _sidecar(run_dir):
    return json.loads((run_dir / R.BATCH_SIDECAR).read_text())["batches"]


# ---------------------------------------------------------------------------
# 2. a batch create that may have been accepted is never resubmitted
# ---------------------------------------------------------------------------
class FlakyCreate(AnthropicBatchWire):
    """The first create answers ``first`` (an httpx.Response, or an exception
    to raise AFTER the provider recorded the batch); later ones succeed."""

    def __init__(self, first, **kw):
        super().__init__(**kw)
        self.first = first
        self.creates = 0

    def handle(self, req):
        if req.method == "POST" and req.url.path == "/v1/messages/batches":
            self.creates += 1
            if self.creates == 1:
                if isinstance(self.first, Exception):
                    self.submits.append([r["custom_id"] for r in json.loads(req.content)["requests"]])
                    raise self.first
                if self.first.status_code < 500 and self.first.status_code != 200:
                    return self.first
                # the provider accepted it (5xx after creating, or an id-less 200)
                self.submits.append([r["custom_id"] for r in json.loads(req.content)["requests"]])
                return self.first
        return super().handle(req)


@pytest.mark.parametrize("first", [
    httpx.Response(500, json={"error": {"message": "upstream"}}),
    httpx.Response(502, text="<html>bad gateway</html>"),
    httpx.Response(200, text="not json at all"),
    httpx.Response(200, json={"processing_status": "in_progress"}),        # no id
    httpx.Response(409, json={"error": {"message": "conflict"}}),
    httpx.Response(429, json={"error": {"message": "slow down"}}),
    httpx.ReadTimeout("read timed out"),
    httpx.RemoteProtocolError("connection closed mid-response"),
], ids=["500", "502", "200-not-json", "200-no-id", "409", "429", "read-timeout", "dropped"])
def test_an_ambiguous_batch_create_keeps_its_marker_and_is_never_resubmitted(build, capsys, first):
    wire = FlakyCreate(first)
    n = _n_origins(build)
    with pytest.raises(PV.ProviderError) as ei:
        R.run(_cfg(build, mode="batch"), wire.provider)
    assert ei.value.batch_maybe_created is True
    run_dir = _run_dir(build, CLAUDE)
    (b,) = _sidecar(run_dir)
    assert b["batch_id"] is None and b["n_requests"] == n and b["submit_error"]
    out = capsys.readouterr().out
    assert "GET https://api.anthropic.com/v1/messages/batches" in out and "--adopt-batch" in out
    # the next run stops, says where to look and what to do, and sends nothing
    for mode in ("batch", "sync"):
        with pytest.raises(SystemExit) as stop:
            R.run(_cfg(build, mode=mode), wire.provider)
        if mode == "batch":
            msg = str(stop.value)
            assert "never got an id" in msg and "/v1/messages/batches" in msg
            assert "--adopt-batch <batch id>" in msg and "--clear-unsubmitted-batch" in msg
    assert wire.creates == 1


def test_adopt_batch_collects_the_batch_the_provider_did_accept(build, capsys):
    wire = FlakyCreate(httpx.ReadTimeout("read timed out"))
    n = _n_origins(build)
    with pytest.raises(PV.ProviderError):
        R.run(_cfg(build, mode="batch"), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    s = R.run(_cfg(build, mode="batch", adopt_batch="msgbatch_1"), wire.provider)
    assert s["answered"] == n and wire.creates == 1 and len(wire.submits) == 1
    (b,) = _sidecar(run_dir)
    assert b["batch_id"] == "msgbatch_1" and b["adopted_by"] == "--adopt-batch" and b["collected"]
    # the same command again: nothing to adopt any more, nothing sent
    R.run(_cfg(build, mode="batch", adopt_batch="msgbatch_1"), wire.provider)
    assert wire.creates == 1
    with pytest.raises(SystemExit, match="no submission without an id"):
        R.run(_cfg(build, mode="batch", adopt_batch="msgbatch_77"), wire.provider)


def test_clear_unsubmitted_batch_gives_it_up_knowingly(build):
    wire = FlakyCreate(httpx.Response(503, json={"error": {"message": "down"}}))
    n = _n_origins(build)
    with pytest.raises(PV.ProviderError):
        R.run(_cfg(build, mode="batch"), wire.provider)
    s = R.run(_cfg(build, mode="batch", clear_unsubmitted_batch=True), wire.provider)
    assert s["answered"] == n and wire.creates == 2
    first, second = _sidecar(_run_dir(build, CLAUDE))
    assert first["cleared"] and first["batch_id"] is None          # kept, marked, not deleted
    assert second["collected"]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 422])
def test_a_definite_rejection_removes_the_marker(build, status):
    wire = FlakyCreate(httpx.Response(status, json={"error": {"message": "rejected"}}))
    with pytest.raises(PV.ProviderError) as ei:
        R.run(_cfg(build, mode="batch"), wire.provider)
    assert ei.value.batch_maybe_created is False
    assert _sidecar(_run_dir(build, CLAUDE)) == []
    s = R.run(_cfg(build, mode="batch"), wire.provider)             # a rerun submits normally
    assert s["answered"] == _n_origins(build) and wire.creates == 2


def test_no_connection_means_nothing_was_sent(build):
    wire = FlakyCreate(httpx.ConnectError("refused"))
    with pytest.raises(PV.ProviderError) as ei:
        R.run(_cfg(build, mode="batch"), wire.provider)
    assert ei.value.batch_maybe_created is False and _sidecar(_run_dir(build, CLAUDE)) == []


class OpenAIBatchWire:
    def __init__(self, upload=None, create=None):
        self.upload, self.create = upload, create
        self.creates = 0
        self.provider = PV.OpenAIProvider(model=GPT, api_key="sk-test-key-0001", poll_secs=0,
                                          http_client=_client(self.handle))

    def handle(self, req):
        if req.url.path == "/v1/files":
            return self.upload or httpx.Response(200, json={"id": "file-in-1"})
        if req.method == "POST" and req.url.path == "/v1/batches":
            self.creates += 1
            return self.create or httpx.Response(200, json={"id": "batch_1"})
        raise AssertionError(f"unexpected {req.method} {req.url}")


def test_openai_upload_failures_create_nothing_and_create_failures_are_kept(build):
    run_dir = _run_dir(build, GPT)
    for upload in (httpx.Response(500, text="x"), httpx.Response(200, json={"no": "id"})):
        w = OpenAIBatchWire(upload=upload)
        with pytest.raises(PV.ProviderError) as ei:
            R.run(_cfg(build, mode="batch", wait=False), w.provider)
        assert ei.value.batch_maybe_created is False and w.creates == 0
        assert _sidecar(run_dir) == []
    w = OpenAIBatchWire(create=httpx.Response(504, text="gateway timeout"))
    with pytest.raises(PV.ProviderError):
        R.run(_cfg(build, mode="batch", wait=False), w.provider)
    (b,) = _sidecar(run_dir)
    assert b["batch_id"] is None and b["input_file_id"] == "file-in-1"   # what to look for
    with pytest.raises(SystemExit, match="file-in-1") as stop:
        R.run(_cfg(build, mode="batch"), w.provider)
    assert "/v1/batches" in str(stop.value) and w.creates == 1


def test_batch_create_and_final_status_bodies_are_archived(build):
    wire = AnthropicBatchWire()
    R.run(_cfg(build, mode="batch"), wire.provider)
    extra = [r for r in _raw_all(_run_dir(build, CLAUDE)) if r.get("kind") in
             ("batch_submit", "batch_status")]
    assert [r["kind"] for r in extra] == ["batch_submit", "batch_status"]
    assert extra[0]["raw"]["id"] == "msgbatch_1" and extra[0]["outcome"] == "batch_create"
    assert extra[1]["raw"]["processing_status"] == "ended" and extra[1]["batch_id"] == "msgbatch_1"


# ---------------------------------------------------------------------------
# 3. one process per run directory
# ---------------------------------------------------------------------------
def test_a_held_lock_refuses_a_second_run_and_is_broken_only_on_request(build):
    run_dir = _run_dir(build, GPT)
    run_dir.mkdir(parents=True)
    held = {"pid": 999999, "host": "other-host", "what": "llm run", "started_at": "then",
            "token": "t"}
    (run_dir / R.LOCK_FILE).write_text(json.dumps(held))
    for cfg in (_cfg(build, mode="sync", limit=1), _cfg(build, mode="batch"),
                _cfg(build, mode="batch", wait=False)):
        with pytest.raises(SystemExit, match="--break-lock") as ei:
            R.run(cfg, no_calls())
        assert "other-host" in str(ei.value) and "999999" in str(ei.value)
    with pytest.raises(SystemExit, match="in use"):
        with R.RunLock(run_dir, what="llm reparse"):
            pass
    assert json.loads((run_dir / R.LOCK_FILE).read_text()) == held      # never auto-broken
    R.run(_cfg(build, dry_run=True), no_calls())                       # a dry run needs no lock
    p = openai_sync(lambda i, req: chat_body())
    R.run(_cfg(build, mode="sync", limit=1, break_lock=True), p)
    assert len(p.calls) == 1 and not (run_dir / R.LOCK_FILE).exists()  # released at the end


def test_the_lock_is_held_during_the_run_and_released_on_failure(build):
    run_dir = _run_dir(build, GPT)
    seen = []

    def respond(i, req):
        lock = json.loads((run_dir / R.LOCK_FILE).read_text())
        seen.append(lock)
        if i == 2:
            # a second process trying the same directory now is refused
            with pytest.raises(SystemExit, match="in use"):
                R.run(_cfg(build, mode="sync", limit=1), no_calls())
            raise KeyboardInterrupt
        return chat_body()

    with pytest.raises(KeyboardInterrupt):
        R.run(_cfg(build, mode="sync", limit=3), openai_sync(respond))
    assert seen[0]["pid"] == os.getpid() and seen[0]["host"] == socket.gethostname()
    assert not (run_dir / R.LOCK_FILE).exists()
    # reparse takes it too
    (run_dir / R.LOCK_FILE).write_text("{}")
    with pytest.raises(SystemExit, match="in use"):
        R.reparse(run_dir)
    assert R.reparse(run_dir, break_lock=True)["unparsed_before"] == 0
    assert not (run_dir / R.LOCK_FILE).exists()


# ---------------------------------------------------------------------------
# 4. no batch is given up on the strength of a status alone
# ---------------------------------------------------------------------------
def test_a_batch_reported_failed_with_no_results_is_blocked_until_released(build, portkey_env):
    n = _n_origins(build)
    wire = PortkeyWire(n, batch_route="portkey")
    real = wire.handle

    def failed_status(req):
        if req.method == "GET" and req.url.path == "/v1/batches/msgbatch_1":
            wire.hits.append(f"GET {req.url.path}")
            return httpx.Response(200, json={"id": "msgbatch_1", "status": "failed",
                                             "request_counts": {"total": n, "completed": 0,
                                                                "failed": n}})
        return real(req)
    wire.provider.http_client = _client(failed_status)
    wire.output_body = b""
    run_dir = _run_dir(build, CLAUDE)
    with pytest.raises(SystemExit, match="--resubmit-failed-batch") as ei:
        R.run(_cfg(build, mode="batch"), wire.provider)
    assert 'reports "batch failed"' in str(ei.value)
    b = _batch_entry(run_dir)
    assert not b["collected"] and b["problem"] == "batch failed"
    with pytest.raises(SystemExit):                                    # still blocked
        R.run(_cfg(build, mode="batch"), wire.provider)
    with pytest.raises(SystemExit, match="uncollected batch"):
        R.run(_cfg(build, mode="sync"), wire.provider)
    assert len(wire.submits) == 1
    R.run(_cfg(build, mode="batch", resubmit_failed_batch=("msgbatch_1",)), wire.provider)
    assert _batch_entry(run_dir)["collected"] and len(wire.submits) == 1
    wire.provider.http_client = _client(real)
    wire.output_body = None
    s = R.run(_cfg(build, mode="batch"), wire.provider)                # now resubmitted
    assert len(wire.submits) == 2 and s["answered"] == n


def test_unattributed_lines_with_origins_still_missing_block_collection(build):
    """Half the lines name their origin, half do not: the batch must stay
    uncollected (the unnamed lines may be the missing origins' answers)."""
    seen = []

    def half(cid):
        seen.append(cid)
        line = _msg_line(cid)
        return line if len(seen) % 2 else {"request_ref": cid, "result": line["result"]}
    wire = AnthropicBatchWire(make_line=half)
    n = _n_origins(build)
    with pytest.raises(SystemExit, match="could not be matched"):
        R.run(_cfg(build, mode="batch"), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    b = _batch_entry(run_dir)
    n_named = (n + 1) // 2
    assert not b["collected"] and b["collect_blocked"]["n_results"] == n_named
    assert b["collect_blocked"]["n_unattributed"] == n - n_named
    assert len(_resp(run_dir)) == n_named                              # returned results kept
    with pytest.raises(SystemExit, match="could not be matched"):
        R.run(_cfg(build, mode="batch"), wire.provider)
    assert len(wire.submits) == 1 and len(_resp(run_dir)) == n_named  # nothing resubmitted


# ---------------------------------------------------------------------------
# --max-batch-requests
# ---------------------------------------------------------------------------
def test_max_batch_requests_splits_each_origin_into_exactly_one_batch(build):
    wire = AnthropicBatchWire()
    n = _n_origins(build)
    s = R.run(_cfg(build, mode="batch", max_batch_requests=10), wire.provider)
    ids = [cid for sub in wire.submits for cid in sub]
    assert len(wire.submits) == -(-n // 10) and all(len(x) <= 10 for x in wire.submits)
    assert len(ids) == len(set(ids)) == n and s["answered"] == n
    parts = [b["part"] for b in _sidecar(_run_dir(build, CLAUDE))]
    assert parts == [f"{k}/{len(wire.submits)}" for k in range(1, len(wire.submits) + 1)]
    R.run(_cfg(build, mode="batch", max_batch_requests=10), wire.provider)
    assert len(wire.submits) == -(-n // 10)
    with pytest.raises(SystemExit, match="at least 1"):
        R.run(_cfg(build, mode="batch", max_batch_requests=0), wire.provider)


def test_an_interrupted_multi_batch_submit_never_resubmits_an_accepted_chunk(build):
    n = _n_origins(build)
    wire = AnthropicBatchWire()
    calls = {"n": 0}

    def second_times_out(req):
        if req.method == "POST" and req.url.path == "/v1/messages/batches":
            calls["n"] += 1
            if calls["n"] == 2:                 # accepted, but the reply never arrives
                wire.submits.append([r["custom_id"] for r in json.loads(req.content)["requests"]])
                raise httpx.ReadTimeout("timed out")
        return wire.handle(req)
    wire.provider.http_client = _client(second_times_out)
    with pytest.raises(PV.ProviderError):
        R.run(_cfg(build, mode="batch", max_batch_requests=20), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    first, second = _sidecar(run_dir)
    assert first["batch_id"] == "msgbatch_1" and second["batch_id"] is None
    with pytest.raises(SystemExit, match="never got an id"):
        R.run(_cfg(build, mode="batch", max_batch_requests=20), wire.provider)
    assert calls["n"] == 2
    # the user found it: adopt, collect both, then the rest is sent once
    R.run(_cfg(build, mode="batch", max_batch_requests=20, adopt_batch="msgbatch_2"), wire.provider)
    assert calls["n"] == 2
    s = R.run(_cfg(build, mode="batch", max_batch_requests=20), wire.provider)
    ids = [cid for sub in wire.submits for cid in sub]
    assert len(ids) == len(set(ids)) == n and s["answered"] == n
    assert all(b.get("collected") for b in _sidecar(run_dir))


def test_interrupt_between_chunks_then_clear(build, monkeypatch):
    n = _n_origins(build)
    wire = AnthropicBatchWire()
    real = PV.AnthropicProvider.submit_batch
    calls = {"n": 0}

    def submit(self, items):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(self, items)
    monkeypatch.setattr(PV.AnthropicProvider, "submit_batch", submit)
    with pytest.raises(KeyboardInterrupt):
        R.run(_cfg(build, mode="batch", max_batch_requests=25), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    assert [b["batch_id"] for b in _sidecar(run_dir)] == ["msgbatch_1", None]
    R.run(_cfg(build, mode="batch", max_batch_requests=25, clear_unsubmitted_batch=True),
          wire.provider)
    s = R.run(_cfg(build, mode="batch", max_batch_requests=25), wire.provider)
    ids = [cid for sub in wire.submits for cid in sub]
    assert len(ids) == len(set(ids)) == n == s["answered"]


# ---------------------------------------------------------------------------
# A/B/C: the fallback is on record; --no-wait checks once; a new batch is announced
# ---------------------------------------------------------------------------
def test_the_results_fallback_is_printed_and_recorded(build, portkey_env, capsys):
    n = _n_origins(build)
    wire = PortkeyWire(n)
    R.run(_cfg(build, mode="batch"), wire.provider)
    b = _batch_entry(_run_dir(build, CLAUDE))
    tried = b["download_attempts"]["batch_output__msgbatch_1.jsonl"]
    assert [(t["url"].rsplit("/", 2)[-1], t["status"]) for t in tried] == [
        ("results", 500), ("output", 200)]
    assert "served by the fallback route" in capsys.readouterr().out


def test_no_wait_rerun_checks_once_and_collects_when_ended(build):
    wire = AnthropicBatchWire()
    status = {"ended": False}
    real = wire.handle

    def handle(req):
        if req.method == "GET" and req.url.path.endswith("/msgbatch_1") and not status["ended"]:
            wire.polls += 1
            return httpx.Response(200, json={"id": "msgbatch_1", "processing_status": "in_progress",
                                             "request_counts": {"processing": 3}})
        return real(req)
    wire.provider.http_client = _client(handle)
    n = _n_origins(build)
    R.run(_cfg(build, mode="batch", wait=False), wire.provider)
    assert wire.polls == 0
    s = R.run(_cfg(build, mode="batch", wait=False), wire.provider)    # one check, still running
    assert wire.polls == 1 and s["answered"] == 0
    status["ended"] = True
    s = R.run(_cfg(build, mode="batch", wait=False), wire.provider)    # one check: ended, collected
    assert s["answered"] == n and _batch_entry(_run_dir(build, CLAUDE))["collected"]


def test_a_new_batch_after_collected_ones_is_announced(build, capsys):
    wire = AnthropicBatchWire()
    R.run(_cfg(build, mode="batch", limit=5), wire.provider)
    capsys.readouterr()
    R.run(_cfg(build, mode="batch", limit=7), wire.provider)
    out = capsys.readouterr().out
    assert "1 collected batch(es) and 5 answered origin(s)" in out
    assert "about to submit 7 NEW request(s)" in out


# ---------------------------------------------------------------------------
# 6/D/E: usage and cost
# ---------------------------------------------------------------------------
def test_an_unparsed_reply_still_carries_its_usage_and_cost_counts_the_rest(build, capsys):
    from proforma20q.llm.cli import _print_cost
    wrapped = {"gateway": "v9", "data": {"choices": "??",
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 7}}}
    p = openai_sync(lambda i, req: wrapped if i == 1 else {"gateway": "v9"})
    R.run(_cfg(build, mode="sync", limit=2), p)
    recs = _resp(_run_dir(build, GPT))
    assert recs[0]["unparsed"] and recs[0]["usage"]["output_tokens"] == 7
    assert recs[1]["unparsed"] and not any((recs[1]["usage"] or {}).values())
    c = summarize_cost(recs, "gpt-5.5")
    assert c["tokens"]["output_tokens"] == 7 and c["answered_without_usage"] == 1
    _print_cost(c)
    assert "1 answered call(s) have no recorded usage" in capsys.readouterr().out
    # the parser raising: usage still found in the payload
    anth = PV.AnthropicProvider(model=CLAUDE, api_key="k")
    c = anth.extract("a", {"custom_id": "a", "result": {"type": "succeeded_v2", "message": {
        "usage": {"input_tokens": 11, "output_tokens": 22}}}}, batch=True)
    assert c.unparsed and c.usage["input_tokens"] == 11 and c.usage["output_tokens"] == 22
    assert anth.usage_from_raw(["x", {"y": None}]) is None             # never raises


def test_openai_cache_write_tokens_are_split_out_and_priced_once():
    chat = PV.OpenAIProvider(model=GPT, api_key="k")
    c = chat.parse_body("a", {**chat_body(), "usage": {
        "prompt_tokens": 1000, "completion_tokens": 50,
        "prompt_tokens_details": {"cached_tokens": 300, "cache_write_tokens": 200}}})
    assert c.usage == {"input_tokens": 500, "output_tokens": 50,
                       "cache_creation_input_tokens": 200, "cache_read_input_tokens": 300}
    resp = PV.OpenAIProvider(model=GPT, api_key="k", api_mode="responses")
    c = resp.parse_body("a", {"status": "completed", "output": [{"type": "message", "content": [
        {"type": "output_text", "text": "Q1"}]}], "usage": {
            "input_tokens": 1000, "output_tokens": 50,
            "input_tokens_details": {"cached_tokens": 300, "cache_write_tokens": 200}}})
    assert c.usage["input_tokens"] == 500 and c.usage["cache_creation_input_tokens"] == 200
    # priced once: a cache write at the input rate costs what it did as plain input
    split = summarize_cost([{"usage": c.usage}], "gpt-5.5", batch=False)
    plain = summarize_cost([{"usage": {"input_tokens": 700, "output_tokens": 50,
                                       "cache_read_input_tokens": 300}}], "gpt-5.5", batch=False)
    assert split["cost_usd"] == pytest.approx(plain["cost_usd"])
    # an old record (no cache-write detail) prices exactly as before
    old = chat.parse_body("a", {**chat_body(), "usage": {
        "prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 300}}})
    assert old.usage["input_tokens"] == 700 and old.usage["cache_creation_input_tokens"] == 0


def test_gpt_6_2_sol_rate():
    r = DEFAULT_RATES["gpt-6.2-sol"]
    assert (r["input"], r["cache_read"], r["output"]) == (2.00, 0.10, 10.00)
    c = summarize_cost([{"batch_id": "b", "usage": {"input_tokens": 1_000_000, "output_tokens":
                                                    1_000_000, "cache_read_input_tokens": 1_000_000}}],
                       "gpt-6.2-sol")
    assert c["cost_usd"] == pytest.approx(1.00 + 5.00 + 0.05)          # the Batch API column


# ---------------------------------------------------------------------------
# a partial download never makes the missing origins eligible for resubmission
# ---------------------------------------------------------------------------
class PartialWire(AnthropicBatchWire):
    """Serves the first ``keep[k]`` result lines on the k-th download (None:
    all of them), and a status whose counts are ``counts(n)`` (None: no
    counts at all)."""

    def __init__(self, keep=(None,), counts=lambda n: {"succeeded": n}, **kw):
        super().__init__(**kw)
        self.keep, self.counts = list(keep), counts

    def handle(self, req):
        path = req.url.path
        if req.method == "GET" and path.endswith("/results"):
            self.downloads += 1
            ids = self.submits[int(path.split("/")[-2].split("_")[1]) - 1]
            k = self.keep[min(self.downloads, len(self.keep)) - 1]
            body = "".join(json.dumps(self.make_line(cid)) + "\n"
                           for cid in (ids if k is None else ids[:k])).encode()
            return httpx.Response(200, content=body)
        if req.method == "GET" and "/v1/messages/batches/" in path:
            bid = path.rsplit("/", 1)[1]
            n = len(self.submits[int(bid.split("_")[1]) - 1])
            st = {"id": bid, "processing_status": "ended",
                  "results_url": f"https://api.anthropic.com/v1/messages/batches/{bid}/results"}
            if self.counts(n) is not None:
                st["request_counts"] = self.counts(n)
            return httpx.Response(200, json=st)
        return super().handle(req)


def test_a_truncated_download_is_blocked_refetched_and_collected_once(build):
    n = _n_origins(build)
    wire = PartialWire(keep=(n - 5, None))
    run_dir = _run_dir(build, CLAUDE)
    with pytest.raises(SystemExit, match="INCOMPLETE") as ei:
        R.run(_cfg(build, mode="batch"), wire.provider)
    assert f"reports {n:,} request(s) processed" in str(ei.value)
    assert "downloads the results again" in str(ei.value)
    b = _batch_entry(run_dir)
    assert not b["collected"] and b["short_download"]["n_results"] == n - 5
    assert len(_resp(run_dir)) == n - 5                                # what arrived is kept
    with pytest.raises(SystemExit, match="uncollected batch"):         # nothing resubmitted
        R.run(_cfg(build, mode="sync"), wire.provider)
    first = (run_dir / "batch_output__msgbatch_1.jsonl").read_bytes()
    s = R.run(_cfg(build, mode="batch"), wire.provider)                # a second, complete download
    assert s["answered"] == n and wire.downloads == 2 and len(wire.submits) == 1
    assert (run_dir / "batch_output__msgbatch_1.jsonl").read_bytes() == first   # kept, not overwritten
    assert (run_dir / "batch_output__msgbatch_1.redownload1.jsonl").exists()
    recs = _resp(run_dir)
    assert len(recs) == len({r["custom_id"] for r in recs}) == n        # each origin exactly once
    assert _batch_entry(run_dir)["collected"]
    R.run(_cfg(build, mode="batch"), wire.provider)
    assert len(wire.submits) == 1 and wire.downloads == 2


def test_a_download_that_stays_short_stops_until_released(build):
    n = _n_origins(build)
    wire = PartialWire(keep=(n - 5,))
    run_dir = _run_dir(build, CLAUDE)
    with pytest.raises(SystemExit, match="downloads the results again"):
        R.run(_cfg(build, mode="batch"), wire.provider)
    with pytest.raises(SystemExit, match="still incomplete after downloading again") as ei:
        R.run(_cfg(build, mode="batch"), wire.provider)
    assert "--resubmit-failed-batch msgbatch_1" in str(ei.value) and wire.downloads == 2
    with pytest.raises(SystemExit, match="still incomplete"):          # no third download
        R.run(_cfg(build, mode="batch"), wire.provider)
    assert wire.downloads == 2 and len(wire.submits) == 1 and len(_resp(run_dir)) == n - 5
    R.run(_cfg(build, mode="batch", resubmit_failed_batch=("msgbatch_1",)), wire.provider)
    assert _batch_entry(run_dir)["collected"] and len(wire.submits) == 1
    R.run(_cfg(build, mode="batch"), wire.provider)                    # only the 5 missing ones
    assert len(wire.submits) == 2 and len(wire.submits[1]) == 5
    assert set(wire.submits[1]).isdisjoint({r["custom_id"] for r in _resp(run_dir)[:n - 5]})


def test_genuinely_expired_requests_are_collected_and_only_they_resubmitted(build):
    expired = set()

    def line(cid):
        if cid in expired:
            return {"custom_id": cid, "result": {"type": "expired"}}
        return _msg_line(cid)
    wire = PartialWire(make_line=line, counts=lambda n: {"succeeded": n - 2, "expired": 2,
                                                         "errored": 0, "canceled": 0})
    real = wire.handle

    def handle(req):
        if req.method == "POST" and req.url.path == "/v1/messages/batches" and not wire.submits:
            ids = [r["custom_id"] for r in json.loads(req.content)["requests"]]
            expired.update(ids[3:5])
        return real(req)
    wire.provider.http_client = _client(handle)
    run_dir = _run_dir(build, CLAUDE)
    s = R.run(_cfg(build, mode="batch", limit=10), wire.provider)
    assert s["answered"] == 8 and _batch_entry(run_dir)["collected"]
    expired_ids = set(expired)
    assert len(expired_ids) == 2
    expired.clear()
    R.run(_cfg(build, mode="batch", limit=10), wire.provider)
    assert len(wire.submits) == 2 and expired_ids <= set(wire.submits[1])
    # none of the 8 answered origins is sent again
    assert set(wire.submits[1]).isdisjoint(set(wire.submits[0]) - expired_ids)
    assert expired_ids <= set(R.successful(_resp(run_dir)))


def test_a_status_without_counts_and_a_short_file_is_blocked(build):
    n = _n_origins(build)
    wire = PartialWire(keep=(n - 3, n - 3), counts=lambda n: None)
    run_dir = _run_dir(build, CLAUDE)
    with pytest.raises(SystemExit, match="INCOMPLETE") as ei:
        R.run(_cfg(build, mode="batch"), wire.provider)
    assert "reports no counts" in str(ei.value)
    assert not _batch_entry(run_dir)["collected"] and len(_resp(run_dir)) == n - 3
    with pytest.raises(SystemExit, match="still incomplete"):
        R.run(_cfg(build, mode="batch"), wire.provider)
    assert len(wire.submits) == 1


def test_processed_counts_from_each_status_shape():
    f = PV.Provider.batch_processed_count
    assert f({"processing_status": "ended", "request_counts": {
        "processing": 0, "succeeded": 5, "errored": 1, "canceled": 2, "expired": 3}}) == 11
    assert f({"status": "completed", "request_counts": {"total": 9, "completed": 7, "failed": 2}}) == 9
    assert f({"status": None, "request_counts": {"total": 9, "completed": 4, "failed": 0}}) == 4
    assert f({"status": "completed"}) is None and f({"request_counts": {}}) is None
