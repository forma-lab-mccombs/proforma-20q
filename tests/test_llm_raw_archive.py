"""Nothing a provider returns is ever lost: the raw-payload archive, saved
batch outputs, answered-but-unparsed replies, ``llm reparse``, durability and
secrets. Fake transports only -- no network, no keys, no spend."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx")

from llm_synth import TAG, write_build, no_network  # noqa: F401,E402

from proforma20q.llm import archive as A  # noqa: E402
from proforma20q.llm import providers as PV  # noqa: E402
from proforma20q.llm import run as R  # noqa: E402
from proforma20q.llm.cost import summarize_cost  # noqa: E402
from proforma20q.llm.identities import PRIMITIVES  # noqa: E402
from proforma20q.llm.sample import draw_llm_sample, write_sample  # noqa: E402
from proforma20q.llm.score import build_forecast  # noqa: E402

GPT = "gpt-test-model-1"
CLAUDE = "claude-test-model-1"


def _answer(max_h: int = 20) -> str:
    body = ", ".join(f"{a}=100" for a in PRIMITIVES)
    return "\n".join(f"Q{h}: {body}" for h in range(1, max_h + 1))


ANSWER = _answer()
USAGE = {"prompt_tokens": 1000, "completion_tokens": 2000}


def chat_body(text=ANSWER, finish="stop", **message):
    return {"id": "chatcmpl-1", "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": text, **message}}],
            "usage": dict(USAGE)}


@pytest.fixture()
def build(tmp_path):
    pdir, tup = write_build(tmp_path / "processed", n_firms=15)
    s = draw_llm_sample(pdir, TAG, n_firms=4, noise_n=3)
    sp = write_sample(s.sample, tmp_path / "sample.csv")
    return pdir, tup, s, sp, tmp_path


def _cfg(build, **kw):
    pdir, _tup, _s, sp, tmp = build
    return R.RunConfig(processed=str(pdir), tag=TAG, sample=str(sp), out=str(tmp / "runs"), **kw)


def _run_dir(build, model):
    return R.run_dir_for(build[4] / "runs", "unstructured", model)


def _n_origins(build) -> int:
    return len(R.prepare_origins(R.BuildPaths.resolve(build[0], TAG), build[2].sample)[0])


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def openai_sync(respond, **kw):
    """An OpenAIProvider whose every sync call is answered by ``respond(n, request)``
    (n = 1, 2, ...). ``provider.calls`` counts the requests that reached the wire."""
    calls = []

    def handler(req):
        calls.append(req)
        out = respond(len(calls), req)
        return out if isinstance(out, httpx.Response) else httpx.Response(200, json=out)

    kw.setdefault("api_key", "sk-test-key-0001")
    p = PV.OpenAIProvider(model=GPT, http_client=_client(handler), **kw)
    p._sleep = lambda s: None
    p.calls = calls
    return p


def no_calls(model=GPT):
    def handler(req):
        raise AssertionError(f"unexpected request {req.method} {req.url}")
    cls = PV.OpenAIProvider if model == GPT else PV.AnthropicProvider
    return cls(model=model, api_key="sk-test-key-0001", http_client=_client(handler))


def _raw(run_dir):
    """The raw records of model replies (not the batch create / status bodies)."""
    return [r for r in _raw_all(run_dir) if r.get("kind") not in ("batch_submit", "batch_status")]


def _raw_all(run_dir):
    return R.read_archive(run_dir / R.RAW_RESPONSES)


def _resp(run_dir):
    return R.read_archive(run_dir / R.RESPONSES)


# ---------------------------------------------------------------------------
# 1. the raw payload is on disk before anything is extracted from it
# ---------------------------------------------------------------------------
def test_sync_raw_payload_is_archived_verbatim_and_linked(build):
    body = chat_body(logprobs=None, some_new_field={"nested": [1, 2.5, "x\u2028y"]})
    p = openai_sync(lambda n, req: body)
    R.run(_cfg(build, mode="sync", limit=3), p)
    run_dir = _run_dir(build, GPT)
    raws, recs = _raw(run_dir), _resp(run_dir)
    assert len(raws) == len(recs) == 3
    for raw, rec in zip(raws, recs):
        assert raw["raw"] == body                                   # exactly as received
        assert raw["http_status"] == 200 and raw["batch_id"] is None and raw["kind"] == "sync"
        assert raw["custom_id"] == rec["custom_id"] and raw["ts"] and raw["outcome"] == "final"
        assert rec["raw_id"] == raw["raw_id"] and rec["http_status"] == 200
        assert rec["completion"] == ANSWER and rec["unparsed"] is False
    assert len({r["raw_id"] for r in raws}) == 3


def test_raw_record_is_written_before_parsing_and_survives_a_parser_crash(build, monkeypatch):
    run_dir = _run_dir(build, GPT)
    seen_at_parse = []

    def exploding_parser(self, custom_id, body):
        # the payload being parsed is ALREADY on disk
        seen_at_parse.append([r["custom_id"] for r in _raw(run_dir)])
        assert seen_at_parse[-1][-1] == custom_id
        raise KeyError("a field the parser assumed")

    monkeypatch.setattr(PV.OpenAIProvider, "parse_body", exploding_parser)
    p = openai_sync(lambda n, req: chat_body())
    s = R.run(_cfg(build, mode="sync", limit=2), p)
    assert [len(x) for x in seen_at_parse] == [1, 2]
    raws, recs = _raw(run_dir), _resp(run_dir)
    assert [r["raw"] for r in raws] == [chat_body(), chat_body()]       # nothing lost
    assert all(r["unparsed"] and "parser raised KeyError" in r["error"] for r in recs)
    assert [r["raw_id"] for r in recs] == [r["raw_id"] for r in raws]
    assert s["answered_unparsed"] == 2 and s["answered"] == 2


def test_error_and_retried_responses_are_archived_too(build):
    def respond(n, req):
        if n == 1:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        if n == 2:
            return httpx.Response(400, json={"error": {"message": "bad request"}})
        return chat_body()

    p = openai_sync(respond)
    R.run(_cfg(build, mode="sync", limit=2), p)
    run_dir = _run_dir(build, GPT)
    raws, recs = _raw(run_dir), _resp(run_dir)
    assert [(r["http_status"], r["outcome"]) for r in raws] == [
        (429, "retried"), (400, "failed"), (200, "final")]
    assert raws[0]["raw"] == {"error": {"message": "slow down"}}
    assert raws[0]["custom_id"] == raws[1]["custom_id"] == recs[0]["custom_id"]
    assert recs[0]["completion"] is None and "HTTP 400" in recs[0]["error"]
    assert recs[0]["raw_id"] == raws[1]["raw_id"] and recs[0]["http_status"] == 400
    assert not R.answered(recs[0]) and R.answered(recs[1])           # the 400 is retried


def test_non_json_200_body_is_kept_and_not_resent(build):
    p = openai_sync(lambda n, req: httpx.Response(200, text="<html>gateway says hi</html>"))
    s = R.run(_cfg(build, mode="sync", limit=1), p)
    run_dir = _run_dir(build, GPT)
    assert _raw(run_dir)[0]["raw"] == "<html>gateway says hi</html>"
    assert s["answered_unparsed"] == 1
    p2 = openai_sync(lambda n, req: chat_body())
    R.run(_cfg(build, mode="sync", limit=1), p2)
    assert _resp(run_dir)[0]["custom_id"] not in {r["custom_id"] for r in _raw(run_dir)[1:]}


# ---------------------------------------------------------------------------
# 3. answered-but-unparsed: never re-sent; reparse recovers it
# ---------------------------------------------------------------------------
def wrapped_body():
    """A reply in a shape the parser has never seen (a gateway envelope)."""
    return {"gateway": "v9", "result": {"answer_text": ANSWER, "why": "stop"},
            "billing": {"in": 1000, "out": 2000}}


def _teach_parser(monkeypatch):
    original = PV.OpenAIProvider.parse_body

    def parse_body(self, custom_id, body):
        if isinstance(body, dict) and "result" in body and "gateway" in body:
            return PV.Completion(custom_id, body["result"]["answer_text"], None,
                                 {"input_tokens": body["billing"]["in"],
                                  "output_tokens": body["billing"]["out"],
                                  "cache_creation_input_tokens": 0,
                                  "cache_read_input_tokens": 0}, None, body["result"]["why"])
        return original(self, custom_id, body)

    monkeypatch.setattr(PV.OpenAIProvider, "parse_body", parse_body)


def test_unparsed_reply_is_not_resent_and_reparse_recovers_it(build, monkeypatch, capsys):
    from proforma20q.cli import main
    pdir, _tup, _s, sp, _tmp = build
    n = _n_origins(build)
    run_dir = _run_dir(build, GPT)
    p = openai_sync(lambda i, req: wrapped_body())
    s = R.run(_cfg(build, mode="sync"), p)
    out = capsys.readouterr().out
    assert len(p.calls) == n and s["answered_unparsed"] == n and s["answered"] == n
    assert "WARNING" in out and "NOT be sent again" in out
    assert str(run_dir / R.RAW_RESPONSES) in out and "llm reparse" in out
    recs = _resp(run_dir)
    assert all(r["unparsed"] and r["completion"] is None for r in recs)
    assert all(r["error"].startswith(PV.UNPARSED) for r in recs)

    # a rerun sends nothing: the provider DID answer
    again = no_calls()
    s2 = R.run(_cfg(build, mode="sync"), again)
    assert s2["n_todo"] == 0 and s2["already_done"] == n
    # ... and neither does a batch run
    R.run(_cfg(build, mode="batch"), no_calls())

    # score lists them under their own reason, loudly
    _df, rep = build_forecast(run_dir, pdir, TAG, sp)
    assert rep["origins_dropped"] == {"answered_unparsed": n} and rep["n_origins_scored"] == 0
    assert "NOT be sent again" in capsys.readouterr().out

    # reparse with the unchanged parser: still unparsed, exit 1, nothing appended
    assert main(["llm", "reparse", "--run-dir", str(run_dir)]) == 1
    assert len(_resp(run_dir)) == n

    # teach the parser the shape; reparse offline (no key, sockets disabled)
    _teach_parser(monkeypatch)
    assert main(["llm", "reparse", "--run-dir", str(run_dir)]) == 0
    recs = _resp(run_dir)
    assert len(recs) == 2 * n and len(_raw(run_dir)) == n            # appended, nothing rewritten
    new = recs[n:]
    assert all(r["reparsed"] and r["completion"] == ANSWER and not r["unparsed"] for r in new)
    assert {r["raw_id"] for r in new} == {r["raw_id"] for r in recs[:n]}
    assert all(r["usage"]["output_tokens"] == 2000 for r in new)
    _df, rep = build_forecast(run_dir, pdir, TAG, sp)
    assert rep["origins_dropped"] == {} and rep["n_origins_scored"] == n

    # each call is billed once, with the usage the fixed parser read
    c = summarize_cost(recs, GPT)
    assert c["billed_calls"] == n and c["tokens"]["output_tokens"] == 2000 * n
    # idempotent, and still nothing to send
    assert R.reparse(run_dir)["recovered"] == 0 and len(_resp(run_dir)) == 2 * n
    assert R.run(_cfg(build, mode="sync"), no_calls())["n_todo"] == 0


def test_a_reply_with_no_text_is_kept_listed_and_resent_only_on_request(build, capsys):
    """A paid reply with no answer text (OpenAI `length` with no content) is
    answered-with-no-text: listed, never re-sent unless --retry-empty."""
    p = openai_sync(lambda i, req: chat_body(text="", finish="length"))
    s = R.run(_cfg(build, mode="sync", limit=2), p)
    run_dir = _run_dir(build, GPT)
    recs = _resp(run_dir)
    assert s["answered"] == 2 and s["answered_no_text"] == 2 and s["answered_unparsed"] == 0
    assert all(not r["unparsed"] and r["no_text"] and r["error"] == PV.NO_TEXT for r in recs)
    assert len(_raw(run_dir)) == 2                                    # kept all the same
    out = capsys.readouterr().out
    assert "2 origin(s) were ANSWERED with no answer text" in out and "--retry-empty" in out
    assert all(r["custom_id"] in out for r in recs)                    # listed by id
    p2 = openai_sync(lambda i, req: chat_body())
    s2 = R.run(_cfg(build, mode="sync", limit=2), p2)                 # NOT re-sent by default
    assert {r["custom_id"] for r in _resp(run_dir)[2:4]}.isdisjoint({r["custom_id"] for r in recs})
    _df, rep = build_forecast(run_dir, build[0], TAG, build[3])
    assert rep["origins_dropped"]["answered_no_text"] == 2
    assert {d["custom_id"] for d in rep["answered_no_text"]} == {r["custom_id"] for r in recs}
    assert all(d["stop_reason"] == "length" for d in rep["answered_no_text"])
    assert "answered with no answer text" in capsys.readouterr().out
    # --retry-empty: sent again, and then answered
    n_before = len(_resp(run_dir))
    p3 = openai_sync(lambda i, req: chat_body())
    s3 = R.run(_cfg(build, mode="sync", limit=2, retry_empty=True), p3)
    assert len(p3.calls) == 2 and s3["answered_no_text"] == 0
    assert {r["custom_id"] for r in _resp(run_dir)[n_before:]} == {r["custom_id"] for r in recs}
    del s2


def test_anthropic_max_tokens_thinking_only_is_not_resent_by_batch(build):
    def thinking_only(cid):
        line = _msg_line(cid)
        msg = line["result"]["message"]
        msg["content"], msg["stop_reason"] = [{"type": "thinking", "thinking": "long"}], "max_tokens"
        msg["usage"]["output_tokens"] = 64000
        return line
    wire = AnthropicBatchWire(make_line=thinking_only)
    n = _n_origins(build)
    s = R.run(_cfg(build, mode="batch"), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    assert s["answered_no_text"] == n and _batch_entry(run_dir)["n_no_text"] == n
    R.run(_cfg(build, mode="batch"), wire.provider)
    assert len(wire.submits) == 1                                      # not resubmitted
    assert summarize_cost(_resp(run_dir), CLAUDE)["tokens"]["output_tokens"] == 64000 * n
    R.run(_cfg(build, mode="batch", retry_empty=True), wire.provider)  # only on request
    assert len(wire.submits) == 2 and sorted(wire.submits[1]) == sorted(wire.submits[0])


def test_an_old_no_text_record_is_not_resent_and_the_summary_says_so(build, capsys):
    p = openai_sync(lambda i, req: chat_body(text="", finish="length"))
    R.run(_cfg(build, mode="sync", limit=2), p)
    run_dir = _run_dir(build, GPT)
    old = [{k: v for k, v in r.items() if k != "no_text"} for r in _resp(run_dir)]
    (run_dir / R.RESPONSES).write_text("".join(json.dumps(r) + "\n" for r in old))
    capsys.readouterr()
    s = R.run(_cfg(build, mode="sync", limit=0), no_calls())
    assert s["already_done"] == 2 and s["answered_no_text_legacy"] == 2
    assert "records written before answered-with-no-text was recorded" in capsys.readouterr().out
    _df, rep = build_forecast(run_dir, build[0], TAG, build[3])
    assert all(d["legacy_record"] for d in rep["answered_no_text"])
    assert R.successful(_resp(run_dir), retry_empty=True) == {}


def test_resend_unparsed_releases_after_inspection(build):
    p = openai_sync(lambda i, req: wrapped_body())
    R.run(_cfg(build, mode="sync", limit=2), p)
    run_dir = _run_dir(build, GPT)
    out = R.reparse(run_dir, resend_unparsed=True)
    assert out["released_for_resend"] == 2 and out["still_unparsed"] == 0
    assert len(_resp(run_dir)) == 4 and len(_raw(run_dir)) == 2       # nothing deleted
    p2 = openai_sync(lambda i, req: chat_body())
    s = R.run(_cfg(build, mode="sync", limit=2), p2)
    assert len(p2.calls) == 2 and s["answered_unparsed"] == 0
    assert {r["custom_id"] for r in _resp(run_dir)[4:]} == {r["custom_id"] for r in _resp(run_dir)[:2]}


def test_reparse_releases_a_reply_the_fixed_parser_finds_empty(build, monkeypatch):
    p = openai_sync(lambda i, req: {"gateway": "v9", "result": None})
    R.run(_cfg(build, mode="sync", limit=1), p)
    run_dir = _run_dir(build, GPT)
    assert _resp(run_dir)[0]["unparsed"]
    original = PV.OpenAIProvider.parse_body
    monkeypatch.setattr(PV.OpenAIProvider, "parse_body", lambda self, cid, body: (
        PV.Completion(cid, error=PV.NO_TEXT) if body.get("gateway") else original(self, cid, body)))
    out = R.reparse(run_dir)
    assert out["released_for_resend"] == 1 and out["recovered"] == 0
    assert R.successful(_resp(run_dir)) == {}                          # sent again by the next run


def test_reparse_all_updates_changed_fields_and_never_trades_text_for_none(build, monkeypatch):
    p = openai_sync(lambda i, req: chat_body())
    R.run(_cfg(build, mode="sync", limit=2), p)
    run_dir = _run_dir(build, GPT)
    assert R.reparse(run_dir, everything=True)["unchanged"] == 2
    original = PV.OpenAIProvider.parse_body

    def better(self, cid, body):                 # a fix that reads more of the payload
        c = original(self, cid, body)
        c.thinking = "now extracted"
        return c
    monkeypatch.setattr(PV.OpenAIProvider, "parse_body", better)
    assert R.reparse(run_dir, everything=True)["changed"] == 2
    recs = _resp(run_dir)
    assert len(recs) == 4 and all(r["thinking"] == "now extracted" for r in recs[2:])
    assert summarize_cost(recs, GPT)["billed_calls"] == 2
    # a regressed parser cannot un-answer what was answered
    monkeypatch.setattr(PV.OpenAIProvider, "parse_body",
                        lambda self, cid, body: PV.Completion(cid, error=PV.NO_TEXT))
    out = R.reparse(run_dir, everything=True)
    assert out["changed"] == 0 and len(_resp(run_dir)) == 4
    assert len(R.successful(_resp(run_dir))) == 2


# ---------------------------------------------------------------------------
# 2. batch outputs are saved before they are parsed
# ---------------------------------------------------------------------------
def _msg_line(cid, text=ANSWER):
    return {"custom_id": cid, "result": {"type": "succeeded", "message": {
        "id": "msg_1", "role": "assistant", "stop_reason": "end_turn",
        "content": [{"type": "thinking", "thinking": "hm\u2028hm", "signature": "s"},
                    {"type": "text", "text": text}],
        "usage": {"input_tokens": 1000, "output_tokens": 2000,
                  "cache_read_input_tokens": 500, "cache_creation_input_tokens": 0}}}}


class AnthropicBatchWire:
    """Message Batches API over a mock transport: create, retrieve, results."""

    def __init__(self, make_line=_msg_line, api_key="sk-test-key-0001", **provider_kw):
        self.make_line = make_line
        self.submits: list[list[str]] = []
        self.polls = self.downloads = 0
        self.served: dict[str, bytes] = {}
        self.requests: list = []
        self.extra = b""                    # lines the provider adds to the results file
        self.provider = PV.AnthropicProvider(model=CLAUDE, api_key=api_key, poll_secs=0,
                                             http_client=_client(self.handle), **provider_kw)
        self.provider._sleep = lambda s: None

    def handle(self, req):
        path = req.url.path
        self.requests.append(req)
        if req.method == "POST" and path == "/v1/messages/batches":
            self.submits.append([r["custom_id"] for r in json.loads(req.content)["requests"]])
            return httpx.Response(200, json={"id": f"msgbatch_{len(self.submits)}",
                                             "processing_status": "in_progress"})
        if req.method == "GET" and path.endswith("/results"):
            self.downloads += 1
            bid = path.split("/")[-2]
            ids = self.submits[int(bid.split("_")[1]) - 1]
            body = "".join(json.dumps(self.make_line(cid), ensure_ascii=False) + "\n"
                           for cid in ids).encode("utf-8") + self.extra
            self.served[bid] = body
            return httpx.Response(200, content=body)
        if req.method == "GET" and "/v1/messages/batches/" in path:
            self.polls += 1
            bid = path.rsplit("/", 1)[1]
            k = int(bid.split("_")[1]) - 1 if bid.startswith("msgbatch_") else -1
            n = len(self.submits[k]) if 0 <= k < len(self.submits) else 1
            return httpx.Response(200, json={
                "id": bid, "processing_status": "ended", "request_counts": {"succeeded": n},
                "results_url": f"https://api.anthropic.com/v1/messages/batches/{bid}/results"})
        raise AssertionError(f"unexpected {req.method} {req.url}")


def test_batch_output_is_saved_verbatim_then_parsed_from_the_file(build):
    wire = AnthropicBatchWire()
    s = R.run(_cfg(build, mode="batch"), wire.provider)
    n = _n_origins(build)
    run_dir = _run_dir(build, CLAUDE)
    saved = run_dir / "batch_output__msgbatch_1.jsonl"
    assert saved.read_bytes() == wire.served["msgbatch_1"]             # byte for byte
    assert not list(run_dir.glob("*.part")) and wire.downloads == 1
    raws, recs = _raw(run_dir), _resp(run_dir)
    assert len(raws) == len(recs) == n == s["answered"]
    by_cid = {r["custom_id"]: r for r in raws}
    for i, rec in enumerate(recs):
        raw = by_cid[rec["custom_id"]]
        assert raw["raw"] == _msg_line(rec["custom_id"]) and raw["batch_id"] == "msgbatch_1"
        assert raw["kind"] == "batch" and raw["source"] == f"{saved.name}:{i + 1}"
        assert rec["raw_id"] == raw["raw_id"] and rec["batch_id"] == "msgbatch_1"
        assert rec["completion"] == ANSWER and rec["thinking"] == "hm\u2028hm"
    b = json.loads((run_dir / R.BATCH_SIDECAR).read_text())["batches"][0]
    assert b["collected"] and b["output_files"] == [saved.name] and b["n_succeeded"] == n
    assert b["final_status"]["processing_status"] == "ended"           # the provider's own object

    # a rerun neither downloads nor writes anything again
    R.run(_cfg(build, mode="batch"), wire.provider)
    assert wire.downloads == 1 and len(wire.submits) == 1
    assert len(_raw(run_dir)) == len(_resp(run_dir)) == n


def test_interrupted_collection_resumes_from_the_saved_file(build, monkeypatch):
    wire = AnthropicBatchWire()
    n = _n_origins(build)
    real_write = R.Archive.write
    calls = {"n": 0}

    def dying_write(self, origin, c, batch_id=None, **extra):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt("killed mid-collection")
        return real_write(self, origin, c, batch_id=batch_id, **extra)

    monkeypatch.setattr(R.Archive, "write", dying_write)
    with pytest.raises(KeyboardInterrupt):
        R.run(_cfg(build, mode="batch"), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    saved = run_dir / "batch_output__msgbatch_1.jsonl"
    assert saved.exists() and len(_resp(run_dir)) == 2 and len(_raw(run_dir)) == 3
    b = json.loads((run_dir / R.BATCH_SIDECAR).read_text())["batches"][0]
    assert not b["collected"] and b["output_files"] == [saved.name]
    orphan_raw_id = _raw(run_dir)[2]["raw_id"]

    monkeypatch.setattr(R.Archive, "write", real_write)
    polls = wire.polls
    s = R.run(_cfg(build, mode="batch"), wire.provider)                # resumes from disk
    assert wire.downloads == 1 and wire.polls == polls and len(wire.submits) == 1
    raws, recs = _raw(run_dir), _resp(run_dir)
    assert len(raws) == len(recs) == n and s["answered"] == n
    assert len({r["custom_id"] for r in recs}) == n == len({r["custom_id"] for r in raws})
    assert recs[2]["raw_id"] == orphan_raw_id                          # the raw record reused
    b = json.loads((run_dir / R.BATCH_SIDECAR).read_text())["batches"][0]
    assert b["collected"] and b["n_succeeded"] == n
    assert summarize_cost(recs, CLAUDE)["billed_calls"] == n


def test_download_interrupted_before_the_sidecar_is_updated_is_not_repeated(build, monkeypatch):
    wire = AnthropicBatchWire()
    real = R._collect
    monkeypatch.setattr(R, "_collect", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        R.run(_cfg(build, mode="batch"), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    sc = json.loads((run_dir / R.BATCH_SIDECAR).read_text())
    sc["batches"][0].pop("output_files")                # as if killed right after the download
    (run_dir / R.BATCH_SIDECAR).write_text(json.dumps(sc))
    monkeypatch.setattr(R, "_collect", real)
    s = R.run(_cfg(build, mode="batch"), wire.provider)
    assert wire.downloads == 1 and s["answered"] == _n_origins(build)


def test_unknown_batch_result_shape_is_unparsed_and_never_resubmitted(build, monkeypatch, capsys):
    def odd(cid):                                       # an answer in a result type we do not know
        return {"custom_id": cid, "result": {"type": "completed_v2", "output": {"text": ANSWER}}}
    wire = AnthropicBatchWire(make_line=odd)
    n = _n_origins(build)
    s = R.run(_cfg(build, mode="batch"), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    assert s["answered_unparsed"] == n and "NOT be sent again" in capsys.readouterr().out
    b = json.loads((run_dir / R.BATCH_SIDECAR).read_text())["batches"][0]
    assert b["collected"] and b["n_unparsed"] == n and b["n_succeeded"] == 0
    R.run(_cfg(build, mode="batch"), wire.provider)
    assert len(wire.submits) == 1                                      # not resubmitted

    original = PV.AnthropicProvider.parse_batch_line.__func__

    def taught(cls, obj):
        r = obj.get("result") or {}
        if r.get("type") == "completed_v2":
            return PV.Completion(obj["custom_id"], r["output"]["text"], stop_reason="end_turn")
        return original(cls, obj)
    monkeypatch.setattr(PV.AnthropicProvider, "parse_batch_line", classmethod(taught))
    out = R.reparse(run_dir)
    assert out["recovered"] == n and out["still_unparsed"] == 0
    _df, rep = build_forecast(run_dir, build[0], TAG, build[3])
    assert rep["n_origins_scored"] == n


def test_unattributable_batch_lines_block_resubmission(build, monkeypatch):
    """Lines without a usable custom_id: the batch stays uncollected (its
    origins are NOT resubmitted) and a rerun re-parses the saved file."""
    def wrapped(cid):                                   # a gateway renamed the id field
        line = _msg_line(cid)
        return {"request_ref": line["custom_id"], "result": line["result"]}
    wire = AnthropicBatchWire(make_line=wrapped)
    n = _n_origins(build)
    with pytest.raises(SystemExit, match="could not be matched"):
        R.run(_cfg(build, mode="batch"), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    saved = run_dir / "batch_output__msgbatch_1.jsonl"
    assert saved.read_bytes() == wire.served["msgbatch_1"]             # nothing lost
    b = json.loads((run_dir / R.BATCH_SIDECAR).read_text())["batches"][0]
    assert not b["collected"] and b["collect_blocked"]["n_unattributed"] == n
    with pytest.raises(SystemExit, match="could not be matched"):      # still blocked,
        R.run(_cfg(build, mode="batch"), wire.provider)                # still not resubmitted
    with pytest.raises(SystemExit, match="uncollected batch"):
        R.run(_cfg(build, mode="sync"), wire.provider)
    assert len(wire.submits) == 1 and wire.downloads == 1 and _resp(run_dir) == []

    # teach the parser where the id lives: the rerun reads the SAVED file
    monkeypatch.setattr(PV.AnthropicProvider, "batch_line_id",
                        staticmethod(lambda obj: obj.get("custom_id") or obj.get("request_ref")))
    monkeypatch.setattr(PV.AnthropicProvider, "parse_batch_line", classmethod(
        lambda cls, obj: cls.parse_message(obj.get("request_ref"), obj["result"]["message"])))
    polls = wire.polls
    s = R.run(_cfg(build, mode="batch"), wire.provider)
    assert s["answered"] == n and wire.downloads == 1 and wire.polls == polls
    assert len(wire.submits) == 1 and len(_resp(run_dir)) == len(_raw(run_dir)) == n
    b = json.loads((run_dir / R.BATCH_SIDECAR).read_text())["batches"][0]
    assert b["collected"] and "collect_blocked" not in b


def test_openai_batch_saves_output_and_error_files(build):
    state = {"submits": [], "gets": []}

    def handler(req):
        path = req.url.path
        if req.method == "POST" and path == "/v1/files":
            body = req.content.decode("utf-8", "replace")
            ids = [json.loads(x)["custom_id"] for x in body.splitlines() if x.startswith('{"custom_id"')]
            state["submits"].append(ids)
            return httpx.Response(200, json={"id": "file-in"})
        if req.method == "POST" and path == "/v1/batches":
            return httpx.Response(200, json={"id": "batch_7", "status": "validating"})
        if req.method == "GET" and path == "/v1/batches/batch_7":
            return httpx.Response(200, json={"id": "batch_7", "status": "completed",
                                             "output_file_id": "file-out",
                                             "error_file_id": "file-err"})
        state["gets"].append(path)
        ids = state["submits"][0]
        if path == "/v1/files/file-out/content":
            lines = [{"id": f"br_{i}", "custom_id": cid, "error": None,
                      "response": {"status_code": 200, "request_id": "r",
                                   "body": chat_body() if i else {"choices": [{"message": {
                                       "role": "assistant", "content": None,
                                       "tool_calls": [{"id": "t", "type": "function"}]},
                                       "finish_reason": "tool_calls"}], "usage": dict(USAGE)}}}
                     for i, cid in enumerate(ids[:-1])]
        elif path == "/v1/files/file-err/content":
            lines = [{"id": "br_e", "custom_id": ids[-1], "response": {
                "status_code": 429, "body": {"error": {"message": "rate"}}}, "error": None}]
        else:
            raise AssertionError(f"unexpected {req.method} {req.url}")
        state[path] = "".join(json.dumps(x) + "\n" for x in lines).encode()
        return httpx.Response(200, content=state[path])

    p = PV.OpenAIProvider(model=GPT, api_key="sk-test-key-0001", http_client=_client(handler),
                          poll_secs=0)
    p._sleep = lambda s: None
    n = _n_origins(build)
    s = R.run(_cfg(build, mode="batch"), p)
    run_dir = _run_dir(build, GPT)
    assert (run_dir / "batch_output__batch_7.jsonl").read_bytes() == state["/v1/files/file-out/content"]
    assert (run_dir / "batch_errors__batch_7.jsonl").read_bytes() == state["/v1/files/file-err/content"]
    recs = {r["custom_id"]: r for r in _resp(run_dir)}
    ids = state["submits"][0]
    assert len(recs) == len(_raw(run_dir)) == n
    assert recs[ids[0]]["unparsed"] and "message.tool_calls" in recs[ids[0]]["error"]
    assert recs[ids[-1]]["error"] == "HTTP 429: rate" and recs[ids[-1]]["http_status"] == 429
    assert not R.answered(recs[ids[-1]])
    assert s["answered"] == n - 1 and s["answered_unparsed"] == 1
    b = json.loads((run_dir / R.BATCH_SIDECAR).read_text())["batches"][0]
    assert b["output_files"] == ["batch_output__batch_7.jsonl", "batch_errors__batch_7.jsonl"]
    assert (b["n_succeeded"], b["n_errored"], b["n_unparsed"]) == (n - 2, 1, 1)
    # enough to fetch the results again by hand: the file ids, the URLs, the final status
    assert (b["output_file_id"], b["error_file_id"]) == ("file-out", "file-err")
    assert b["final_status"]["status"] == "completed" and b["output_urls"] == {
        "batch_output__batch_7.jsonl": "https://api.openai.com/v1/files/file-out/content",
        "batch_errors__batch_7.jsonl": "https://api.openai.com/v1/files/file-err/content"}
    assert (b["n_non_json_lines"], b["n_unknown_custom_id"]) == (0, 0)
    # the next run resubmits ONLY the request that failed -- not the unparsed one
    R.run(_cfg(build, mode="batch", wait=False), p)
    assert state["submits"][1] == [ids[-1]] and len(state["gets"]) == 2


def test_download_retries_keeps_stale_parts_and_skips_existing_files(tmp_path):
    hits = {"n": 0}

    def handler(req):
        hits["n"] += 1
        if hits["n"] == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=b'{"custom_id": "a"}\n{"custom_id": "b"}')

    p = PV.OpenAIProvider(model=GPT, api_key="sk-test-key-0001", http_client=_client(handler),
                          poll_secs=0)
    p._sleep = lambda s: None
    stale = tmp_path / "batch_output__b1.jsonl.part"
    stale.write_bytes(b"half a downl")
    names = p.download_batch_outputs("b1", {"output_file_id": "f1"}, tmp_path)
    assert names == ["batch_output__b1.jsonl"] and hits["n"] == 2
    assert (tmp_path / names[0]).read_bytes() == b'{"custom_id": "a"}\n{"custom_id": "b"}'
    kept = list(tmp_path.glob("batch_output__b1.jsonl.part.*.bak"))
    assert len(kept) == 1 and kept[0].read_bytes() == b"half a downl" and not stale.exists()
    assert p.download_batch_outputs("b1", {"output_file_id": "f1"}, tmp_path) == names
    assert hits["n"] == 2                                              # already on disk


# ---------------------------------------------------------------------------
# an interrupted sync run: the reply is in the raw archive, so it is adopted
# ---------------------------------------------------------------------------
def test_reply_archived_raw_but_not_extracted_is_adopted_not_resent(build, monkeypatch, capsys):
    n = _n_origins(build)
    real_write = R.Archive.write
    calls = {"n": 0}

    def dying_write(self, origin, c, batch_id=None, **extra):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("killed between the two appends")
        return real_write(self, origin, c, batch_id=batch_id, **extra)

    monkeypatch.setattr(R.Archive, "write", dying_write)
    p = openai_sync(lambda i, req: chat_body())
    with pytest.raises(KeyboardInterrupt):
        R.run(_cfg(build, mode="sync"), p)
    run_dir = _run_dir(build, GPT)
    assert len(p.calls) == 2 and len(_raw(run_dir)) == 2 and len(_resp(run_dir)) == 1
    assert R.reparse(run_dir)["orphans"] == 1

    monkeypatch.setattr(R.Archive, "write", real_write)
    p2 = openai_sync(lambda i, req: chat_body())
    s = R.run(_cfg(build, mode="sync"), p2)
    assert "adopted 1" in capsys.readouterr().out
    assert len(p2.calls) == n - 2 and s["already_done"] == 2 and s["answered"] == n
    recs = _resp(run_dir)
    assert recs[1]["adopted"] and recs[1]["raw_id"] == _raw(run_dir)[1]["raw_id"]
    assert len({r["custom_id"] for r in recs}) == len(recs) == n
    assert R.run(_cfg(build, mode="sync"), no_calls())["n_todo"] == 0   # adopted only once


def test_concurrent_sync_archives_in_the_worker(build):
    p = openai_sync(lambda i, req: chat_body())
    s = R.run(_cfg(build, mode="sync", concurrency=4), p)
    n = _n_origins(build)
    run_dir = _run_dir(build, GPT)
    recs, raws = _resp(run_dir), _raw(run_dir)
    assert s["answered"] == n == len(recs) == len(raws)
    assert {r["raw_id"] for r in recs} == {r["raw_id"] for r in raws}
    assert all(r["custom_id"] == {x["raw_id"]: x for x in raws}[r["raw_id"]]["custom_id"]
               for r in recs)


def test_archive_write_failure_stops_the_run(build, monkeypatch):
    p = openai_sync(lambda i, req: chat_body())

    def full_disk(fh):
        raise OSError(28, "No space left on device")
    R.run(_cfg(build, mode="sync", limit=1), p)                       # creates the run
    monkeypatch.setattr(A, "fsync_file", full_disk)
    with pytest.raises(A.ArchiveError, match="No space left"):
        R.run(_cfg(build, mode="sync"), p)
    assert len(p.calls) == 2                                           # stopped at once


# ---------------------------------------------------------------------------
# 4. durability
# ---------------------------------------------------------------------------
def test_every_record_is_flushed_and_fsynced(build, monkeypatch):
    synced, real_fsync, n_os = [], os.fsync, {"n": 0}

    def counting_fsync(fd):
        n_os["n"] += 1
        return real_fsync(fd)
    monkeypatch.setattr(os, "fsync", counting_fsync)
    real = A.fsync_file

    def spy(fh):
        # the record must already be in the OS's hands when fsync is called
        synced.append((Path(fh.name).name, fh.tell()))
        return real(fh)
    monkeypatch.setattr(A, "fsync_file", spy)

    R.run(_cfg(build, mode="sync", limit=3), openai_sync(lambda i, req: chat_body()))
    names = [name for name, _pos in synced]
    assert names.count(R.RESPONSES) == 3 and names.count(R.RAW_RESPONSES) == 3
    assert names.count(R.RUN_META + ".tmp") == 1
    assert names.index(R.RAW_RESPONSES) < names.index(R.RESPONSES)     # raw first
    assert all(pos > 0 for _name, pos in synced) and n_os["n"] == len(synced)

    synced.clear()
    wire = AnthropicBatchWire()
    R.run(_cfg(build, mode="batch"), wire.provider)
    n = _n_origins(build)
    names = [name for name, _pos in synced]
    assert names.count("batch_output__msgbatch_1.jsonl.part") == 1
    # n replies, plus the batch-create response and the final status object
    assert names.count(R.RESPONSES) == n and names.count(R.RAW_RESPONSES) == n + 2
    assert names.count(R.BATCH_SIDECAR + ".tmp") >= 3                  # marker, id, output, collected
    part = names.index("batch_output__msgbatch_1.jsonl.part")
    assert sum(i > part for i, x in enumerate(names) if x == R.RAW_RESPONSES) == n  # saved, then parsed


def test_append_after_a_torn_last_line_starts_a_new_line(tmp_path):
    f = tmp_path / "responses.jsonl"
    f.write_bytes(b'{"custom_id": "a", "completion": "x"}\n{"custom_id": "b", "compl\xc3')
    A.JsonlAppender(f).append({"custom_id": "c", "completion": "y\u2028z"})
    out = A.JsonlAppender(f)
    out.append({"custom_id": "d", "completion": "\ud83d"})            # a lone surrogate
    out.append({"custom_id": "e", "completion": "w"})
    recs = R.read_archive(f)
    assert [r["custom_id"] for r in recs] == ["a", "c", "d", "e"]     # only the torn line is lost
    assert recs[1]["completion"] == "y\u2028z" and recs[2]["completion"] == "\ud83d"
    assert f.read_bytes().count(b"\n") == 5


# ---------------------------------------------------------------------------
# 5. nothing is ever deleted
# ---------------------------------------------------------------------------
def test_overwrite_renames_every_file_and_deletes_nothing(build):
    wire = AnthropicBatchWire()
    R.run(_cfg(build, mode="batch"), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    (run_dir / "batch_output__old.jsonl.part").write_bytes(b"partial")
    before = {f.name: f.read_bytes() for f in run_dir.iterdir() if f.is_file()}
    assert {R.RESPONSES, R.RAW_RESPONSES, R.BATCH_SIDECAR, R.RUN_META,
            "batch_output__msgbatch_1.jsonl"} <= set(before)

    wire2 = AnthropicBatchWire()
    wire2.provider = PV.AnthropicProvider(model=CLAUDE, api_key="sk-test-key-0001", poll_secs=0,
                                          effort="low", http_client=_client(wire2.handle))
    R.run(_cfg(build, mode="batch", overwrite=True), wire2.provider)
    after = {f.name: f.read_bytes() for f in run_dir.iterdir() if f.is_file()}
    for name, content in before.items():
        baks = [k for k in after if k.startswith(name + ".") and k.endswith(".bak")]
        assert len(baks) == 1 and after[baks[0]] == content, name      # renamed, intact
    assert len(_resp(run_dir)) == _n_origins(build)                    # and a fresh run beside them


def test_move_aside_never_clobbers(tmp_path):
    for i in range(3):
        f = tmp_path / "responses.jsonl"
        f.write_text(str(i))
        A.move_aside(f, "20261211-000000")
    assert sorted(p.read_text() for p in tmp_path.iterdir()) == ["0", "1", "2"]


def test_sidecar_and_meta_are_replaced_atomically(tmp_path, monkeypatch):
    f = tmp_path / "batch.json"
    f.write_text('{"batches": [{"batch_id": "paid"}]}')

    def crash(fh):
        raise KeyboardInterrupt
    monkeypatch.setattr(A, "fsync_file", crash)
    with pytest.raises(KeyboardInterrupt):
        R._save_sidecar(tmp_path, {"batches": []})
    assert json.loads(f.read_text()) == {"batches": [{"batch_id": "paid"}]}   # old content intact


# ---------------------------------------------------------------------------
# 6. no secrets on disk or in the output
# ---------------------------------------------------------------------------
SECRETS = {"key": "sk-SECRET-KEY-123456", "gateway": "pk-GATEWAY-SECRET-987",
           "bearer": "tok-BEARER-SECRET-42", "url": "pw-URL-SECRET-0001"}


def _echo(n, req):
    """A provider that echoes every credential it was sent."""
    leaked = " ".join(SECRETS.values()) + f" {req.headers.get('authorization')}"
    if n == 1:
        return httpx.Response(401, json={"error": {"message": f"bad credentials: {leaked}"}})
    return chat_body(text=ANSWER + f"\nleak: {leaked} \"quoted\\{SECRETS['key']}\"")


def test_no_secret_reaches_disk_or_the_output(build, capsys):
    headers = [f"x-portkey-api-key: {SECRETS['gateway']}",
               f"Authorization: Bearer {SECRETS['bearer']}", "x-trace-label: visible-label-value"]
    base = f"https://user:{SECRETS['url']}@gw.example/v1"
    p = openai_sync(_echo, api_key=SECRETS["key"], extra_headers=headers, base_url=base)
    assert p.calls == [] and set(SECRETS.values()) <= set(p.secrets())
    R.run(_cfg(build, dry_run=True), p)
    R.run(_cfg(build, mode="sync", limit=3), p)
    sent = p.calls[0].headers
    assert sent["x-portkey-api-key"] == SECRETS["gateway"]              # sent, never stored

    def line(cid):
        return _msg_line(cid, text=f"{ANSWER}\nleak {SECRETS['key']}")
    wire = AnthropicBatchWire(make_line=line, api_key=SECRETS["key"])
    R.run(_cfg(build, mode="batch"), wire.provider)

    out = capsys.readouterr()
    files = [f for f in (build[4] / "runs").rglob("*") if f.is_file()]
    names = {f.name for f in files}
    assert {R.RESPONSES, R.RAW_RESPONSES, R.RUN_META, R.BATCH_SIDECAR, R.DRY_RUN_REQUEST,
            "batch_output__msgbatch_1.jsonl"} <= names
    for secret in SECRETS.values():
        assert secret not in out.out and secret not in out.err
        for f in files:
            assert secret.encode() not in f.read_bytes(), (f.name, secret)
    gpt_dir = _run_dir(build, GPT)
    meta = json.loads((gpt_dir / R.RUN_META).read_text())
    assert meta["extra_header_names"] == ["Authorization", "x-portkey-api-key", "x-trace-label"]
    assert meta["base_url"] == f"https://{PV.REDACTED}@gw.example/v1"
    assert "visible-label-value" not in json.dumps(meta)                # names only, any header
    # the scrubbed archives are still valid JSONL, with the leak redacted in place
    recs, raws = _resp(gpt_dir), _raw(gpt_dir)
    assert len(recs) == 3 and len(raws) == 3
    assert PV.REDACTED in recs[0]["error"] and PV.REDACTED in recs[1]["completion"]
    assert PV.REDACTED in raws[0]["raw"]["error"]["message"]
    assert PV.REDACTED in (_run_dir(build, CLAUDE) / "batch_output__msgbatch_1.jsonl").read_text()
    assert recs[1]["completion"].startswith(ANSWER)                     # everything else intact


def test_credential_header_names_and_url_redaction():
    for name in ("authorization", "Proxy-Authorization", "x-api-key", "X-Portkey-Api-Key",
                 "x-portkey-virtual-key", "x-goog-api-key", "api-token", "x-client-secret",
                 "cookie"):
        assert PV.looks_like_credential(name), name
    for name in ("x-portkey-provider", "x-trace-label", "anthropic-version", "content-type"):
        assert not PV.looks_like_credential(name), name
    assert PV.redact_url("https://u:pw@h.example/v1?api_key=abc&x=1") == \
        f"https://{PV.REDACTED}@h.example/v1?api_key={PV.REDACTED}&x={PV.REDACTED}"
    assert PV.redact_url("https://api.openai.com/v1") == "https://api.openai.com/v1"
    # every --header value is a secret (when unsure: secret) except the few that
    # never are, like the Portkey provider slug; values too short to scrub are not
    p = PV.OpenAIProvider(model=GPT, api_key="sk-abcdefgh", extra_headers={
        "x-portkey-api-key": "short", "x-trace": "maybe-a-credential-value",
        "x-portkey-provider": "anthropic-slug"})
    assert p.secrets() == ["maybe-a-credential-value", "sk-abcdefgh"]
    assert p.scrub('{"a": "sk-abcdefgh short maybe-a-credential-value anthropic-slug"}') == \
        '{"a": "[REDACTED] short [REDACTED] anthropic-slug"}'
    # base URL: userinfo and credential-NAMED query values are secrets; any
    # other query value (api-version) is not, so saved output stays verbatim
    u = PV.OpenAIProvider(model=GPT, api_key="sk-abcdefgh", base_url=(
        "https://user-name-1:pw-URL-secret-9@gw.example/v1?api-version=2024-10-21"
        "&deployment=my-deployment-name&api_key=qk-QUERY-secret-1&sig=SIGNATURE-value-77"
        "&access_token=AT-token-value-55"))
    sec = u.secrets()
    for v in ("pw-URL-secret-9", "user-name-1", "qk-QUERY-secret-1", "SIGNATURE-value-77",
              "AT-token-value-55"):
        assert v in sec, v
    assert "2024-10-21" not in sec and "my-deployment-name" not in sec
    body = '{"api-version": "2024-10-21", "model": "my-deployment-name"}'
    assert u.scrub(body) == body and u._scrub_bytes(body.encode()) == body.encode()
    d = PV.AnthropicProvider(model=CLAUDE, api_key="sk-abcdefgh",
                             extra_headers={"x-portkey-api-key": "pk-12345678"}).describe()
    assert "sk-abcdefgh" not in json.dumps(d) and "pk-12345678" not in json.dumps(d)
    assert d["extra_header_names"] == ["x-portkey-api-key"]


# ---------------------------------------------------------------------------
# gateway credentials come from the environment, never from the command line
# ---------------------------------------------------------------------------
ENV = {"PORTKEY_API_KEY": "pk-ENV-SECRET-000111", "GATEWAY_ROUTE": "route-ENV-VALUE-2222"}
HEADER_ENV = ["x-portkey-api-key=PORTKEY_API_KEY", "x-route=GATEWAY_ROUTE"]


def test_header_env_value_is_sent_but_never_recorded(build, monkeypatch, capsys):
    for var, value in ENV.items():
        monkeypatch.setenv(var, value)
    leaked = " ".join(ENV.values())

    def echo(n, req):                       # a gateway that echoes the headers it was sent
        assert req.headers["x-portkey-api-key"] == ENV["PORTKEY_API_KEY"]
        assert req.headers["x-route"] == ENV["GATEWAY_ROUTE"] and "authorization" not in req.headers
        if n == 1:
            return httpx.Response(401, json={"error": {"message": f"denied for {leaked}"}})
        return chat_body(text=ANSWER + f"\nleak: {leaked}")

    p = openai_sync(echo, api_key=None, header_env=HEADER_ENV, base_url="https://gw.example/v1",
                    extra_headers=["x-trace-label: visible-label-value"])
    # every --header-env value is a secret, whatever its header is called (and
    # so is a --header value whose header is not known to be harmless)
    assert set(ENV.values()) <= set(p.secrets()) and "visible-label-value" in p.secrets()
    d = p.describe()
    assert d["extra_header_names"] == ["x-portkey-api-key", "x-route", "x-trace-label"]
    assert d["header_env"] == {"x-portkey-api-key": "PORTKEY_API_KEY", "x-route": "GATEWAY_ROUTE"}
    R.run(_cfg(build, dry_run=True), p)
    R.run(_cfg(build, mode="sync", limit=3), p)
    assert len(p.calls) == 3                                           # the values were sent

    wire = AnthropicBatchWire(make_line=lambda cid: _msg_line(cid, text=f"{ANSWER}\nleak {leaked}"),
                              api_key=None, header_env=HEADER_ENV, base_url="https://gw.example")
    R.run(_cfg(build, mode="batch"), wire.provider)
    assert all(r.headers["x-portkey-api-key"] == ENV["PORTKEY_API_KEY"] and "x-api-key"
               not in r.headers for r in wire.requests) and len(wire.requests) >= 3

    out = capsys.readouterr()
    files = [f for f in (build[4] / "runs").rglob("*") if f.is_file()]
    assert {R.RESPONSES, R.RAW_RESPONSES, R.RUN_META, R.BATCH_SIDECAR, R.DRY_RUN_REQUEST,
            "batch_output__msgbatch_1.jsonl"} <= {f.name for f in files}
    for value in ENV.values():
        assert value not in out.out and value not in out.err and value not in json.dumps(d)
        for f in files:
            assert value.encode() not in f.read_bytes(), (f.name, value)
    gpt_dir = _run_dir(build, GPT)
    meta = json.loads((gpt_dir / R.RUN_META).read_text())
    assert meta["header_env"] == d["header_env"]                       # variable NAMES only
    assert meta["extra_header_names"] == d["extra_header_names"]
    recs, raws = _resp(gpt_dir), _raw(gpt_dir)
    assert PV.REDACTED in recs[0]["error"] and PV.REDACTED in raws[0]["raw"]["error"]["message"]
    assert recs[1]["completion"] == f"{ANSWER}\nleak: {PV.REDACTED} {PV.REDACTED}"
    assert PV.REDACTED in (_run_dir(build, CLAUDE) / "batch_output__msgbatch_1.jsonl").read_text()


def test_header_env_errors_are_clear_and_never_echo_a_value(build, monkeypatch, capsys):
    from proforma20q.cli import main
    pdir, _tup, _s, sp, tmp = build
    monkeypatch.delenv("PORTKEY_API_KEY", raising=False)
    base = ["llm", "run", "--model", GPT, "--sample", str(sp), "--processed", str(pdir),
            "--tag", TAG, "--out", str(tmp / "runs"), "--base-url", "https://gw.example/v1"]
    env_flag = ["--header-env", "x-portkey-api-key=PORTKEY_API_KEY"]
    run_dir = _run_dir(build, GPT)

    # the variable is unset: a clear error before anything is sent or written --
    # a dry run included (it writes the run's settings, which name the variable)
    for extra in (["--mode", "sync"], ["--mode", "batch"], ["--dry-run"], ["--limit", "0"]):
        assert main(base + env_flag + extra) == 2
        err = capsys.readouterr().err
        # only the argument's position: not even the header name is repeated
        assert "--header-env argument 1" in err and "is not set" in err and "Traceback" not in err
        assert "x-portkey-api-key" not in err
        assert "PORTKEY_API_KEY" not in err                 # what follows '=' is never repeated
    assert not run_dir.exists()

    # the credential itself typed where the variable NAME belongs: refused, not echoed
    typo = "pk-live-TYPED-BY-MISTAKE-77"
    for flags in (["--header-env", f"x-portkey-api-key={typo}"],
                  ["--header", f"x-portkey-api-key={typo}"],
                  ["--header-env", "x-portkey-api-key"]):
        assert main(base + flags + ["--dry-run"]) == 2
        io = capsys.readouterr()
        assert typo not in io.out + io.err and "ERROR" in io.err
    # the same header from both flags: refused
    monkeypatch.setenv("PORTKEY_API_KEY", ENV["PORTKEY_API_KEY"])
    assert main(base + env_flag + ["--header", "X-Portkey-Api-Key: other", "--dry-run"]) == 2
    assert "both --header and --header-env" in capsys.readouterr().err
    # a value too short to redact is refused rather than risk recording it
    monkeypatch.setenv("PORTKEY_API_KEY", "abc12")
    with pytest.raises(ValueError, match="shorter than 8") as ei:
        PV.OpenAIProvider(model=GPT, header_env=env_flag[1:])
    assert "abc12" not in str(ei.value)
    monkeypatch.setenv("PORTKEY_API_KEY", ENV["PORTKEY_API_KEY"])
    assert main(base + env_flag + ["--dry-run"]) == 0       # set: a dry run works
    capsys.readouterr()

    # --header still works, with a pointer to the safer flag (the name only)
    literal = "pk-ON-THE-COMMAND-LINE-55"
    assert main(base + ["--header", f"x-portkey-api-key: {literal}", "--dry-run"]) == 0
    io = capsys.readouterr()
    assert "--header-env" in io.err and "x-portkey-api-key" in io.err
    assert literal not in io.out + io.err
    assert all(literal.encode() not in f.read_bytes() for f in run_dir.iterdir() if f.is_file())


# A credential made only of [A-Za-z0-9_] looks exactly like a variable name.
SENTINEL = "SentinelKey_9f8e7d6c5b4a3210_ZYXW"
# A short or hyphenated one looks exactly like a header name (and passes
# plausible_header_name), so it is never echoed either.
SHORT_KEY = "pk-AbC123xyz789DEFghi"


@pytest.mark.parametrize("model", [GPT, CLAUDE])
def test_a_credential_typed_as_the_header_env_value_never_reaches_disk_or_output(
        build, monkeypatch, capsys, model):
    from proforma20q.cli import main
    pdir, _tup, _s, sp, tmp = build
    monkeypatch.delenv(SENTINEL, raising=False)
    monkeypatch.setenv("PORTKEY_API_KEY", ENV["PORTKEY_API_KEY"])
    base = ["llm", "run", "--model", model, "--sample", str(sp), "--processed", str(pdir),
            "--tag", TAG, "--out", str(tmp / "runs"), "--base-url", "https://gw.example/v1"]
    forms = (f"x-portkey-api-key={SENTINEL}",        # the key where the variable name belongs
             f"x-portkey-api-key: {SENTINEL}",       # --header syntax given to --header-env
             SENTINEL,                               # the bare key
             f"{SENTINEL[:6]}:{SENTINEL}=PORTKEY_API_KEY",   # garbage before the '='
             f"{SHORT_KEY}=x-portkey-api-key",       # short hyphenated key, sides swapped
             f"{SHORT_KEY}=UNSET_VARIABLE_NAME",     # ... and with a well-formed variable name
             f"{SHORT_KEY}={SHORT_KEY}")             # ... and on both sides
    for form in forms:
        for extra in (["--dry-run"], ["--limit", "0"], ["--mode", "sync"], ["--mode", "batch"],
                      ["--mode", "batch", "--no-wait"]):
            rc = main(base + ["--header-env", form] + extra)
            io = capsys.readouterr()
            assert rc == 2, (form, extra)
            for secret in (SENTINEL, SHORT_KEY):
                assert secret not in io.out and secret not in io.err, (form, extra)
            assert "--header-env" in io.err and "ERROR" in io.err
            assert "--header-env argument 1" in io.err, (form, extra)   # the position, only
    # the other errors name the position too, not the header
    monkeypatch.delenv("UNSET_VARIABLE_NAME", raising=False)
    for kw in (dict(header_env=[f"{SHORT_KEY}=UNSET_VARIABLE_NAME"]),                 # unset
               dict(header_env=[f"{SHORT_KEY}=PORTKEY_API_KEY"], extra_headers=[f"{SHORT_KEY}: v"])):
        with pytest.raises(ValueError) as ei:                                         # both flags
            PV.make_provider(None, model, base_url="https://gw.example", **kw)
        assert SHORT_KEY not in str(ei.value) and "--header-env argument 1" in str(ei.value)
    monkeypatch.setenv("PORTKEY_API_KEY", "abc12")
    with pytest.raises(ValueError, match="shorter than 8") as ei:                     # too short
        PV.make_provider(None, model, header_env=[f"{SHORT_KEY}=PORTKEY_API_KEY"])
    assert SHORT_KEY not in str(ei.value) and "--header-env argument 1" in str(ei.value)
    monkeypatch.setenv("PORTKEY_API_KEY", ENV["PORTKEY_API_KEY"])
    files = [f for f in (tmp / "runs").rglob("*") if f.is_file()] if (tmp / "runs").exists() else []
    for f in files:
        for secret in (SENTINEL, SHORT_KEY):
            assert secret.encode() not in f.read_bytes(), f.name
    # a key in the variable-name position that happens to be SET is no longer a
    # name: it is never recorded either way (it IS sent, as asked)
    monkeypatch.setenv(SENTINEL, "pk-value-of-the-odd-variable")
    p = PV.make_provider(None, model, header_env=[f"x-portkey-api-key={SENTINEL}"],
                         base_url="https://gw.example")
    assert p.describe()["header_env"] == {"x-portkey-api-key": SENTINEL}  # confirmed set: a name
    assert "pk-value-of-the-odd-variable" in p.secrets()


def test_cli_header_env_reaches_the_request(monkeypatch):
    import argparse

    from proforma20q.llm.cli import _provider
    monkeypatch.setenv("PORTKEY_API_KEY", ENV["PORTKEY_API_KEY"])
    args = argparse.Namespace(provider=None, model=CLAUDE, effort="paper", max_tokens=64000,
                              base_url="https://gw.example", header=["x-portkey-provider: anthropic"],
                              header_env=HEADER_ENV[:1], poll_secs=60.0, openai_api=None)
    p = _provider(args)
    h = p.headers()
    assert h["x-portkey-api-key"] == ENV["PORTKEY_API_KEY"] and h["x-portkey-provider"] == "anthropic"
    assert "x-api-key" not in h and p.secrets() == [ENV["PORTKEY_API_KEY"]]
    p.check_credentials()                                               # a gateway header suffices
    assert p.batch_route == "auto"
    args.batch_route = "portkey"
    assert _provider(args).batch_route == "portkey"
    args.model = GPT                        # the gateway's batch API carries Anthropic batches only
    with pytest.raises(ValueError, match="Anthropic batches only"):
        _provider(args)


# ---------------------------------------------------------------------------
# Anthropic sync: the stream and the SDK message are archived before parsing
# ---------------------------------------------------------------------------
def _sse(events):
    return "".join(f"event: {e['type']}\r\ndata: {json.dumps(e, ensure_ascii=False)}\r\n\r\n"
                   for e in events)


def _events(text_delta=None):
    text_delta = text_delta or {"type": "text_delta", "text": "Q1: a=1\u2028Q2: a=2"}
    return [
        {"type": "message_start", "message": {"id": "m", "role": "assistant", "content": [],
                                              "usage": {"input_tokens": 7, "output_tokens": 1}}},
        {"type": "ping"},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": text_delta},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}},
        {"type": "message_stop"},
    ]


def _gateway(body: str, sink):
    def handler(req):
        return httpx.Response(200, content=body.encode("utf-8"),
                              headers={"content-type": "text/event-stream"})
    p = PV.AnthropicProvider(model=CLAUDE, base_url="https://gw.example",
                             extra_headers={"x-portkey-api-key": "pk-gateway-0001"},
                             http_client=_client(handler))
    p._sleep = lambda s: None
    p.raw_sink = sink
    return p


def test_gateway_stream_archives_the_message_and_its_events(tmp_path):
    raw_archive = A.RawArchive(tmp_path / R.RAW_RESPONSES, {"provider": "anthropic", "model": CLAUDE})
    body = _sse(_events())
    p = _gateway(body, raw_archive.write)
    c = p.complete("SYS", "USER", "cid1")
    assert c.text == "Q1: a=1\u2028Q2: a=2" and not c.unparsed          # U+2028 did not cut the line
    (rec,) = _raw(tmp_path)
    assert rec["raw_id"] == c.raw_id and rec["via"] == "http-sse" and rec["http_status"] == 200
    assert rec["raw"]["content"] == [{"type": "text", "text": "Q1: a=1\u2028Q2: a=2"}]
    assert rec["raw"]["usage"]["output_tokens"] == 9
    lines = A.unpack_lines(rec["sse_gzip_b64"])
    assert "\n".join(lines) + "\n" == body.replace("\r\n", "\n")        # every event, verbatim
    assert rec["sse_n_lines"] == len(lines)
    # re-extraction reads the archived stream, not just the accumulated message
    rec["raw"] = None
    again = R.extract_raw(PV.AnthropicProvider(model=CLAUDE, api_key="k"), rec)
    assert again.text == c.text and again.raw_id == c.raw_id


def test_stream_content_the_accumulator_does_not_know_is_unparsed_not_empty(tmp_path):
    seen = []
    p = _gateway(_sse(_events({"type": "output_text_delta_v2", "value": "Q1: a=1"})),
                 lambda cid, raw, **kw: seen.append((cid, raw, kw)) or "rid-1")
    c = p.complete("SYS", "USER", "cid1")
    assert c.unparsed and c.text is None and c.raw_id == "rid-1" and "'text'" in c.error
    assert seen[0][1]["content"][0]["_unhandled_deltas"] == [
        {"type": "output_text_delta_v2", "value": "Q1: a=1"}]
    # a stream that does not parse at all: kept, flagged, not raised
    seen.clear()
    c = _gateway("data: {not json\n\n", lambda cid, raw, **kw: seen.append(kw) or "rid-2").complete(
        "S", "U", "cid2")
    assert c.unparsed and c.raw_id == "rid-2" and "event stream" in c.error
    assert seen[0]["sse"] == ["data: {not json", ""] and seen[0]["outcome"] == "final"
    # an `error` event is a failed call (retried by the next run), archived as such
    seen.clear()
    err = _sse([{"type": "error", "error": {"type": "overloaded_error", "message": "overloaded"}}])
    with pytest.raises(PV.ProviderError, match="overloaded") as ei:
        _gateway(err, lambda cid, raw, **kw: seen.append(kw) or "rid-3").complete("S", "U", "c")
    assert ei.value.raw_id == "rid-3" and seen[0]["outcome"] == "failed"


def test_keyed_sync_archives_the_event_stream_and_flags_unknown_deltas(tmp_path):
    """With an API key the sync path is the plain-HTTP stream too (the SDK's
    rebuilt message is no longer what is archived): the events are kept
    verbatim, an unknown delta is flagged, and a thinking-only max_tokens
    reply is answered-with-no-text, not re-sent."""
    raw_archive = A.RawArchive(tmp_path / R.RAW_RESPONSES, {"provider": "anthropic", "model": CLAUDE})
    body = _sse(_events({"type": "citations_delta_v9", "x": 1}))

    def handler(req):
        assert req.headers["x-api-key"] == "sk-test-key-0001"
        return httpx.Response(200, content=body.encode("utf-8"),
                              headers={"content-type": "text/event-stream"})
    p = PV.AnthropicProvider(model=CLAUDE, api_key="sk-test-key-0001", http_client=_client(handler))
    p.raw_sink = raw_archive.write
    c = p.complete("S", "U", "cid1")
    assert c.unparsed and c.usage["output_tokens"] == 9
    (rec,) = _raw(tmp_path)
    assert rec["via"] == "http-sse" and "\n".join(A.unpack_lines(rec["sse_gzip_b64"])) + "\n" == \
        body.replace("\r\n", "\n")
    thinking_only = [
        {"type": "message_start", "message": {"id": "m", "role": "assistant", "content": [],
                                              "usage": {"input_tokens": 7, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking",
                                                                      "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta",
                                                              "thinking": "long"}},
        {"type": "message_delta", "delta": {"stop_reason": "max_tokens"},
         "usage": {"output_tokens": 64000}}]
    body = _sse(thinking_only)
    c = p.complete("S", "U", "cid2")
    assert c.no_text and not c.unparsed and c.usage["output_tokens"] == 64000
    assert R.answered({"completion": None, "error": c.error, "no_text": c.no_text,
                       "stop_reason": c.stop_reason})


# ---------------------------------------------------------------------------
# what counts as empty, a refusal, or unparsed
# ---------------------------------------------------------------------------
def test_anthropic_empty_versus_unparsed():
    P = PV.AnthropicProvider
    u = {"usage": {"input_tokens": 1, "output_tokens": 1}}
    empty = [{"content": [], "stop_reason": "end_turn", **u},
             {"content": [{"type": "thinking", "thinking": "hm"}], "stop_reason": "max_tokens", **u},
             {"content": [{"type": "redacted_thinking", "data": "z"}, {"type": "text", "text": ""}]},
             {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}]
    for m in empty:
        c = P.parse_message("a", m)
        assert c.text is None and not c.unparsed and c.error, m
    assert P.parse_message("a", empty[3]).error == "error: busy"
    for nothing in ({}, "", None):                      # an empty 200 body: retried
        c = P(model=CLAUDE, api_key="k").extract("a", nothing, http_status=200)
        assert not c.unparsed and c.error == "empty response body"
    unparsed = [{"id": "msg_1"}, {"content": "Q1: a=1"},
                {"choices": [{"message": {"content": "Q1: a=1"}}]},
                {"content": [{"type": "tool_use", "name": "x", "input": {}}], **u},
                {"content": [{"type": "output_text", "text": "Q1: a=1"}], **u},
                {"content": ["Q1: a=1"]}, {"content": [{"type": "text", "text": {"v": "Q1"}}]}]
    for m in unparsed:
        c = P(model=CLAUDE, api_key="k").extract("a", m)
        assert c.unparsed and c.text is None and c.error.startswith(PV.UNPARSED), m
    c = P(model=CLAUDE, api_key="k").extract("a", ["not", "an", "object"])
    assert c.unparsed and "parser raised TypeError" in c.error
    # text plus a block we do not read: the text is the answer
    c = P.parse_message("a", {"content": [{"type": "text", "text": "Q1: a=1"},
                                          {"type": "mystery", "x": 1}]})
    assert c.text == "Q1: a=1" and not c.unparsed
    # batch lines: known failures are retried, an unknown result type is not
    for rtype in P.BATCH_FAILURES:
        c = P.parse_batch_line({"custom_id": "a", "result": {"type": rtype}})
        assert not c.unparsed and c.error == rtype
    for line in ({"custom_id": "a"}, {"custom_id": "a", "result": {"type": "weird"}},
                 {"custom_id": "a", "result": {"type": "succeeded"}},
                 {"custom_id": "a", "response": {"body": {"content": []}}}):
        assert P.parse_batch_line(line).unparsed, line


def test_openai_empty_refusal_and_unparsed():
    chat = PV.OpenAIProvider(model=GPT, api_key="k")
    resp = PV.OpenAIProvider(model=GPT, api_key="k", api_mode="responses")

    def msg(**m):
        return {"choices": [{"message": {"role": "assistant", **m}, "finish_reason": "stop"}]}

    # content as a list of typed parts
    c = chat.parse_body("a", msg(content=[{"type": "text", "text": "Q1: "},
                                          {"type": "output_text", "text": "a=1"}]))
    assert c.text == "Q1: a=1" and not c.unparsed
    # refusals are answers (never re-sent), in either wire shape
    for body in (msg(content=None, refusal="I can't help with that"),
                 msg(content=[{"type": "refusal", "refusal": "no"}])):
        c = chat.parse_body("a", body)
        assert c.stop_reason == "refusal" and c.error == "refusal" and not c.unparsed
        assert R.answered({"completion": c.text, "stop_reason": c.stop_reason})
    c = resp.parse_body("a", {"status": "completed", "output": [{"type": "message", "content": [
        {"type": "refusal", "refusal": "no"}]}]})
    assert c.stop_reason == "refusal" and not c.unparsed
    # recognizably empty: retried
    for body in (msg(content=None), msg(content=""), msg(content=[]), {"choices": []},
                 msg(content=None, reasoning_content="thought a lot", tool_calls=[], audio=None)):
        c = chat.parse_body("a", body)
        assert c.text is None and not c.unparsed and c.error == PV.NO_TEXT, body
    assert chat.parse_body("a", {"error": {"message": "nope"}}).error == "error: nope"
    c = resp.parse_body("a", {"status": "failed", "error": {"message": "server"}, "output": []})
    assert c.error == "error: server" and not c.unparsed
    # output the parser does not read: unparsed
    for body in (msg(content=None, tool_calls=[{"id": "t"}]), msg(content={"text": "Q1"}),
                 msg(content=[{"type": "image", "url": "x"}]), msg(content=None, audio={"d": "x"}),
                 {"choices": [{"finish_reason": "stop"}]}, {"data": {"choices": []}}, {"id": "x"}):
        c = chat.extract("a", body)
        assert c.unparsed and c.error.startswith(PV.UNPARSED), body
    for body in ({"status": "completed", "output": [{"type": "function_call", "name": "f"}]},
                 {"status": "completed", "output": [{"type": "message", "content": [
                     {"type": "output_audio", "data": "x"}]}]},
                 {"status": "completed", "output": "Q1: a=1"}, {"status": "completed"}):
        c = resp.extract("a", body)
        assert c.unparsed and c.error.startswith(PV.UNPARSED), body
    # the wire shape is read off the body, not assumed from api_mode
    c = chat.parse_body("a", {"status": "completed", "output": [{"type": "message", "content": [
        {"type": "output_text", "text": "Q1: a=2"}]}], "usage": {"input_tokens": 5, "output_tokens": 6}})
    assert c.text == "Q1: a=2" and c.usage["output_tokens"] == 6
    assert resp.parse_body("a", msg(content="Q1: a=3")).text == "Q1: a=3"
    # batch lines
    assert chat.parse_batch_line({"custom_id": "a", "response": {"body": msg(content="x")}}).unparsed
    assert chat.parse_batch_line({"custom_id": "a", "response": {"status_code": 200}}).unparsed
    c = chat.parse_batch_line({"custom_id": "a", "error": {"message": "expired"}})
    assert c.error == "error: expired" and not c.unparsed
    assert chat.extract("a", "", http_status=200).error == "empty response body"


# ---------------------------------------------------------------------------
# archives written before this change still resume, score and cost
# ---------------------------------------------------------------------------
OLD_KEYS = ("raw_id", "http_status", "unparsed")


def test_run_dir_from_before_the_raw_archive_still_resumes_and_scores(build, capsys):
    from proforma20q.cli import main
    pdir, _tup, _s, sp, _tmp = build
    n = _n_origins(build)
    R.run(_cfg(build, mode="sync", limit=n - 2), openai_sync(lambda i, req: chat_body()))
    run_dir = _run_dir(build, GPT)
    # rewrite the directory as the previous version left it: no raw archive,
    # records without the new fields, CRLF line ends, a torn last line
    old = [{k: v for k, v in r.items() if k not in OLD_KEYS} for r in _resp(run_dir)]
    (run_dir / R.RAW_RESPONSES).unlink()
    (run_dir / R.RESPONSES).write_bytes(
        "".join(json.dumps(r, ensure_ascii=False) + "\r\n" for r in old).encode("utf-8")
        + b'{"custom_id": "torn')
    assert main(["llm", "reparse", "--run-dir", str(run_dir)]) == 0     # nothing to do
    assert "nothing to re-extract" in capsys.readouterr().out

    p = openai_sync(lambda i, req: chat_body())
    s = R.run(_cfg(build, mode="sync"), p)
    assert s["already_done"] == n - 2 and len(p.calls) == 2 and s["answered"] == n
    recs = _resp(run_dir)
    assert len(recs) == n and [("raw_id" in r) for r in recs] == [False] * (n - 2) + [True] * 2
    _df, rep = build_forecast(run_dir, pdir, TAG, sp)
    assert rep["n_origins_scored"] == n and rep["origins_dropped"] == {}
    assert summarize_cost(recs, GPT)["billed_calls"] == n
    assert R.reparse(run_dir)["unparsed_before"] == 0


# ---------------------------------------------------------------------------
# Anthropic batches through the Portkey gateway; bounded retries
#
# Built from the gateway's DOCUMENTED shapes (POST /v1/batches, GET
# /v1/batches/{id}, GET /v1/batches/{id}/output) and the one behaviour seen
# on a real ended batch: the native results route answers HTTP 500. Nothing
# here has run against the real gateway.
# ---------------------------------------------------------------------------
GATEWAY = "https://api.portkey.ai"
PORTKEY_500 = {"status": "failure", "message": "Something went wrong"}


class PortkeyWire:
    """A gateway that proxies Anthropic's batch create and retrieve, answers
    500 on the native results route, and serves its own batch API."""

    def __init__(self, n_origins, **provider_kw):
        self.n = n_origins
        self.submits: list[tuple[str, list[str]]] = []      # (route, custom ids)
        self.hits: list[str] = []
        self.output_status = 200                            # of /v1/batches/{id}/output
        self.output_body = None                             # None: one result line per request
        self.portkey_polls = 0
        self.sleeps: list[float] = []
        self.served = b""
        provider_kw.setdefault("header_env", ["x-portkey-api-key=PORTKEY_API_KEY"])
        provider_kw.setdefault("extra_headers", ["x-portkey-provider: anthropic"])
        self.provider = PV.AnthropicProvider(model=CLAUDE, api_key=None, poll_secs=0,
                                             base_url=GATEWAY, http_client=_client(self.handle),
                                             **provider_kw)
        self.provider._sleep = self.sleeps.append

    def handle(self, req):
        path = req.url.path
        self.hits.append(f"{req.method} {path}")
        assert req.headers["x-portkey-api-key"] == ENV["PORTKEY_API_KEY"]
        assert req.headers["x-portkey-provider"] == "anthropic" and "x-api-key" not in req.headers
        if req.method == "POST" and path in ("/v1/messages/batches", "/v1/batches"):
            ids = [r["custom_id"] for r in json.loads(req.content)["requests"]]
            self.submits.append((path, ids))
            return httpx.Response(200, json={"id": f"msgbatch_{len(self.submits)}"})
        if path.endswith("/results"):                       # the native route, through the gateway
            return httpx.Response(500, json=PORTKEY_500)
        if path.endswith("/output"):
            if self.output_status != 200:
                return httpx.Response(self.output_status, json=PORTKEY_500)
            ids = self.submits[-1][1]
            self.served = self.output_body if self.output_body is not None else "".join(
                json.dumps(_msg_line(cid), ensure_ascii=False) + "\n" for cid in ids).encode("utf-8")
            return httpx.Response(200, content=self.served)
        bid = path.rsplit("/", 1)[1]
        if path.startswith("/v1/messages/batches/"):
            return httpx.Response(200, json={"id": bid, "processing_status": "ended",
                                             "request_counts": {"succeeded": self.n},
                                             "results_url": "https://api.anthropic.com/past/the/gateway"})
        if path.startswith("/v1/batches/"):                 # OpenAI-shaped; status may be null
            self.portkey_polls += 1
            done = self.n if self.portkey_polls > 1 else 0
            return httpx.Response(200, json={"id": bid, "status": None, "request_counts": {
                "total": self.n, "completed": done, "failed": 0}})
        raise AssertionError(f"unexpected {req.method} {req.url}")

    def count(self, suffix):
        return sum(h.endswith(suffix) for h in self.hits)


@pytest.fixture()
def portkey_env(monkeypatch):
    monkeypatch.setenv("PORTKEY_API_KEY", ENV["PORTKEY_API_KEY"])


def _batch_entry(run_dir, i=0):
    return json.loads((run_dir / R.BATCH_SIDECAR).read_text())["batches"][i]


def test_gateway_results_500_falls_back_to_the_gateway_output_route(build, portkey_env):
    n = _n_origins(build)
    wire = PortkeyWire(n)                                   # --batch-route auto (the default)
    s = R.run(_cfg(build, mode="batch"), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    assert s["answered"] == n and wire.submits[0][0] == "/v1/messages/batches"
    # the native results route failed once; the gateway's own was tried at once, not after a wait
    assert wire.count("/results") == 1 and wire.count("/output") == 1 and wire.sleeps == []
    saved = run_dir / "batch_output__msgbatch_1.jsonl"
    assert saved.read_bytes() == wire.served and len(_raw(run_dir)) == len(_resp(run_dir)) == n
    b = _batch_entry(run_dir)
    assert b["collected"] and b["batch_route"] == "auto"
    assert b["output_urls"] == {saved.name: f"{GATEWAY}/v1/batches/msgbatch_1/output"}
    assert json.loads((run_dir / R.RUN_META).read_text())["batch_route"] == "auto"
    assert ENV["PORTKEY_API_KEY"] not in (run_dir / R.BATCH_SIDECAR).read_text()
    R.run(_cfg(build, mode="batch"), wire.provider)         # nothing more to fetch or send
    assert len(wire.submits) == 1 and wire.count("/output") == 1


def test_results_fetch_stops_after_bounded_attempts_and_nothing_is_resubmitted(build, portkey_env):
    n = _n_origins(build)
    wire = PortkeyWire(n)
    wire.output_status = 500                                # no route serves the results
    wire.provider.max_attempts = 3
    with pytest.raises(PV.ProviderError) as ei:
        R.run(_cfg(build, mode="batch"), wire.provider)
    msg = str(ei.value)
    assert "batch msgbatch_1 results" in msg and "after 3 attempts" in msg
    assert "nothing was resubmitted" in msg and "remain retrievable" in msg
    assert ENV["PORTKEY_API_KEY"] not in msg
    assert wire.count("/results") == 3 and wire.count("/output") == 3 and len(wire.sleeps) == 2
    run_dir = _run_dir(build, CLAUDE)
    b = _batch_entry(run_dir)
    assert b["batch_id"] == "msgbatch_1" and not b["collected"] and "output_files" not in b
    assert not list(run_dir.glob("batch_output__*")) and _resp(run_dir) == []
    with pytest.raises(SystemExit, match="uncollected batch"):         # sync would pay twice
        R.run(_cfg(build, mode="sync"), wire.provider)

    wire.output_status = 200                                # the gateway recovers: same command
    s = R.run(_cfg(build, mode="batch"), wire.provider)
    assert s["answered"] == n and len(wire.submits) == 1 and _batch_entry(run_dir)["collected"]


def test_retries_are_bounded_on_the_direct_route_too(tmp_path):
    hits = []

    def handler(req):
        hits.append(req.url.path)
        return httpx.Response(404 if "gone" in req.url.path else 529, json={"error": {"message": "x"}})

    p = PV.AnthropicProvider(model=CLAUDE, api_key="sk-test-key-0001", poll_secs=0,
                             http_client=_client(handler))
    p._sleep = lambda s: None
    assert p.max_attempts == PV.MAX_FETCH_ATTEMPTS and p._batch_routes() == ("native",)
    with pytest.raises(PV.ProviderError, match=r"batch msgbatch_9 retrieve: still failing after 15"):
        p.poll_batch("msgbatch_9")
    assert hits == ["/v1/messages/batches/msgbatch_9"] * 15            # one route, bounded
    # a hard refusal is raised at once: retrying cannot help
    hits.clear()
    with pytest.raises(PV.ProviderError, match="HTTP 404"):
        p.poll_batch("gone_1")
    assert len(hits) == 1
    # OpenAI: the same bound, and the batch is named
    q = PV.OpenAIProvider(model=GPT, api_key="sk-test-key-0001", poll_secs=0,
                          http_client=_client(handler))
    q._sleep = lambda s: None
    q.max_attempts = 2
    with pytest.raises(PV.ProviderError, match="batch batch_3 retrieve: still failing after 2"):
        q.poll_batch("batch_3")
    with pytest.raises(PV.ProviderError, match=r"batch batch_3 results \(batch_output__batch_3.jsonl\)"):
        q.download_batch_outputs("batch_3", {"output_file_id": "f1"}, tmp_path)
    assert not list(tmp_path.iterdir())                                # no half-written file


def test_portkey_batch_route_uses_the_gateway_batch_api(build, portkey_env):
    n = _n_origins(build)
    wire = PortkeyWire(n, batch_route="portkey")
    assert wire.provider.describe()["batch_route"] == "portkey"
    s = R.run(_cfg(build, mode="batch"), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    assert s["answered"] == n
    assert not any("/v1/messages/" in h for h in wire.hits)            # the gateway's API only
    assert wire.submits == [("/v1/batches", [r["custom_id"] for r in _resp(run_dir)])]
    # status null with the counts complete is terminal; the first poll was not
    assert wire.portkey_polls == 2 and wire.count("/output") == 1
    b = _batch_entry(run_dir)
    assert b["collected"] and b["batch_route"] == "portkey" and b["n_succeeded"] == n
    assert b["final_status"]["request_counts"] == {"total": n, "completed": n, "failed": 0}
    assert b["output_urls"] == {"batch_output__msgbatch_1.jsonl":
                                f"{GATEWAY}/v1/batches/msgbatch_1/output"}
    assert json.loads((run_dir / R.RUN_META).read_text())["batch_route"] == "portkey"
    raw = _raw(run_dir)[0]
    assert raw["raw"] == _msg_line(raw["custom_id"]) and raw["batch_id"] == "msgbatch_1"


def test_batch_route_choices_and_status_shapes():
    P = PV.AnthropicProvider
    direct = P(model=CLAUDE, api_key="k")
    assert direct.batch_route == "auto" and direct._batch_routes() == ("native",)
    assert direct.batch_output_sources("b1", {"results_url": "https://api.anthropic.com/r"}) == [
        ("batch_output__b1.jsonl", ["https://api.anthropic.com/r"])]
    gw = P(model=CLAUDE, api_key="k", base_url=GATEWAY + "/")
    assert gw._batch_routes() == ("native", "portkey")
    assert gw.batch_output_sources("b1", {"results_url": "https://api.anthropic.com/r"}) == [
        ("batch_output__b1.jsonl", [f"{GATEWAY}/v1/messages/batches/b1/results",
                                    f"{GATEWAY}/v1/batches/b1/output"])]
    native = P(model=CLAUDE, api_key="k", base_url=GATEWAY, batch_route="native")
    assert native.batch_output_sources("b1", {})[0][1] == [f"{GATEWAY}/v1/messages/batches/b1/results"]
    assert "--batch-route portkey" in native._retry_hint() and gw._retry_hint() == ""
    with pytest.raises(ValueError, match="batch_route"):
        P(model=CLAUDE, api_key="k", batch_route="bogus")
    with pytest.raises(ValueError, match="Anthropic batches only"):
        PV.make_provider("openai", GPT, batch_route="portkey")
    assert PV.make_provider("openai", GPT, batch_route="auto").name == "openai"
    assert PV.make_provider(None, CLAUDE, batch_route="portkey").batch_route == "portkey"

    done = P.batch_done
    assert done({"processing_status": "ended"}) and not done({"processing_status": "in_progress"})
    # Anthropic's own status wins when both are present
    assert not done({"processing_status": "in_progress", "status": "completed"})
    for st in ("completed", "ended", "failed", "expired", "cancelled"):
        assert done({"status": st}), st
    assert not done({"status": "in_progress", "request_counts": {"total": 5, "completed": 4}})
    assert done({"status": None, "request_counts": {"total": 5, "completed": 4, "failed": 1}})
    assert not done({"status": None, "request_counts": {"total": 0}}) and not done({})
    assert direct.batch_problem({"status": "expired"}) == "batch expired"
    assert direct.batch_problem({"status": "completed"}) is None
    assert direct.batch_problem({"processing_status": "ended"}) is None


def test_a_download_with_no_result_never_marks_the_batch_collected(build, portkey_env):
    """A gateway answering 200 with nothing (or with an error object) must not
    make the next run resubmit a batch that was paid for."""
    n = _n_origins(build)
    wire = PortkeyWire(n)
    run_dir = _run_dir(build, CLAUDE)
    saved = run_dir / "batch_output__msgbatch_1.jsonl"
    for body, why in ((b"", "holds no result at all"),
                      (json.dumps(PORTKEY_500).encode(), "could not be matched")):
        wire.output_body = body
        with pytest.raises(SystemExit, match=why):
            R.run(_cfg(build, mode="batch"), wire.provider)
        b = _batch_entry(run_dir)
        assert not b["collected"] and b["collect_blocked"]["n_results"] == 0
        assert saved.read_bytes() == body and len(wire.submits) == 1
        with pytest.raises(SystemExit, match=why):                     # a rerun: still no resubmit,
            R.run(_cfg(build, mode="batch"), wire.provider)            # and no second download
        assert len(wire.submits) == 1
        saved.rename(saved.with_name(saved.name + f".bad{len(body)}"))  # kept, set aside by hand
    assert wire.count("/output") == 2
    wire.output_body = None                                 # the real results, fetched again
    s = R.run(_cfg(build, mode="batch"), wire.provider)
    assert s["answered"] == n and len(wire.submits) == 1 and _batch_entry(run_dir)["collected"]


# ---------------------------------------------------------------------------
# batch bookkeeping: lines that are not a result of this run
# ---------------------------------------------------------------------------
def test_stray_batch_lines_are_kept_counted_and_do_not_block_a_complete_batch(build, capsys):
    wire = AnthropicBatchWire()
    wire.extra = (b"<html>upstream hiccup</html>\n"
                  + json.dumps(_msg_line("someone-elses-request")).encode() + b"\n")
    n = _n_origins(build)
    s = R.run(_cfg(build, mode="batch"), wire.provider)
    run_dir = _run_dir(build, CLAUDE)
    assert s["answered"] == n and s["batches_collected"] == 1
    assert (s["batch_non_json_lines"], s["batch_unknown_custom_id"]) == (1, 1)
    b = _batch_entry(run_dir)
    assert b["collected"] and (b["n_non_json_lines"], b["n_unknown_custom_id"]) == (1, 1)
    assert b["results_url"].endswith("/msgbatch_1/results")
    saved = (run_dir / "batch_output__msgbatch_1.jsonl").read_bytes()
    assert saved == wire.served["msgbatch_1"] and saved.endswith(wire.extra)   # still in the file
    assert len(_raw(run_dir)) == len(_resp(run_dir)) == n
    out = capsys.readouterr().out
    assert "1 not JSON, 1 with an unknown custom_id" in out
    R.run(_cfg(build, mode="batch"), wire.provider)
    assert len(wire.submits) == 1


# ---------------------------------------------------------------------------
# the complete usage object and the ids are in the raw archive
# ---------------------------------------------------------------------------
def test_full_usage_and_ids_are_kept_and_reasoning_tokens_surfaced(build, capsys):
    from proforma20q.llm.cli import _print_cost
    usage = {"prompt_tokens": 1000, "completion_tokens": 2000, "total_tokens": 3000,
             "prompt_tokens_details": {"cached_tokens": 400, "audio_tokens": 0},
             "completion_tokens_details": {"reasoning_tokens": 1536, "audio_tokens": 0,
                                           "accepted_prediction_tokens": 0}}

    def respond(i, req):
        return {**chat_body(), "id": f"chatcmpl-{i}", "system_fingerprint": "fp_abc",
                "service_tier": "default", "usage": usage}

    n = _n_origins(build)
    R.run(_cfg(build, mode="sync"), openai_sync(respond))
    run_dir = _run_dir(build, GPT)
    recs, raws = _resp(run_dir), _raw(run_dir)
    for i, (rec, raw) in enumerate(zip(recs, raws), 1):
        assert raw["raw"] == respond(i, None)                          # the whole body, as received
        assert raw["raw"]["usage"] == usage and raw["raw"]["id"] == f"chatcmpl-{i}"
        assert rec["usage"] == {"input_tokens": 600, "output_tokens": 2000,
                                "cache_creation_input_tokens": 0, "cache_read_input_tokens": 400,
                                "reasoning_tokens": 1536}
    cost = summarize_cost(recs, "gpt-5.5")
    assert cost["reasoning_tokens"] == 1536 * n and cost["reasoning_tokens_calls"] == n
    assert "reasoning_tokens" not in cost["tokens"]
    bare = [{**r, "usage": {k: v for k, v in r["usage"].items() if k != "reasoning_tokens"}}
            for r in recs]
    plain = summarize_cost(bare, "gpt-5.5")
    assert plain["reasoning_tokens"] is None and plain["cost_usd"] == cost["cost_usd"] > 0
    _print_cost(cost)
    assert f"reasoning tokens: {1536 * n:,}" in capsys.readouterr().out
    _print_cost(plain)
    assert "reasoning tokens" not in capsys.readouterr().out

    # the Responses API spelling; a body without the detail keeps the four counters only
    resp = PV.OpenAIProvider(model=GPT, api_key="k", api_mode="responses")
    c = resp.parse_body("a", {"status": "completed", "output": [{"type": "message", "content": [
        {"type": "output_text", "text": "Q1: a=1"}]}], "usage": {
            "input_tokens": 10, "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 32}}})
    assert c.usage["reasoning_tokens"] == 32 and c.usage["output_tokens"] == 50
    assert set(resp.parse_body("a", chat_body()).usage) == {
        "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"}
    # a thinking block's signature and the message id survive in a batch's raw record
    line = _msg_line("x")
    assert line["result"]["message"]["content"][0]["signature"] == "s"
    assert line["result"]["message"]["id"] == "msg_1"                  # asserted verbatim above
