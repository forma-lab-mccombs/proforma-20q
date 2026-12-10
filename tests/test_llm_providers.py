"""Provider adapters with mocked HTTP: no network, no keys, no spend."""
from __future__ import annotations

import json

import pytest

httpx = pytest.importorskip("httpx")

from llm_synth import no_network  # noqa: F401,E402
from proforma20q.llm import providers as PV  # noqa: E402


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
def test_effort_resolution():
    assert PV.resolve_effort("anthropic", "paper") == "high"
    assert PV.resolve_effort("openai", "paper") == "medium"
    assert PV.resolve_effort("anthropic", None) == "high"
    assert PV.resolve_effort("anthropic", "default") is None
    assert PV.resolve_effort("openai", "xhigh") == "xhigh"


def test_infer_provider():
    assert PV.infer_provider("claude-opus-5-5") == "anthropic"
    assert PV.infer_provider("gpt-5.5") == "openai"
    assert PV.infer_provider("o3-mini") == "openai"
    assert PV.infer_provider("mystery-1") is None
    with pytest.raises(ValueError):
        PV.make_provider(None, "mystery-1")


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-opus-4-8", "claude-sonnet-5",
                                   "claude-some-future-model-9", "my-gateway/claude-x"])
def test_adaptive_thinking_is_the_default(model):
    tp = PV.anthropic_thinking_params(model, "high")
    assert tp == {"thinking": {"type": "adaptive", "display": "summarized"},
                  "output_config": {"effort": "high"}}
    assert "output_config" not in PV.anthropic_thinking_params(model, None)


@pytest.mark.parametrize("model", ["claude-sonnet-4-6", "claude-haiku-4-5-20251001",
                                   "claude-opus-4-1"])
def test_budget_tokens_only_for_enumerated_models(model):
    tp = PV.anthropic_thinking_params(model, "high")
    assert tp["thinking"]["type"] == "enabled"
    assert tp["thinking"]["budget_tokens"] == PV.MEDIUM_THINKING_BUDGET
    assert "output_config" not in tp


def test_anthropic_request_params_shape():
    p = PV.AnthropicProvider(model="claude-opus-5-5", api_key="sk-secret-xyz")
    body = p.request_params("SYS", "USER")
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 64000
    assert body["system"] == [{"type": "text", "text": "SYS",
                               "cache_control": {"type": "ephemeral"}}]
    assert body["messages"] == [{"role": "user", "content": "USER"}]
    assert body["output_config"] == {"effort": "high"}
    assert "temperature" not in body
    d = p.describe()
    assert d["effort_sent"] == "high" and "sk-secret" not in json.dumps(d)


def test_openai_request_body_shapes():
    p = PV.OpenAIProvider(model="gpt-5.5", api_key="k")
    b = p.request_body("S", "U")
    assert b["reasoning_effort"] == "medium" and b["max_completion_tokens"] == 64000
    assert b["messages"][0] == {"role": "system", "content": "S"}
    r = PV.OpenAIProvider(model="gpt-5.5", api_key="k", api_mode="responses",
                          effort="default").request_body("S", "U")
    assert r["reasoning"] == {"summary": "detailed"} and r["max_output_tokens"] == 64000


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(PV.ProviderError):
        PV.AnthropicProvider(model="claude-opus-5-5").headers()
    # a gateway header alone is enough
    h = PV.AnthropicProvider(model="claude-opus-5-5",
                             extra_headers=["x-portkey-api-key: abc"]).headers()
    assert h["x-portkey-api-key"] == "abc" and "x-api-key" not in h


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------
def _msg(content, stop="end_turn"):
    return {"content": content, "stop_reason": stop,
            "usage": {"input_tokens": 10, "output_tokens": 20,
                      "cache_creation_input_tokens": 3, "cache_read_input_tokens": 4}}


def test_anthropic_parse_with_thinking_blocks():
    c = PV.AnthropicProvider.parse_batch_line({"custom_id": "a", "result": {
        "type": "succeeded", "message": _msg([
            {"type": "thinking", "thinking": "step 1", "signature": "x"},
            {"type": "thinking", "thinking": "", "signature": "y"},   # display omitted
            {"type": "redacted_thinking", "data": "zz"},
            {"type": "text", "text": "Q1: revtq=1"}])}})
    assert c.text == "Q1: revtq=1" and c.thinking == "step 1" and c.error is None
    assert c.usage["cache_read_input_tokens"] == 4 and not c.truncated


def test_anthropic_parse_truncation_refusal_and_errors():
    t = PV.AnthropicProvider.parse_message("a", _msg([{"type": "text", "text": "Q1: x=1"}],
                                                     stop="max_tokens"))
    assert t.truncated and t.text == "Q1: x=1"
    r = PV.AnthropicProvider.parse_message("b", _msg([], stop="refusal"))
    assert r.text is None and r.error == "refusal"
    only_thinking = PV.AnthropicProvider.parse_message(
        "c", _msg([{"type": "thinking", "thinking": "hmm"}], stop="max_tokens"))
    assert only_thinking.text is None and "no text" in only_thinking.error
    e = PV.AnthropicProvider.parse_batch_line({"custom_id": "d", "result": {
        "type": "errored", "error": {"type": "error",
                                     "error": {"type": "overloaded_error", "message": "busy"}}}})
    assert e.text is None and e.error == "errored: busy"
    x = PV.AnthropicProvider.parse_batch_line({"custom_id": "e", "result": {"type": "expired"}})
    assert x.error == "expired"


def test_openai_parse_chat_and_responses():
    p = PV.OpenAIProvider(model="gpt-5.5", api_key="k")
    c = p.parse_body("a", {"choices": [{"message": {"content": "Q1: a=1"},
                                        "finish_reason": "length"}],
                           "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                                     "prompt_tokens_details": {"cached_tokens": 30}}})
    assert c.text == "Q1: a=1" and c.truncated
    assert c.usage == {"input_tokens": 70, "output_tokens": 50,
                       "cache_creation_input_tokens": 0, "cache_read_input_tokens": 30}
    r = PV.OpenAIProvider(model="gpt-5.5", api_key="k", api_mode="responses")
    c2 = r.parse_body("b", {"status": "completed", "output": [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "think"}]},
        {"type": "message", "content": [{"type": "output_text", "text": "Q1: a=2"}]}],
        "usage": {"input_tokens": 10, "output_tokens": 5}})
    assert c2.text == "Q1: a=2" and c2.thinking == "think" and c2.error is None
    c3 = r.parse_body("c", {"status": "incomplete",
                            "incomplete_details": {"reason": "max_output_tokens"},
                            "output": [], "usage": {}})
    assert c3.text is None and c3.truncated and "max_output_tokens" in c3.error


# ---------------------------------------------------------------------------
# batch round trips over a mocked transport
# ---------------------------------------------------------------------------
def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_anthropic_batch_create_poll_results():
    seen = {"polls": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers["x-api-key"] == "sk-test"
        assert req.headers["anthropic-version"] == PV.anthropic_api_version()
        if req.method == "POST" and req.url.path == "/v1/messages/batches":
            body = json.loads(req.content)
            seen["create"] = body
            return httpx.Response(200, json={"id": "msgbatch_1", "processing_status": "in_progress"})
        if req.method == "GET" and req.url.path == "/v1/messages/batches/msgbatch_1":
            seen["polls"] += 1
            if seen["polls"] == 1:
                return httpx.Response(503)              # transient: retried, not fatal
            done = seen["polls"] >= 3
            return httpx.Response(200, json={
                "id": "msgbatch_1", "processing_status": "ended" if done else "in_progress",
                "request_counts": {"succeeded": 2 if done else 0},
                "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_1/results"})
        if req.url.path.endswith("/results"):
            lines = [
                {"custom_id": "o2", "result": {"type": "succeeded", "message": _msg(
                    [{"type": "thinking", "thinking": "r"}, {"type": "text", "text": "Q1: a=1"}])}},
                {"custom_id": "o1", "result": {"type": "errored",
                                               "error": {"type": "invalid_request_error",
                                                         "message": "bad"}}},
            ]
            return httpx.Response(200, text="\n".join(json.dumps(x) for x in lines) + "\n")
        raise AssertionError(f"unexpected {req.method} {req.url}")

    p = PV.AnthropicProvider(model="claude-opus-5-5", api_key="sk-test",
                             http_client=_client(handler), poll_secs=0)
    p._sleep = lambda s: None
    info = p.submit_batch([("o1", "SYS", "U1"), ("o2", "SYS", "U2")])
    assert info == {"batch_id": "msgbatch_1", "n_requests": 2}
    reqs = seen["create"]["requests"]
    assert [r["custom_id"] for r in reqs] == ["o1", "o2"]
    assert reqs[0]["params"]["thinking"]["type"] == "adaptive"
    status = p.poll_batch("msgbatch_1")
    assert p.batch_done(status) and seen["polls"] == 3
    res = {c.custom_id: c for c in p.iter_batch_results(status)}
    assert res["o2"].text == "Q1: a=1" and res["o2"].thinking == "r"
    assert res["o1"].text is None and "bad" in res["o1"].error


def test_anthropic_base_url_and_gateway_headers():
    hit = {}

    def handler(req):
        hit["url"] = str(req.url)
        hit["hdr"] = req.headers.get("x-portkey-api-key")
        return httpx.Response(200, json={"id": "b"})

    p = PV.AnthropicProvider(model="claude-opus-5-5", base_url="https://gw.example/",
                             extra_headers={"x-portkey-api-key": "pk"},
                             http_client=_client(handler))
    p.submit_batch([("o", "s", "u")])
    assert hit["url"] == "https://gw.example/v1/messages/batches" and hit["hdr"] == "pk"


def test_anthropic_batch_create_failure_is_loud():
    p = PV.AnthropicProvider(model="claude-opus-5-5", api_key="k",
                             http_client=_client(lambda r: httpx.Response(400, text="nope")))
    with pytest.raises(PV.ProviderError, match="HTTP 400"):
        p.submit_batch([("o", "s", "u")])


def test_openai_batch_upload_create_poll_results():
    state = {"polls": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers["authorization"] == "Bearer sk-oai"
        path = req.url.path
        if req.method == "POST" and path == "/v1/files":
            body = req.content.decode("utf-8", "replace")
            assert '"custom_id": "o1"' in body and "/v1/chat/completions" in body
            assert 'name="purpose"' in body
            return httpx.Response(200, json={"id": "file-in"})
        if req.method == "POST" and path == "/v1/batches":
            j = json.loads(req.content)
            assert j == {"input_file_id": "file-in", "endpoint": "/v1/chat/completions",
                         "completion_window": "24h"}
            return httpx.Response(200, json={"id": "batch_9", "status": "validating"})
        if req.method == "GET" and path == "/v1/batches/batch_9":
            state["polls"] += 1
            st = "completed" if state["polls"] >= 2 else "in_progress"
            return httpx.Response(200, json={"id": "batch_9", "status": st,
                                             "output_file_id": "file-out",
                                             "error_file_id": "file-err"})
        if path == "/v1/files/file-out/content":
            line = {"custom_id": "o1", "response": {"status_code": 200, "body": {
                "choices": [{"message": {"content": "Q1: a=1"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 3}}}}
            return httpx.Response(200, text=json.dumps(line) + "\n")
        if path == "/v1/files/file-err/content":
            line = {"custom_id": "o2", "response": {"status_code": 429, "body": {
                "error": {"message": "rate"}}}}
            return httpx.Response(200, text=json.dumps(line) + "\n")
        raise AssertionError(f"unexpected {req.method} {req.url}")

    p = PV.OpenAIProvider(model="gpt-5.5", api_key="sk-oai", http_client=_client(handler),
                          poll_secs=0)
    p._sleep = lambda s: None
    info = p.submit_batch([("o1", "S", "U1"), ("o2", "S", "U2")])
    assert info["batch_id"] == "batch_9" and info["input_file_id"] == "file-in"
    st = p.poll_batch("batch_9")
    assert p.batch_done(st)
    res = {c.custom_id: c for c in p.iter_batch_results(st)}
    assert res["o1"].text == "Q1: a=1"
    assert res["o2"].text is None and "429" in res["o2"].error


def test_openai_sync_retries_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429)
        assert req.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": "Q1: a=1"},
                                                      "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    p = PV.OpenAIProvider(model="gpt-5.5", api_key="k", http_client=_client(handler))
    p._sleep = lambda s: None
    c = p.complete("S", "U", "x")
    assert c.text == "Q1: a=1" and calls["n"] == 2


class _FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


class _FakeMsg(dict):
    def to_dict(self):
        return dict(self)


class _FakeSDK:
    def __init__(self):
        self.kwargs = None
        outer = self

        class _Messages:
            def stream(self, **kw):
                outer.kwargs = kw
                return _FakeStream(_FakeMsg(_msg([{"type": "thinking", "thinking": "t"},
                                                  {"type": "text", "text": "Q1: a=1"}])))
        self.messages = _Messages()


def test_anthropic_sync_uses_sdk_stream_with_thinking_in_extra_body():
    sdk = _FakeSDK()
    p = PV.AnthropicProvider(model="claude-opus-5-5", api_key="k", sdk_client=sdk)
    c = p.complete("SYS", "USER", "cid")
    assert c.text == "Q1: a=1" and c.thinking == "t" and c.custom_id == "cid"
    assert sdk.kwargs["extra_body"] == {"thinking": {"type": "adaptive", "display": "summarized"},
                                        "output_config": {"effort": "high"}}
    assert "thinking" not in sdk.kwargs and sdk.kwargs["model"] == "claude-opus-5-5"


# ---------------------------------------------------------------------------
# review regressions
# ---------------------------------------------------------------------------
def test_effort_keywords_case_insensitive_and_none_passes_through():
    assert PV.resolve_effort("anthropic", "PAPER") == "high"
    assert PV.resolve_effort("openai", " Default ") is None
    assert PV.resolve_effort("openai", "none") == "none"          # a real OpenAI level
    b = PV.OpenAIProvider(model="gpt-5.5", api_key="k", effort="none").request_body("S", "U")
    assert b["reasoning_effort"] == "none"


@pytest.mark.parametrize("model,budget", [
    ("claude-opus-4-1", True), ("claude-opus-4-1-20250805", True),
    ("claude-opus-4-10", False), ("claude-sonnet-4-60", False), ("claude-haiku-4-5", True),
    ("gw/claude-sonnet-4-6", True), ("claude-opus-4-5x", True)])
def test_budget_model_match_is_a_whole_version_token(model, budget):
    tp = PV.anthropic_thinking_params(model, "high")
    assert (tp["thinking"]["type"] == "enabled") is budget


def test_opus_4_1_max_tokens_capped():
    p = PV.AnthropicProvider(model="claude-opus-4-1-20250805", api_key="k")
    assert p.max_tokens == 32000 and p.request_params("s", "u")["max_tokens"] == 32000
    assert p.describe()["max_tokens_requested"] == 64000
    assert PV.AnthropicProvider(model="claude-opus-4-10", api_key="k").max_tokens == 64000


def test_api_and_sdk_versions_recorded_and_used_by_raw_paths():
    p = PV.AnthropicProvider(model="claude-opus-5-5", api_key="k")
    d = p.describe()
    assert d["anthropic_version"] == PV.anthropic_api_version()
    assert p.headers()["anthropic-version"] == d["anthropic_version"]
    assert "sdk_version" in d


def test_check_credentials_is_up_front_and_offline():
    with pytest.raises(PV.ProviderError, match="ANTHROPIC_API_KEY"):
        PV.AnthropicProvider(model="claude-opus-5-5").check_credentials()
    with pytest.raises(PV.ProviderError, match="OPENAI_API_KEY"):
        PV.OpenAIProvider(model="gpt-5.5").check_credentials()


def _sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


SSE_EVENTS = [
    {"type": "message_start", "message": {"id": "m", "role": "assistant", "content": [],
                                          "usage": {"input_tokens": 7, "output_tokens": 1,
                                                    "cache_read_input_tokens": 5}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "s"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Q1: "}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "a=1"}},
    {"type": "content_block_stop", "index": 1},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 42}},
    {"type": "message_stop"},
]


def test_accumulate_sse():
    msg = PV.accumulate_sse(_sse(SSE_EVENTS).splitlines())
    c = PV.AnthropicProvider.parse_message("x", msg)
    assert c.text == "Q1: a=1" and c.thinking == "hm" and c.stop_reason == "end_turn"
    assert c.usage["output_tokens"] == 42 and c.usage["cache_read_input_tokens"] == 5
    with pytest.raises(PV.ProviderError, match="overloaded"):
        PV.accumulate_sse(["data: " + json.dumps({"type": "error", "error": {
            "type": "overloaded_error", "message": "overloaded"}})])


def test_gateway_sync_without_key_never_builds_the_sdk(monkeypatch):
    """--base-url + --header, no key: plain HTTP with only the given headers --
    even with an ambient ANTHROPIC_AUTH_TOKEN, and with the SDK unusable."""
    anthropic = pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "ambient-secret")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://ambient.example")

    def boom(*a, **k):
        raise AssertionError("SDK constructed in gateway mode")
    monkeypatch.setattr(anthropic, "Anthropic", boom)
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        seen["headers"] = dict(req.headers)
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, text=_sse(SSE_EVENTS),
                              headers={"content-type": "text/event-stream"})

    p = PV.AnthropicProvider(model="claude-opus-5-5", base_url="https://gw.example",
                             extra_headers=["x-portkey-api-key: pk"], http_client=_client(handler))
    c = p.complete("SYS", "USER", "cid")
    assert c.text == "Q1: a=1" and c.custom_id == "cid"
    assert seen["url"] == "https://gw.example/v1/messages" and seen["body"]["stream"] is True
    h = {k.lower(): v for k, v in seen["headers"].items()}
    assert h["x-portkey-api-key"] == "pk"
    assert "x-api-key" not in h and "authorization" not in h
    assert "ambient-secret" not in json.dumps(seen)


def test_gateway_sync_retries_then_fails_cleanly():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(529 if calls["n"] == 1 else 400, text="bad request")

    p = PV.AnthropicProvider(model="claude-opus-5-5", base_url="https://gw.example",
                             extra_headers={"x-gw": "1"}, http_client=_client(handler))
    p._sleep = lambda s: None
    with pytest.raises(PV.ProviderError, match="HTTP 400"):
        p.complete("S", "U", "c")
    assert calls["n"] == 2


def test_sdk_request_carries_exactly_the_explicit_key(monkeypatch):
    """Builds a real request with the installed SDK (no network), so it checks
    whichever SDK line is installed: 0.x sends the key as x-api-key, 2.x as
    `Authorization: Bearer`. Either way exactly our key goes out, never an
    ambient ANTHROPIC_AUTH_TOKEN, and never to an ambient ANTHROPIC_BASE_URL."""
    anthropic = pytest.importorskip("anthropic")
    from anthropic._models import FinalRequestOptions
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "ambient-secret")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://ambient.example")
    client = PV.AnthropicProvider(model="claude-opus-5-5", api_key="sk-explicit")._sdk()
    req = client._build_request(FinalRequestOptions(method="post", url="/v1/messages",
                                                    json_data={}))
    h = {k.lower(): v for k, v in req.headers.items()}
    assert str(req.url).startswith(PV.ANTHROPIC_BASE)
    creds = [v for k, v in h.items() if k in ("x-api-key", "authorization")]
    assert creds and all("sk-explicit" in v for v in creds), h
    assert "ambient-secret" not in json.dumps(h)


def test_sdk_sync_on_the_wire_sends_only_the_key(monkeypatch):
    """The real SDK (0.x/1.x, which accept an httpx client) over a mock
    transport: the request carries x-api-key only, at the default base URL."""
    anthropic = pytest.importorskip("anthropic")
    if int(anthropic.__version__.split(".")[0]) >= 2:
        pytest.skip("SDK 2.x sends through its own bundled transport")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "ambient-secret")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://ambient.example")
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        seen["headers"] = {k.lower(): v for k, v in req.headers.items()}
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, text=_sse(SSE_EVENTS),
                              headers={"content-type": "text/event-stream"})

    real = anthropic.Anthropic

    def with_mock(**kw):
        return real(http_client=httpx.Client(transport=httpx.MockTransport(handler)), **kw)
    monkeypatch.setattr(anthropic, "Anthropic", with_mock)
    c = PV.AnthropicProvider(model="claude-opus-5-5", api_key="sk-explicit").complete("S", "U", "c")
    assert c.text == "Q1: a=1" and c.thinking == "hm"
    assert seen["url"].startswith("https://api.anthropic.com/v1/messages")
    assert seen["headers"]["x-api-key"] == "sk-explicit" and "authorization" not in seen["headers"]
    assert seen["body"]["thinking"]["type"] == "adaptive"
    assert seen["body"]["output_config"] == {"effort": "high"}


def test_gateway_batch_results_fetched_through_the_gateway():
    urls = []

    def handler(req):
        urls.append(str(req.url))
        return httpx.Response(200, text="")

    p = PV.AnthropicProvider(model="claude-opus-5-5", base_url="https://gw.example",
                             extra_headers={"x-gw": "1"}, http_client=_client(handler))
    list(p.iter_batch_results({"id": "msgbatch_9", "results_url":
                               "https://api.anthropic.com/v1/messages/batches/msgbatch_9/results"}))
    assert urls == ["https://gw.example/v1/messages/batches/msgbatch_9/results"]
    direct = PV.AnthropicProvider(model="claude-opus-5-5", api_key="k", http_client=_client(handler))
    list(direct.iter_batch_results({"id": "b", "results_url": "https://files.example/r"}))
    assert urls[-1] == "https://files.example/r"


def test_openai_batch_problem_reports_errors():
    p = PV.OpenAIProvider(model="gpt-5.5", api_key="k")
    assert p.batch_problem({"status": "completed"}) is None
    msg = p.batch_problem({"status": "failed", "errors": {"data": [
        {"code": "invalid_request", "message": "bad model", "line": 1}]}})
    assert "failed" in msg and "bad model" in msg and "line 1" in msg
    assert "no error detail" in p.batch_problem({"status": "expired"})
