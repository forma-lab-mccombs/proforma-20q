"""Provider adapters: Anthropic and OpenAI, sync and native batch, own API key.

Each adapter builds the request body for one origin, sends it synchronously or
as part of a native batch, and normalizes every result to a
:class:`Completion` (text, reasoning summary, usage, stop reason, error).

* **Anthropic** -- ``ANTHROPIC_API_KEY``. Sync calls go through the
  ``anthropic`` SDK (streamed, so a 64K ``max_tokens`` never trips the SDK's
  non-streaming timeout guard); batches use the native Message Batches API
  (``POST /v1/messages/batches``, poll, stream ``results_url``) over ``httpx``.
* **OpenAI** -- ``OPENAI_API_KEY``. Sync ``/v1/chat/completions`` (or
  ``/v1/responses`` with ``api_mode='responses'``, which returns a reasoning
  summary) and the native Batch API (upload JSONL to ``/v1/files``, create
  ``/v1/batches``, poll, download the output and error files).

``base_url`` (and ``extra_headers``) point either adapter at a gateway such as
Portkey; no gateway is required. Anthropic's base URL is the root WITHOUT
``/v1``; OpenAI's INCLUDES it. With a gateway header and no Anthropic key, sync
calls are streamed over plain ``httpx`` carrying only the given headers -- the
SDK is never constructed, so it cannot resolve an ambient credential.

**Reasoning effort is an explicit, recorded setting.** ``effort='paper'`` (the
default) resolves to the setting the paper's runs effectively used:

* Anthropic: ``high``. The paper's Claude runs *requested* ``medium``, but the
  gateway they went through did not forward ``output_config.effort``, so they
  ran at the model default, which was ``high`` for those models. Newer models
  can default lower (Claude Opus 5.5 defaults to ``medium``), so this package
  sends ``high`` explicitly rather than relying on the default.
* OpenAI: ``medium`` (``reasoning_effort``), which the paper's GPT runs sent.

``effort='default'`` sends no effort field (the model's own default); any other
value is passed through verbatim, so a level this package has never heard of
works if the provider accepts it.

**Thinking is model-aware**, as the harness's ``_anthropic_thinking_params``:
adaptive thinking (``display: summarized``) is the default, so an unknown or
newer model id just works; only an enumerated set of older models gets a fixed
``budget_tokens`` cap (Sonnet 4.6, whose adaptive thinking ran away on this
prompt, and models that do not support adaptive thinking at all). Effort does
not apply to that branch.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Iterable, Iterator

DEFAULT_MAX_OUTPUT_TOKENS = 64000
MEDIUM_THINKING_BUDGET = 6000
ANTHROPIC_BASE = "https://api.anthropic.com"
# The ``anthropic-version`` header of the raw-HTTP paths (batches, and sync
# calls without an API key). It follows the installed SDK's own default so sync
# and batch requests use ONE API version (SDK 0.x/1.x: 2023-06-01; SDK 2.x:
# 2026-10-21); this fallback applies when the SDK is not installed. The request
# bodies built here (no sampling parameters, no documents, no citations) are
# valid under both.
ANTHROPIC_VERSION = "2023-06-01"
OPENAI_BASE = "https://api.openai.com/v1"
BATCH_HTTP_TIMEOUT_S = 120.0
SYNC_TIMEOUT_S = 600.0
RETRY_STATUSES = (429, 500, 502, 503, 504, 529)

PAPER_EFFORT = {"anthropic": "high", "openai": "medium"}
# Keywords meaning "send no effort field". Not "none": OpenAI accepts
# reasoning_effort="none" as a real level, so it is passed through verbatim.
OMIT_EFFORT = ("default", "omit", "")

# Substrings of Anthropic model ids that take a fixed budget_tokens cap instead
# of adaptive thinking. Everything else (including any unknown id) is adaptive.
# Matched as whole version tokens (see _model_is): "opus-4-1" matches
# claude-opus-4-1 and claude-opus-4-1-20250805, never claude-opus-4-10.
BUDGET_TOKENS_MODELS = (
    "sonnet-4-6",                                       # adaptive runs away -> bound it
    "haiku-4-5", "sonnet-4-5", "opus-4-5", "opus-4-1",  # adaptive-incapable
)

# Models whose maximum output is below DEFAULT_MAX_OUTPUT_TOKENS: max_tokens is
# capped (and the cap recorded) instead of sending a request the API rejects.
MAX_OUTPUT_CAPS = {"opus-4-1": 32000}


def _model_is(model: str, key: str) -> bool:
    """True when ``key`` (e.g. ``opus-4-1``) occurs in ``model`` as a whole
    version token: not preceded by a letter/digit, not followed by a digit."""
    return re.search(r"(?<![0-9a-z])" + re.escape(key) + r"(?![0-9])", (model or "").lower()) is not None


def anthropic_sdk_version() -> str | None:
    try:
        import anthropic
    except ImportError:
        return None
    return getattr(anthropic, "__version__", None)


_API_VERSION_CACHE: list = []


def anthropic_api_version() -> str:
    """The ``anthropic-version`` the installed SDK sends (read from a client
    built with a placeholder key; no network), else ANTHROPIC_VERSION."""
    if _API_VERSION_CACHE:
        return _API_VERSION_CACHE[0]
    v = None
    try:
        import anthropic
        c = anthropic.Anthropic(api_key="probe", base_url="http://127.0.0.1:9")
        v = (getattr(c, "default_headers", None) or {}).get("anthropic-version")
        try:
            c.close()
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001 - SDK missing or changed: fall back
        v = None
    _API_VERSION_CACHE.append(v if isinstance(v, str) and v else ANTHROPIC_VERSION)
    return _API_VERSION_CACHE[0]


class ProviderError(RuntimeError):
    pass


def _httpx():
    try:
        import httpx
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ProviderError("the LLM track needs httpx: pip install 'proforma-20q[llm]'") from e
    return httpx


def resolve_effort(provider: str, effort: str | None) -> str | None:
    """``'paper'``/None -> the paper-comparable level; ``'default'`` -> None
    (send nothing); anything else verbatim."""
    if effort is None or effort.strip().lower() == "paper":
        return PAPER_EFFORT[provider]
    if effort.strip().lower() in OMIT_EFFORT:
        return None
    return effort


def infer_provider(model: str) -> str | None:
    m = (model or "").lower().split("/")[-1]
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith(("gpt", "o1", "o3", "o4", "o5", "chatgpt")):
        return "openai"
    return None


def anthropic_thinking_params(model: str, effort: str | None) -> dict:
    """Request-body fragment for thinking (and effort), model-aware."""
    if any(_model_is(model, t) for t in BUDGET_TOKENS_MODELS):
        return {"thinking": {"type": "enabled", "budget_tokens": MEDIUM_THINKING_BUDGET,
                             "display": "summarized"}}
    out: dict = {"thinking": {"type": "adaptive", "display": "summarized"}}
    if effort:
        out["output_config"] = {"effort": effort}
    return out


@dataclass
class Completion:
    custom_id: str | None
    text: str | None = None
    thinking: str | None = None
    usage: dict | None = None
    error: str | None = None
    stop_reason: str | None = None

    @property
    def truncated(self) -> bool:
        return self.stop_reason in ("max_tokens", "length", "max_output_tokens")

    def as_dict(self) -> dict:
        return asdict(self)


def _parse_headers(extra_headers) -> dict:
    if not extra_headers:
        return {}
    if isinstance(extra_headers, dict):
        return dict(extra_headers)
    out = {}
    for h in extra_headers:
        if ":" not in h:
            raise ValueError(f"--header expects 'Name: value', got {h!r}")
        k, v = h.split(":", 1)
        out[k.strip()] = v.strip()
    return out


@dataclass
class Provider:
    """Common state. Subclasses implement the wire format."""
    model: str
    effort: str | None = "paper"
    max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    base_url: str | None = None
    api_key: str | None = None
    extra_headers: dict = field(default_factory=dict)
    http_client: object = None
    poll_secs: float = 60.0

    name = "base"
    key_env = ""

    def __post_init__(self):
        self.extra_headers = _parse_headers(self.extra_headers)
        self.effort = resolve_effort(self.name, self.effort)
        self._sleep = time.sleep

    # -- plumbing ------------------------------------------------------------
    def key(self) -> str:
        k = self.api_key or os.environ.get(self.key_env, "")
        if not k and not self.extra_headers:
            raise ProviderError(f"{self.key_env} is not set (or pass --header for a gateway)")
        return k

    def check_credentials(self) -> None:
        """Raise ProviderError once, up front, when no credential is configured
        (no network call)."""
        self.key()

    def batch_problem(self, status: dict) -> str | None:
        """A reason string when a finished batch did not complete normally."""
        return None

    @property
    def http(self):
        if self.http_client is None:
            self.http_client = _httpx().Client(timeout=BATCH_HTTP_TIMEOUT_S)
        return self.http_client

    def _get(self, url: str, label: str, stream: bool = False):
        httpx = _httpx()
        while True:
            try:
                r = self.http.get(url, headers=self.headers())
            except httpx.HTTPError as e:
                print(f"    {label}: transient {type(e).__name__}; retrying in {self.poll_secs:.0f}s")
                self._sleep(self.poll_secs)
                continue
            if r.status_code in RETRY_STATUSES:
                print(f"    {label}: HTTP {r.status_code}; retrying in {self.poll_secs:.0f}s")
                self._sleep(self.poll_secs)
                continue
            if r.status_code != 200:
                raise ProviderError(f"{label} failed: HTTP {r.status_code} -- {r.text[:500]}")
            return r

    def _iter_jsonl(self, url: str, label: str, parse) -> Iterator[Completion]:
        r = self._get(url, label)
        for line in r.text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"    WARN: non-JSON result line skipped: {line[:120]}")
                continue
            yield parse(obj)

    def describe(self) -> dict:
        return {"provider": self.name, "model": self.model, "effort": self.effort,
                "max_tokens": self.max_tokens, "base_url": self.base_url or self.default_base,
                "extra_header_names": sorted(self.extra_headers)}

    default_base = ""

    def headers(self) -> dict:  # pragma: no cover - overridden
        raise NotImplementedError


# ===========================================================================
# Anthropic
# ===========================================================================
@dataclass
class AnthropicProvider(Provider):
    sdk_client: object = None

    name = "anthropic"
    key_env = "ANTHROPIC_API_KEY"
    default_base = ANTHROPIC_BASE

    def __post_init__(self):
        super().__post_init__()
        self.max_tokens_requested = self.max_tokens
        for key, cap in MAX_OUTPUT_CAPS.items():
            if _model_is(self.model, key) and self.max_tokens > cap:
                print(f"  NOTE: {self.model} allows at most {cap:,} output tokens; "
                      f"max_tokens capped from {self.max_tokens:,} to {cap:,}")
                self.max_tokens = cap

    @property
    def base(self) -> str:
        """Root URL WITHOUT /v1 (paths append /v1/...), e.g. a gateway's
        https://api.portkey.ai."""
        return (self.base_url or ANTHROPIC_BASE).rstrip("/")

    @property
    def api_version(self) -> str:
        return anthropic_api_version()

    def headers(self) -> dict:
        h = {"anthropic-version": self.api_version, "content-type": "application/json"}
        k = self.key()
        if k:
            h["x-api-key"] = k
        h.update(self.extra_headers)
        return h

    def thinking_params(self) -> dict:
        return anthropic_thinking_params(self.model, self.effort)

    def describe(self) -> dict:
        d = super().describe()
        tp = self.thinking_params()
        d["thinking"] = tp["thinking"]
        d["effort_sent"] = (tp.get("output_config") or {}).get("effort")
        d["anthropic_version"] = self.api_version
        d["sdk_version"] = anthropic_sdk_version()
        if self.max_tokens_requested != self.max_tokens:
            d["max_tokens_requested"] = self.max_tokens_requested
        return d

    def request_params(self, system: str, user: str) -> dict:
        """The Messages API body for one origin (same for sync and batch).
        The system prompt carries an ephemeral cache breakpoint: it is identical
        across every origin of a run."""
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
            **self.thinking_params(),
        }

    @staticmethod
    def parse_message(custom_id, msg: dict) -> Completion:
        content = msg.get("content") or []
        text_parts = [b.get("text") for b in content if b.get("type") == "text" and b.get("text")]
        think = [b.get("thinking") for b in content
                 if b.get("type") == "thinking" and b.get("thinking")]
        u = msg.get("usage") or {}
        usage = {k: (u.get(k) or 0) for k in ("input_tokens", "output_tokens",
                                              "cache_creation_input_tokens",
                                              "cache_read_input_tokens")}
        stop = msg.get("stop_reason")
        text = "".join(text_parts) or None
        err = None
        if text is None:
            err = "refusal" if stop == "refusal" else "succeeded but no text content"
        return Completion(custom_id, text, "\n".join(think) or None, usage, err, stop)

    @classmethod
    def parse_batch_line(cls, obj: dict) -> Completion:
        """One line of the Message Batches results JSONL."""
        cid = obj.get("custom_id")
        result = obj.get("result") or {}
        rtype = result.get("type")
        if rtype == "succeeded":
            return cls.parse_message(cid, result.get("message") or {})
        err = result.get("error") or {}
        if isinstance(err, dict) and "error" in err and isinstance(err["error"], dict):
            err = err["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        return Completion(cid, error=f"{rtype or 'unknown'}: {msg}" if err else (rtype or "unknown"))

    # -- sync -----------------------------------------------------------------
    def _sdk(self):
        """The SDK client, used only with an explicit API key. Key and base
        URL are passed explicitly, so an ambient ANTHROPIC_BASE_URL or CLI
        profile is never used. SDK 0.x also reads ANTHROPIC_AUTH_TOKEN from
        the environment and would send it as a second credential, so it is
        cleared after construction. (Do NOT omit the Authorization header:
        SDK 2.x sends the API key itself as `Authorization: Bearer`.)"""
        if self.sdk_client is None:
            try:
                import anthropic
            except ImportError as e:
                raise ProviderError("sync Anthropic calls need the SDK: "
                                    "pip install 'proforma-20q[llm]'") from e
            client = anthropic.Anthropic(
                api_key=self.key(), base_url=self.base,
                default_headers=dict(self.extra_headers) or None,
                timeout=SYNC_TIMEOUT_S, max_retries=3)
            if getattr(client, "auth_token", None) is not None:
                client.auth_token = None  # ambient ANTHROPIC_AUTH_TOKEN (SDK 0.x)
            self.sdk_client = client
        return self.sdk_client

    def complete(self, system: str, user: str, custom_id: str | None = None) -> Completion:
        if self.sdk_client is None and not (self.api_key or os.environ.get(self.key_env)):
            # Gateway mode (credential in --header only): plain streamed HTTP
            # with exactly the headers given -- the SDK is never constructed,
            # so it cannot resolve or send a credential of its own.
            return self._complete_http(system, user, custom_id)
        p = self.request_params(system, user)
        extra = {k: p.pop(k) for k in ("thinking", "output_config") if k in p}
        with self._sdk().messages.stream(**p, extra_body=extra) as stream:
            msg = stream.get_final_message()
        d = msg.to_dict() if hasattr(msg, "to_dict") else msg.model_dump()
        return self.parse_message(custom_id, d)

    def _complete_http(self, system: str, user: str, custom_id: str | None) -> Completion:
        httpx = _httpx()
        body = {**self.request_params(system, user), "stream": True}
        delay = 5.0
        for attempt in range(4):
            try:
                with self.http.stream("POST", f"{self.base}/v1/messages", headers=self.headers(),
                                      json=body, timeout=SYNC_TIMEOUT_S) as r:
                    if r.status_code in RETRY_STATUSES and attempt < 3:
                        r.read()
                        self._sleep(delay)
                        delay *= 2
                        continue
                    if r.status_code != 200:
                        r.read()
                        raise ProviderError(f"messages failed: HTTP {r.status_code} -- {r.text[:500]}")
                    return self.parse_message(custom_id, accumulate_sse(r.iter_lines()))
            except httpx.HTTPError:
                if attempt == 3:
                    raise
                self._sleep(delay)
                delay *= 2
        raise ProviderError("unreachable")

    # -- batch ----------------------------------------------------------------
    def submit_batch(self, items: Iterable[tuple[str, str, str]]) -> dict:
        reqs = [{"custom_id": cid, "params": self.request_params(s, u)} for cid, s, u in items]
        if not reqs:
            raise ValueError("submit_batch called with zero requests")
        r = self.http.post(f"{self.base}/v1/messages/batches", headers=self.headers(),
                           json={"requests": reqs})
        if r.status_code != 200:
            raise ProviderError(f"batch create failed: HTTP {r.status_code} -- {r.text[:500]}")
        j = r.json()
        if not j.get("id"):
            raise ProviderError(f"batch create returned no id: {r.text[:500]}")
        return {"batch_id": j["id"], "n_requests": len(reqs)}

    def poll_batch(self, batch_id: str, max_polls: int | None = None) -> dict:
        n = 0
        last = None
        while True:
            j = self._get(f"{self.base}/v1/messages/batches/{batch_id}", "batch retrieve").json()
            counts = j.get("request_counts") or {}
            line = f"status={j.get('processing_status')} {counts}"
            if line != last:
                print(f"    [{time.strftime('%H:%M:%S')}] {line}")
                last = line
            if j.get("processing_status") == "ended":
                return j
            n += 1
            if max_polls is not None and n >= max_polls:
                return j
            self._sleep(self.poll_secs)

    @staticmethod
    def batch_done(status: dict) -> bool:
        return status.get("processing_status") == "ended"

    def iter_batch_results(self, status: dict) -> Iterator[Completion]:
        own = f"{self.base}/v1/messages/batches/{status['id']}/results"
        # Through a gateway, the server's results_url points past it (straight
        # at the provider); always fetch through the configured base.
        url = own if self.base_url else (status.get("results_url") or own)
        yield from self._iter_jsonl(url, "batch results", self.parse_batch_line)

    def batch_problem(self, status: dict) -> str | None:
        if status.get("cancel_initiated_at") or status.get("processing_status") == "canceling":
            return "batch was canceled (unprocessed requests come back as 'canceled')"
        return None


# ===========================================================================
# OpenAI
# ===========================================================================
@dataclass
class OpenAIProvider(Provider):
    api_mode: str = "chat"          # "chat" (/v1/chat/completions) | "responses"

    name = "openai"
    key_env = "OPENAI_API_KEY"
    default_base = OPENAI_BASE

    def __post_init__(self):
        super().__post_init__()
        if self.api_mode not in ("chat", "responses"):
            raise ValueError("api_mode must be 'chat' or 'responses'")

    @property
    def base(self) -> str:
        """Root URL INCLUDING /v1 (paths append /files, /batches, ...), e.g.
        https://api.openai.com/v1 or a gateway's https://api.portkey.ai/v1."""
        return (self.base_url or OPENAI_BASE).rstrip("/")

    @property
    def endpoint(self) -> str:
        return "/v1/responses" if self.api_mode == "responses" else "/v1/chat/completions"

    def headers(self) -> dict:
        h = {}
        k = self.key()
        if k:
            h["Authorization"] = f"Bearer {k}"
        h.update(self.extra_headers)
        return h

    def describe(self) -> dict:
        d = super().describe()
        d["api_mode"] = self.api_mode
        return d

    def request_body(self, system: str, user: str) -> dict:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.api_mode == "responses":
            body = {"model": self.model, "input": msgs, "max_output_tokens": self.max_tokens}
            body["reasoning"] = {"summary": "detailed"}
            if self.effort:
                body["reasoning"]["effort"] = self.effort
            return body
        body = {"model": self.model, "messages": msgs, "max_completion_tokens": self.max_tokens}
        if self.effort:
            body["reasoning_effort"] = self.effort
        return body

    @staticmethod
    def _usage_chat(u: dict) -> dict:
        cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)) or 0
        prompt = u.get("prompt_tokens", 0) or 0
        return {"input_tokens": max(prompt - cached, 0),
                "output_tokens": u.get("completion_tokens", 0) or 0,
                "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached}

    @staticmethod
    def _usage_responses(u: dict) -> dict:
        cached = ((u.get("input_tokens_details") or {}).get("cached_tokens", 0)) or 0
        inp = u.get("input_tokens", 0) or 0
        return {"input_tokens": max(inp - cached, 0),
                "output_tokens": u.get("output_tokens", 0) or 0,
                "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached}

    def parse_body(self, custom_id, body: dict) -> Completion:
        if self.api_mode == "responses":
            text_parts, think = [], []
            for item in body.get("output") or []:
                if item.get("type") == "message":
                    text_parts += [b["text"] for b in item.get("content") or []
                                   if b.get("type") == "output_text" and b.get("text")]
                elif item.get("type") == "reasoning":
                    think += [b["text"] for b in item.get("summary") or []
                              if b.get("type") == "summary_text" and b.get("text")]
            usage = self._usage_responses(body.get("usage") or {})
            stop = (body.get("incomplete_details") or {}).get("reason") or body.get("status")
            text = "".join(text_parts) or None
            return Completion(custom_id, text, "\n".join(think) or None, usage,
                              None if text else f"succeeded but no text content ({stop})", stop)
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = message.get("content") or None
        thinking = message.get("reasoning_content") or message.get("reasoning") or None
        stop = choice.get("finish_reason")
        return Completion(custom_id, text, thinking, self._usage_chat(body.get("usage") or {}),
                          None if text else "succeeded but no text content", stop)

    def parse_batch_line(self, obj: dict) -> Completion:
        cid = obj.get("custom_id")
        err = obj.get("error")
        if err:
            return Completion(cid, error=f"error: {err.get('message', err) if isinstance(err, dict) else err}")
        resp = obj.get("response") or {}
        if resp.get("status_code") != 200:
            msg = ((resp.get("body") or {}).get("error") or {}).get("message", "")
            return Completion(cid, error=f"HTTP {resp.get('status_code')}: {msg}")
        return self.parse_body(cid, resp.get("body") or {})

    # -- sync -----------------------------------------------------------------
    def complete(self, system: str, user: str, custom_id: str | None = None) -> Completion:
        httpx = _httpx()
        path = self.endpoint.removeprefix("/v1")
        delay = 5.0
        for attempt in range(4):
            try:
                r = self.http.post(f"{self.base}{path}", headers=self.headers(),
                                   json=self.request_body(system, user), timeout=SYNC_TIMEOUT_S)
            except httpx.HTTPError:
                if attempt == 3:
                    raise
                self._sleep(delay)
                delay *= 2
                continue
            if r.status_code in RETRY_STATUSES and attempt < 3:
                self._sleep(delay)
                delay *= 2
                continue
            if r.status_code != 200:
                raise ProviderError(f"openai {path} failed: HTTP {r.status_code} -- {r.text[:500]}")
            return self.parse_body(custom_id, r.json())
        raise ProviderError("unreachable")

    # -- batch ----------------------------------------------------------------
    def batch_line(self, custom_id: str, system: str, user: str) -> dict:
        return {"custom_id": custom_id, "method": "POST", "url": self.endpoint,
                "body": self.request_body(system, user)}

    def submit_batch(self, items: Iterable[tuple[str, str, str]]) -> dict:
        lines = [self.batch_line(cid, s, u) for cid, s, u in items]
        if not lines:
            raise ValueError("submit_batch called with zero requests")
        payload = ("\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n").encode("utf-8")
        r = self.http.post(f"{self.base}/files", headers=self.headers(),
                           data={"purpose": "batch"},
                           files={"file": ("batch_input.jsonl", payload, "application/jsonl")})
        if r.status_code != 200:
            raise ProviderError(f"file upload failed: HTTP {r.status_code} -- {r.text[:500]}")
        file_id = r.json().get("id")
        r = self.http.post(f"{self.base}/batches", headers=self.headers(),
                           json={"input_file_id": file_id, "endpoint": self.endpoint,
                                 "completion_window": "24h"})
        if r.status_code != 200:
            raise ProviderError(f"batch create failed: HTTP {r.status_code} -- {r.text[:500]}")
        j = r.json()
        if not j.get("id"):
            raise ProviderError(f"batch create returned no id: {r.text[:500]}")
        return {"batch_id": j["id"], "n_requests": len(lines), "input_file_id": file_id,
                "api_mode": self.api_mode}

    TERMINAL = ("completed", "failed", "expired", "cancelled")

    def poll_batch(self, batch_id: str, max_polls: int | None = None) -> dict:
        n = 0
        last = None
        while True:
            j = self._get(f"{self.base}/batches/{batch_id}", "batch retrieve").json()
            line = f"status={j.get('status')} {j.get('request_counts') or {}}"
            if line != last:
                print(f"    [{time.strftime('%H:%M:%S')}] {line}")
                last = line
            if j.get("status") in self.TERMINAL:
                return j
            n += 1
            if max_polls is not None and n >= max_polls:
                return j
            self._sleep(self.poll_secs)

    @classmethod
    def batch_done(cls, status: dict) -> bool:
        return status.get("status") in cls.TERMINAL

    def batch_problem(self, status: dict) -> str | None:
        st = status.get("status")
        if st == "completed":
            return None
        errs = (status.get("errors") or {}).get("data") or []
        detail = "; ".join(f"{e.get('code') or ''} {e.get('message') or ''}".strip()
                           + (f" (line {e['line']})" if e.get("line") is not None else "")
                           for e in errs[:5])
        return f"batch {st}" + (f": {detail}" if detail else " (no error detail returned)")

    def iter_batch_results(self, status: dict) -> Iterator[Completion]:
        seen: set = set()
        for key in ("output_file_id", "error_file_id"):
            fid = status.get(key)
            if not fid:
                continue
            for c in self._iter_jsonl(f"{self.base}/files/{fid}/content", f"batch {key}",
                                      self.parse_batch_line):
                if c.custom_id in seen:
                    continue
                seen.add(c.custom_id)
                yield c


def accumulate_sse(lines) -> dict:
    """Fold a Messages API event stream (``data: {...}`` lines) into the final
    message dict -- the shape :meth:`AnthropicProvider.parse_message` reads."""
    msg: dict = {"content": [], "usage": {}}
    blocks: dict[int, dict] = {}
    for line in lines:
        line = line.strip() if isinstance(line, str) else line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        ev = json.loads(data)
        t = ev.get("type")
        if t == "message_start":
            m = ev.get("message") or {}
            msg.update({k: v for k, v in m.items() if k != "content"})
            msg["usage"] = dict(m.get("usage") or {})
        elif t == "content_block_start":
            blocks[ev["index"]] = dict(ev.get("content_block") or {})
        elif t == "content_block_delta":
            b = blocks.setdefault(ev["index"], {})
            d = ev.get("delta") or {}
            if d.get("type") == "text_delta":
                b["text"] = b.get("text", "") + d.get("text", "")
            elif d.get("type") == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
        elif t == "message_delta":
            d = ev.get("delta") or {}
            if "stop_reason" in d:
                msg["stop_reason"] = d["stop_reason"]
            msg["usage"].update({k: v for k, v in (ev.get("usage") or {}).items() if v is not None})
        elif t == "error":
            err = ev.get("error") or {}
            raise ProviderError(f"stream error: {err.get('type')}: {err.get('message')}")
    msg["content"] = [blocks[i] for i in sorted(blocks)]
    return msg


def make_provider(provider: str | None, model: str, **kw) -> Provider:
    """Factory. ``provider`` None -> inferred from the model id (``claude-*`` ->
    anthropic, ``gpt-*`` / ``o*`` -> openai)."""
    prov = provider or infer_provider(model)
    if prov is None:
        raise ValueError(f"cannot infer the provider of model {model!r}; pass --provider")
    if prov == "anthropic":
        kw.pop("api_mode", None)
        return AnthropicProvider(model=model, **kw)
    if prov == "openai":
        return OpenAIProvider(model=model, **kw)
    raise ValueError(f"unknown provider {prov!r} (anthropic | openai)")
