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

**Nothing a provider returns is dropped.** Every adapter hands each response
body to ``raw_sink`` (the runner's ``raw_responses.jsonl``) *before* extracting
anything from it, and a finished batch's output is downloaded to a file in the
run directory before a line of it is parsed. Extraction (:meth:`Provider.extract`)
never raises; a reply that arrived but could not be read -- an unexpected
response shape -- comes back flagged ``unparsed`` and is not re-sent.

**No credential is written anywhere.** ``describe()`` records header names
only and a redacted base URL; :meth:`Provider.scrub` removes the key and the
value of every credential-like header from anything bound for disk or a log.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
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
    """``raw_id`` / ``http_status`` are set when the provider did respond (the
    response body is in the raw archive under that id)."""
    raw_id: str | None = None
    http_status: int | None = None


# Prefix of ``Completion.error`` for a reply that arrived but could not be read.
UNPARSED = "answered but unparsed"
NO_TEXT = "succeeded but no text content"
REDACTED = "[REDACTED]"
_CREDENTIAL_NAME = re.compile(r"key|token|secret|auth|passw|credential|cookie|signature", re.I)
# Shorter values are never treated as secrets: replacing a 2-character string
# everywhere would corrupt the archived payloads.
MIN_SECRET_LEN = 8


def looks_like_credential(name: str) -> bool:
    """True for a header / query-parameter name that carries a credential
    (``authorization``, ``x-api-key``, ``x-portkey-api-key``, anything with
    key / token / secret / auth in it). The gateway name "portkey" itself does
    not count as "key": ``x-portkey-provider: anthropic`` is not a credential,
    and scrubbing its value would eat that word out of every archived payload."""
    return bool(_CREDENTIAL_NAME.search(re.sub(r"portkey", "", name or "", flags=re.I)))


def redact_url(url: str | None) -> str | None:
    """``url`` without userinfo and with every query value replaced: what is
    safe to record of a base URL."""
    if not url:
        return url
    from urllib.parse import parse_qsl, urlsplit, urlunsplit
    try:
        p = urlsplit(url)
    except ValueError:
        return REDACTED
    netloc = p.netloc
    if "@" in netloc:
        netloc = f"{REDACTED}@{netloc.rsplit('@', 1)[1]}"
    query = "&".join(f"{k}={REDACTED}" for k, _v in parse_qsl(p.query, keep_blank_values=True))
    return urlunsplit((p.scheme, netloc, p.path, query, ""))


def batch_file_name(kind: str, batch_id: str) -> str:
    """``batch_output__<id>.jsonl`` / ``batch_errors__<id>.jsonl``."""
    return f"batch_{kind}__{re.sub(r'[^0-9A-Za-z_.-]', '_', str(batch_id))}.jsonl"


def _body_of(r):
    """A response body as received: parsed JSON, else its text."""
    try:
        return r.json()
    except ValueError:
        return r.text


def _to_plain(msg):
    """An SDK message object as plain JSON data."""
    for attr in ("to_dict", "model_dump"):
        f = getattr(msg, attr, None)
        if callable(f):
            try:
                return f()
            except Exception:  # noqa: BLE001 - try the next spelling
                continue
    return msg if isinstance(msg, (dict, list, str, int, float, bool, type(None))) else repr(msg)


def _parts_text(content, text_types=("text", "output_text")) -> tuple[str | None, bool, list[str]]:
    """``(text, refused, unread)`` of an OpenAI-style content value: a string,
    or a list of typed parts. ``unread`` names what the parser cannot read."""
    if content is None or content == "":
        return None, False, []
    if isinstance(content, str):
        return content, False, []
    if not isinstance(content, list):
        return None, False, [f"content of type {type(content).__name__}"]
    texts, refused, unread = [], False, []
    for part in content:
        t = part.get("type") if isinstance(part, dict) else None
        if t in text_types and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif t == "refusal":
            refused = True
        else:
            unread.append(f"content part {t!r}" if isinstance(part, dict)
                          else f"content part of type {type(part).__name__}")
    return "".join(texts) or None, refused, unread


def _error_text(err) -> str:
    return str(err.get("message", err)) if isinstance(err, dict) else str(err)


def _usage_dict(body) -> dict:
    u = body.get("usage") if isinstance(body, dict) else None
    return u if isinstance(u, dict) else {}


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
    # The provider answered (HTTP 200 / a batch result) but no text could be
    # extracted from a payload that is not recognizably empty: never re-sent
    # automatically; re-extracted from the raw archive by `llm reparse`.
    unparsed: bool = False
    raw_id: str | None = None        # the raw-archive record this was read from
    http_status: int | None = None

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
        # Callable ``(custom_id, raw, **fields) -> raw_id``: the runner's raw
        # archive. Called with every response body BEFORE it is parsed.
        self.raw_sink = None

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

    # -- secrets ---------------------------------------------------------------
    def secrets(self) -> list[str]:
        """Every credential value this provider sends: the API key, the value
        of each credential-like header (and the token of a ``Bearer <token>``
        value), the password and query values of the base URL. Longest first."""
        out = [self.api_key or os.environ.get(self.key_env, "")]
        for name, value in self.extra_headers.items():
            if looks_like_credential(name) and isinstance(value, str):
                out.append(value)
                out += value.split()[1:]
        if self.base_url:
            from urllib.parse import parse_qsl, urlsplit
            try:
                p = urlsplit(self.base_url)
                out.append(p.password or "")
                out += [v for _k, v in parse_qsl(p.query)]
            except ValueError:
                pass
        return sorted({s for s in out if s and len(s) >= MIN_SECRET_LEN}, key=len, reverse=True)

    def _secret_forms(self) -> list[str]:
        forms: list[str] = []
        for s in self.secrets():
            for f in (s, json.dumps(s)[1:-1], json.dumps(s, ensure_ascii=False)[1:-1]):
                if f not in forms:
                    forms.append(f)
        return forms

    def scrub(self, text: str) -> str:
        """``text`` with every secret (verbatim or JSON-escaped) replaced by
        ``[REDACTED]``. Applied to everything written to disk or printed."""
        for f in self._secret_forms():
            if f in text:
                text = text.replace(f, REDACTED)
        return text

    def _scrub_bytes(self, data: bytes) -> bytes:
        for f in self._secret_forms():
            b = f.encode("utf-8")
            if b in data:
                data = data.replace(b, REDACTED.encode("ascii"))
        return data

    def _http_error(self, what: str, r, raw_id: str | None = None) -> ProviderError:
        e = ProviderError(self.scrub(f"{what} failed: HTTP {r.status_code} -- {r.text[:500]}"))
        e.http_status, e.raw_id = r.status_code, raw_id
        return e

    # -- raw payloads ------------------------------------------------------------
    def _keep_raw(self, custom_id, raw, **fields) -> str | None:
        """Hand one response body to the raw archive (when a run attached
        one) and return its ``raw_id``. Always called before parsing."""
        if self.raw_sink is None:
            return None
        return self.raw_sink(custom_id, raw, **fields)

    def parse_payload(self, custom_id, raw) -> Completion:  # pragma: no cover - overridden
        """One sync response body -> Completion."""
        raise NotImplementedError

    def parse_batch_line(self, obj: dict) -> Completion:  # pragma: no cover - overridden
        raise NotImplementedError

    @staticmethod
    def batch_line_status(obj) -> int | None:
        """The HTTP status a batch result line records, if it records one."""
        return None

    @staticmethod
    def batch_line_id(obj) -> str | None:
        """The ``custom_id`` of one parsed line of a batch result file (None
        when the line does not name one: the runner then refuses to mark the
        batch collected rather than guess)."""
        cid = obj.get("custom_id") if isinstance(obj, dict) else None
        return cid if isinstance(cid, str) else None

    def extract(self, custom_id, raw, *, batch: bool = False, http_status: int | None = None,
                raw_id: str | None = None) -> Completion:
        """Parse one payload that is ALREADY in the raw archive. Never raises:
        a parser exception -- an unexpected shape -- yields an ``unparsed``
        completion, which the runner records as answered and never re-sends."""
        if batch and custom_id is None:
            custom_id = self.batch_line_id(raw)
        if not batch and (raw is None or raw == "" or raw == {}):
            c = Completion(custom_id, error="empty response body")
        else:
            try:
                c = self.parse_batch_line(raw) if batch else self.parse_payload(custom_id, raw)
            except Exception as e:  # noqa: BLE001 - the raw payload is on disk; flag, do not lose
                c = Completion(custom_id, unparsed=True,
                               error=f"{UNPARSED}: parser raised {type(e).__name__}: {e}")
        if c.custom_id is None:
            c.custom_id = custom_id
        if c.http_status is None:
            c.http_status = http_status
        c.raw_id = raw_id
        return c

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
                raise self._http_error(label, r)
            return r

    def _download(self, url: str, label: str, dest: Path) -> Path:
        """Stream ``url`` to ``dest`` verbatim: written to ``<dest>.part``,
        flushed and fsynced, then renamed -- so ``dest`` exists only complete.
        Transient failures are retried like :meth:`_get`. (The bytes are
        untouched unless they contain one of this provider's own secrets.)"""
        from . import archive as _archive
        httpx = _httpx()
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        if part.exists():               # a download a killed process left behind: keep it
            _archive.move_aside(part, time.strftime("%Y%m%d-%H%M%S"))
        while True:
            try:
                with self.http.stream("GET", url, headers=self.headers()) as r:
                    if r.status_code in RETRY_STATUSES:
                        r.read()
                        print(f"    {label}: HTTP {r.status_code}; retrying in {self.poll_secs:.0f}s")
                        self._sleep(self.poll_secs)
                        continue
                    if r.status_code != 200:
                        r.read()
                        raise self._http_error(label, r)
                    with part.open("wb") as fh:
                        tail = b""
                        for chunk in r.iter_bytes():
                            head, nl, tail = (tail + chunk).rpartition(b"\n")
                            fh.write(self._scrub_bytes(head + nl))
                        fh.write(self._scrub_bytes(tail))
                        _archive.fsync_file(fh)
            except httpx.HTTPError as e:
                print(f"    {label}: transient {type(e).__name__}; retrying in {self.poll_secs:.0f}s")
                self._sleep(self.poll_secs)
                continue
            os.replace(part, dest)
            return dest

    def batch_output_sources(self, batch_id: str, status: dict) -> list[tuple[str, str]]:
        """``[(file name, url)]`` of a finished batch's result files."""
        return []

    def download_batch_outputs(self, batch_id: str, status: dict, run_dir) -> list[str]:
        """Save every result file of a finished batch into ``run_dir``,
        verbatim, BEFORE anything is parsed; returns the file names. A file
        that is already there is not downloaded again."""
        names = []
        for name, url in self.batch_output_sources(batch_id, status):
            dest = Path(run_dir) / name
            if not dest.exists():
                self._download(url, f"batch file {name}", dest)
            names.append(name)
        return names

    def _iter_jsonl(self, url: str, label: str) -> Iterator[Completion]:
        r = self._get(url, label)
        # Split on "\n" only: JSON strings may carry U+2028 and friends verbatim.
        for line in r.content.split(b"\n"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                print(f"    WARN: non-JSON result line skipped: {line[:120]!r}")
                continue
            yield self.extract(None, obj, batch=True)

    def iter_batch_results(self, status: dict) -> Iterator[Completion]:
        """The results of a finished batch, parsed in memory (first result per
        ``custom_id``). The runner does NOT use this: it saves the output to
        disk first (:meth:`download_batch_outputs`) and parses the saved file."""
        seen: set = set()
        for name, url in self.batch_output_sources(status["id"], status):
            for c in self._iter_jsonl(url, f"batch file {name}"):
                if c.custom_id in seen:
                    continue
                seen.add(c.custom_id)
                yield c

    def describe(self) -> dict:
        """What ``run_meta.json`` records. Header NAMES only, never values;
        the base URL without userinfo or query values; never the key."""
        return {"provider": self.name, "model": self.model, "effort": self.effort,
                "max_tokens": self.max_tokens,
                "base_url": redact_url(self.base_url or self.default_base),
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

    # Content block types parse_message reads. A reply with no text whose
    # blocks are all of these is empty; any other block is output the parser
    # cannot read, and the reply is flagged ``unparsed`` (never re-sent).
    KNOWN_BLOCKS = ("text", "thinking", "redacted_thinking")
    # Batch result types that mean "no answer" (re-sent by the next run).
    BATCH_FAILURES = ("errored", "canceled", "expired")

    @classmethod
    def _unread(cls, msg: dict) -> str | None:
        """Why a message WITHOUT text is not recognizably empty: what in it the
        parser could not read. None when it is empty (or an error envelope)."""
        content = msg.get("content")
        if not isinstance(content, list):
            if content is None and (msg.get("type") == "error" or msg.get("error")):
                return None
            return (f"'content' is {type(content).__name__}, not a list of blocks "
                    f"(keys: {sorted(map(str, msg))})")
        odd = []
        for b in content:
            if not isinstance(b, dict):
                odd.append(f"block of type {type(b).__name__}")
            elif b.get("type") not in cls.KNOWN_BLOCKS or b.get("_unhandled_deltas"):
                odd.append(f"block {b.get('type')!r}")
            elif b.get("type") == "text" and b.get("text") and not isinstance(b["text"], str):
                odd.append("text block whose text is not a string")
        if msg.get("_unhandled_events"):
            odd.append(f"stream events {msg['_unhandled_events']}")
        return ("content the parser does not read: " + ", ".join(sorted(set(odd)))) if odd else None

    @classmethod
    def parse_message(cls, custom_id, msg: dict) -> Completion:
        if not isinstance(msg, dict):
            raise TypeError(f"message is {type(msg).__name__}, not an object")
        content = msg.get("content")
        blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
        text_parts = [b["text"] for b in blocks if b.get("type") == "text"
                      and isinstance(b.get("text"), str) and b["text"]]
        think = [b["thinking"] for b in blocks if b.get("type") == "thinking"
                 and isinstance(b.get("thinking"), str) and b["thinking"]]
        u = _usage_dict(msg)
        usage = {k: (u.get(k) or 0) for k in ("input_tokens", "output_tokens",
                                              "cache_creation_input_tokens",
                                              "cache_read_input_tokens")}
        stop = msg.get("stop_reason")
        text = "".join(text_parts) or None
        err, unparsed = None, False
        if text is None:
            why = None if stop == "refusal" else cls._unread(msg)
            if stop == "refusal":
                err = "refusal"
            elif why:
                err, unparsed = f"{UNPARSED}: {why}", True
            elif msg.get("type") == "error" or (content is None and msg.get("error")):
                err = f"error: {_error_text(msg.get('error'))}"
            else:
                err = NO_TEXT
        return Completion(custom_id, text, "\n".join(think) or None, usage, err, stop,
                          unparsed=unparsed)

    def parse_payload(self, custom_id, raw) -> Completion:
        return self.parse_message(custom_id, raw)

    @classmethod
    def parse_batch_line(cls, obj: dict) -> Completion:
        """One line of the Message Batches results JSONL."""
        cid = obj.get("custom_id")
        result = obj.get("result")
        result = result if isinstance(result, dict) else {}
        rtype = result.get("type")
        if rtype == "succeeded":
            return cls.parse_message(cid, result.get("message") or {})
        if rtype not in cls.BATCH_FAILURES:
            # Not a result type this parser knows: the line may well carry an
            # answer in a shape it cannot read. Keep, flag, do not re-send.
            return Completion(cid, unparsed=True,
                              error=f"{UNPARSED}: batch result type {rtype!r} "
                                    f"(keys: {sorted(map(str, obj))})")
        err = result.get("error") or {}
        if isinstance(err, dict) and "error" in err and isinstance(err["error"], dict):
            err = err["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        return Completion(cid, error=f"{rtype}: {msg}" if err else rtype)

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
        stream = None
        try:
            with self._sdk().messages.stream(**p, extra_body=extra) as stream:
                msg = stream.get_final_message()
        except Exception as e:
            # Keep whatever the provider did return: the error body, and the
            # part of the message that had arrived when the stream broke.
            partial = None
            try:
                partial = _to_plain(stream.current_message_snapshot)
            except Exception:  # noqa: BLE001 - nothing had arrived
                pass
            status, body = getattr(e, "status_code", None), getattr(e, "body", None)
            if self.raw_sink is not None and (status is not None or body is not None
                                              or partial is not None):
                fields = {"partial_message": partial} if partial is not None else {}
                e.raw_id = self._keep_raw(custom_id, body, http_status=status, outcome="failed",
                                          via="sdk", error=f"{type(e).__name__}: {e}", **fields)
            raise
        raw = _to_plain(msg)
        raw_id = self._keep_raw(custom_id, raw, http_status=200, via="sdk")
        return self.extract(custom_id, raw, http_status=200, raw_id=raw_id)

    def _complete_http(self, system: str, user: str, custom_id: str | None) -> Completion:
        httpx = _httpx()
        body = {**self.request_params(system, user), "stream": True}
        delay = 5.0
        for attempt in range(4):
            lines: list[str] = []
            try:
                with self.http.stream("POST", f"{self.base}/v1/messages", headers=self.headers(),
                                      json=body, timeout=SYNC_TIMEOUT_S) as r:
                    if r.status_code in RETRY_STATUSES and attempt < 3:
                        r.read()
                        self._keep_raw(custom_id, _body_of(r), http_status=r.status_code,
                                       outcome="retried", via="http", attempt=attempt + 1)
                        self._sleep(delay)
                        delay *= 2
                        continue
                    if r.status_code != 200:
                        r.read()
                        raw_id = self._keep_raw(custom_id, _body_of(r), http_status=r.status_code,
                                                outcome="failed", via="http", attempt=attempt + 1)
                        raise self._http_error("messages", r, raw_id)
                    try:
                        for line in iter_sse_lines(r.iter_bytes()):
                            lines.append(line)
                    except httpx.HTTPError as e:
                        # The stream broke: keep the part that did arrive.
                        self._keep_raw(custom_id, None, http_status=200, outcome="failed",
                                       via="http-sse", attempt=attempt + 1, sse=lines,
                                       error=f"stream interrupted: {type(e).__name__}: {e}")
                        raise
                return self._finish_stream(custom_id, lines, attempt + 1)
            except httpx.HTTPError:
                if attempt == 3:
                    raise
                self._sleep(delay)
                delay *= 2
        raise ProviderError("unreachable")

    def _finish_stream(self, custom_id, lines: list[str], attempt: int) -> Completion:
        """Archive a fully received event stream (the lines AND the message
        accumulated from them), then extract. An accumulator failure cannot
        lose the stream: it is on disk before anything is read from it."""
        msg, failure = None, None
        try:
            msg = accumulate_sse(lines)
        except Exception as e:  # noqa: BLE001 - archived below, then classified
            failure = e
        fields = {"error": f"{type(failure).__name__}: {failure}"} if failure else {}
        stream_error = isinstance(failure, ProviderError)      # an `error` event: no answer
        raw_id = self._keep_raw(custom_id, msg, http_status=200, via="http-sse", attempt=attempt,
                                sse=lines, outcome="failed" if stream_error else "final", **fields)
        if stream_error:
            failure.raw_id, failure.http_status = raw_id, 200
            raise failure
        if failure is not None:
            return Completion(custom_id, unparsed=True, raw_id=raw_id, http_status=200,
                              error=f"{UNPARSED}: could not read the event stream: "
                                    f"{type(failure).__name__}: {failure}")
        return self.extract(custom_id, msg, http_status=200, raw_id=raw_id)

    # -- batch ----------------------------------------------------------------
    def submit_batch(self, items: Iterable[tuple[str, str, str]]) -> dict:
        reqs = [{"custom_id": cid, "params": self.request_params(s, u)} for cid, s, u in items]
        if not reqs:
            raise ValueError("submit_batch called with zero requests")
        r = self.http.post(f"{self.base}/v1/messages/batches", headers=self.headers(),
                           json={"requests": reqs})
        if r.status_code != 200:
            raise self._http_error("batch create", r)
        j = r.json()
        if not j.get("id"):
            raise ProviderError(self.scrub(f"batch create returned no id: {r.text[:500]}"))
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

    def batch_output_sources(self, batch_id: str, status: dict) -> list[tuple[str, str]]:
        own = f"{self.base}/v1/messages/batches/{batch_id}/results"
        # Through a gateway, the server's results_url points past it (straight
        # at the provider); always fetch through the configured base.
        url = own if self.base_url else (status.get("results_url") or own)
        return [(batch_file_name("output", batch_id), url)]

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

    # Keys of a chat message that are not answer output. A reply with no text
    # and any OTHER non-empty key (tool_calls, audio, something new) carries
    # output the parser cannot read, and is flagged ``unparsed``.
    CHAT_MESSAGE_KEYS = ("role", "content", "refusal", "reasoning_content", "reasoning")

    def parse_body(self, custom_id, body: dict) -> Completion:
        """One response body. The wire shape is read off the body itself
        (``choices`` -> chat, ``output`` -> responses), falling back to
        ``api_mode``, so a gateway answering in the other shape still parses."""
        if not isinstance(body, dict):
            raise TypeError(f"body is {type(body).__name__}, not an object")
        shape = "chat" if "choices" in body else "responses" if "output" in body else self.api_mode
        return (self._parse_responses if shape == "responses" else self._parse_chat)(custom_id, body)

    def parse_payload(self, custom_id, raw) -> Completion:
        return self.parse_body(custom_id, raw)

    def _no_text(self, custom_id, body, usage, stop, thinking, *, refused: bool,
                 unread: list[str], shape_ok: bool, note: str = "") -> Completion:
        """The completion for a body without text: a refusal, an error
        envelope, a recognizably empty reply (re-sent) -- or ``unparsed``."""
        if refused:
            return Completion(custom_id, None, thinking, usage, "refusal", "refusal")
        if unread:
            return Completion(custom_id, None, thinking, usage, unparsed=True, stop_reason=stop,
                              error=f"{UNPARSED}: output the parser does not read: "
                                    + ", ".join(sorted(set(unread))))
        if body.get("error"):
            return Completion(custom_id, None, thinking, usage,
                              f"error: {_error_text(body['error'])}", stop)
        if not shape_ok:
            return Completion(custom_id, None, thinking, usage, unparsed=True, stop_reason=stop,
                              error=f"{UNPARSED}: unexpected body shape "
                                    f"(keys: {sorted(map(str, body))})")
        return Completion(custom_id, None, thinking, usage, NO_TEXT + note, stop)

    def _parse_responses(self, custom_id, body: dict) -> Completion:
        output = body.get("output")
        text_parts, think, unread, refused = [], [], [], False
        for item in output if isinstance(output, list) else []:
            t = item.get("type") if isinstance(item, dict) else None
            if t == "message":
                text, r, odd = _parts_text(item.get("content"))
                text_parts += [text] if text else []
                refused |= r
                unread += odd
            elif t == "reasoning":
                think += [b["text"] for b in item.get("summary") or []
                          if isinstance(b, dict) and b.get("type") == "summary_text"
                          and isinstance(b.get("text"), str) and b["text"]]
            else:
                unread.append(f"output item {t!r}")
        usage = self._usage_responses(_usage_dict(body))
        stop = (body.get("incomplete_details") or {}).get("reason") or body.get("status")
        text = "".join(text_parts) or None
        thinking = "\n".join(think) or None
        if text:
            return Completion(custom_id, text, thinking, usage, None, stop)
        return self._no_text(custom_id, body, usage, stop, thinking, refused=refused,
                             unread=unread, shape_ok=isinstance(output, list), note=f" ({stop})")

    def _parse_chat(self, custom_id, body: dict) -> Completion:
        choices = body.get("choices")
        usage = self._usage_chat(_usage_dict(body))
        choice = choices[0] if isinstance(choices, list) and choices else None
        if not isinstance(choice, dict):
            # `choices: []` is a recognizably empty reply; anything else is not
            # a chat completion at all.
            return self._no_text(custom_id, body, usage, None, None, refused=False,
                                 unread=[], shape_ok=choices == [])
        message = choice.get("message")
        stop = choice.get("finish_reason")
        if not isinstance(message, dict):
            return self._no_text(custom_id, body, usage, stop, None, refused=False,
                                 unread=["a choice without a message object"], shape_ok=True)
        text, refused, unread = _parts_text(message.get("content"))
        thinking = message.get("reasoning_content") or message.get("reasoning") or None
        if text:
            return Completion(custom_id, text, thinking, usage, None, stop)
        unread += [f"message.{k}" for k, v in message.items()
                   if v and k not in self.CHAT_MESSAGE_KEYS]
        return self._no_text(custom_id, body, usage, stop, thinking,
                             refused=refused or bool(message.get("refusal")),
                             unread=unread, shape_ok=True)

    @staticmethod
    def batch_line_status(obj) -> int | None:
        resp = obj.get("response") if isinstance(obj, dict) else None
        code = resp.get("status_code") if isinstance(resp, dict) else None
        return code if isinstance(code, int) else None

    def parse_batch_line(self, obj: dict) -> Completion:
        cid = obj.get("custom_id")
        err = obj.get("error")
        if err:
            return Completion(cid, error=f"error: {_error_text(err)}")
        resp = obj.get("response")
        status = self.batch_line_status(obj)
        if status is None:
            # Neither an error nor a response with a status: not a batch line
            # this parser knows. It may carry an answer; keep, flag, do not re-send.
            return Completion(cid, unparsed=True,
                              error=f"{UNPARSED}: batch line without response.status_code "
                                    f"(keys: {sorted(map(str, obj))})")
        body = resp.get("body")
        if status != 200:
            e = body.get("error") if isinstance(body, dict) else None
            msg = e.get("message", "") if isinstance(e, dict) else (e or "")
            return Completion(cid, error=f"HTTP {status}: {msg}", http_status=status)
        c = self.parse_body(cid, body if body is not None else {})
        c.http_status = status
        return c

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
            # On disk first, whatever the status and whatever the shape.
            raw = _body_of(r)
            retry = r.status_code in RETRY_STATUSES and attempt < 3
            raw_id = self._keep_raw(
                custom_id, raw, http_status=r.status_code, attempt=attempt + 1,
                outcome="retried" if retry else "final" if r.status_code == 200 else "failed")
            if retry:
                self._sleep(delay)
                delay *= 2
                continue
            if r.status_code != 200:
                raise self._http_error(f"openai {path}", r, raw_id)
            return self.extract(custom_id, raw, http_status=200, raw_id=raw_id)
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
            raise self._http_error("file upload", r)
        file_id = r.json().get("id")
        r = self.http.post(f"{self.base}/batches", headers=self.headers(),
                           json={"input_file_id": file_id, "endpoint": self.endpoint,
                                 "completion_window": "24h"})
        if r.status_code != 200:
            raise self._http_error("batch create", r)
        j = r.json()
        if not j.get("id"):
            raise ProviderError(self.scrub(f"batch create returned no id: {r.text[:500]}"))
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

    def batch_output_sources(self, batch_id: str, status: dict) -> list[tuple[str, str]]:
        """The output file, then the error file (requests that failed)."""
        return [(batch_file_name(kind, batch_id), f"{self.base}/files/{status[key]}/content")
                for kind, key in (("output", "output_file_id"), ("errors", "error_file_id"))
                if status.get(key)]


def iter_sse_lines(chunks) -> Iterator[str]:
    """The lines of an event stream from its byte chunks, split on LF / CRLF
    only. (``httpx``'s ``iter_lines`` also splits on U+2028, U+0085 and other
    characters a JSON string may carry verbatim, which would cut a ``data:``
    line in two.)"""
    tail = b""
    for chunk in chunks:
        *lines, tail = (tail + chunk).split(b"\n")
        for line in lines:
            yield line.rstrip(b"\r").decode("utf-8", "replace")
    if tail:
        yield tail.rstrip(b"\r").decode("utf-8", "replace")


# Event types of the Messages API stream that accumulate_sse understands.
KNOWN_SSE_EVENTS = ("message_start", "content_block_start", "content_block_delta",
              "content_block_stop", "message_delta", "message_stop", "ping", "error")


def accumulate_sse(lines) -> dict:
    """Fold a Messages API event stream (``data: {...}`` lines) into the final
    message dict -- the shape :meth:`AnthropicProvider.parse_message` reads.

    Nothing is dropped silently: a delta of a kind this function does not
    know is kept on its block under ``_unhandled_deltas``, an unknown event
    type is listed under ``_unhandled_events``, and ``parse_message`` then
    refuses to call a text-less message "empty"."""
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
            elif d.get("type") == "signature_delta":
                b["signature"] = b.get("signature", "") + d.get("signature", "")
            else:
                b.setdefault("_unhandled_deltas", []).append(d)
        elif t == "message_delta":
            d = ev.get("delta") or {}
            if "stop_reason" in d:
                msg["stop_reason"] = d["stop_reason"]
            msg["usage"].update({k: v for k, v in (ev.get("usage") or {}).items() if v is not None})
        elif t == "error":
            err = ev.get("error") or {}
            raise ProviderError(f"stream error: {err.get('type')}: {err.get('message')}")
        elif t not in KNOWN_SSE_EVENTS:
            msg.setdefault("_unhandled_events", [])
            if str(t) not in msg["_unhandled_events"]:
                msg["_unhandled_events"].append(str(t))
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
