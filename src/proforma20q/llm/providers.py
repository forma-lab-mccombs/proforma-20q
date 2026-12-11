"""Provider adapters: Anthropic and OpenAI, sync and native batch, own API key.

Each adapter builds the request body for one origin, sends it synchronously or
as part of a native batch, and normalizes every result to a
:class:`Completion` (text, reasoning summary, usage, stop reason, error).

* **Anthropic** -- ``ANTHROPIC_API_KEY``. Sync calls are streamed
  (``POST /v1/messages`` with ``stream: true``) over plain ``httpx``, with or
  without a key: one code path, and the event stream is archived as received.
  Batches use the native Message Batches API (``POST /v1/messages/batches``,
  poll, stream ``results_url``) over ``httpx``.
* **OpenAI** -- ``OPENAI_API_KEY``. Sync ``/v1/chat/completions`` (or
  ``/v1/responses`` with ``api_mode='responses'``, which requests a reasoning
  summary; the provider or a gateway may return none) and the native Batch API
  (upload JSONL to ``/v1/files``, create ``/v1/batches``, poll, download the
  output and error files).

``base_url`` (and ``extra_headers``) point either adapter at a gateway such as
Portkey; no gateway is required. Anthropic's base URL is the root WITHOUT
``/v1``; OpenAI's INCLUDES it. The ``anthropic`` SDK is never constructed to
send a request (only to read the API version it would send), so it cannot
resolve or send an ambient credential.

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

**No credential is written anywhere, and none needs to be on the command
line.** A gateway credential is passed as ``header_env={'x-portkey-api-key':
'PORTKEY_API_KEY'}`` (``--header-env``): the header's value is read from that
environment variable when the provider is built -- before anything is written,
dry runs included -- and a variable that is unset refuses the run. Errors
never repeat what was typed after the ``=`` (it may be the credential itself).
``describe()`` records header names only (and the variable's name) and a
redacted base URL; :meth:`Provider.scrub` removes the key, the value of every
header (except a few that are never secret, see ``NON_SECRET_HEADERS``), URL
userinfo and credential-named query values from anything bound for disk or a
log -- and nothing else, so saved provider output stays byte-for-byte.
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
# A batch poll / result download that keeps failing is retried this many times
# (every poll_secs: ~15 minutes at the default 60 s), then the run stops with
# an error -- the batch stays recorded as uncollected and a rerun resumes it.
MAX_FETCH_ATTEMPTS = 15
BATCH_ROUTES = ("auto", "native", "portkey")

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
    response body is in the raw archive under that id).

    ``batch_maybe_created`` is set by ``submit_batch``: False only when the
    provider certainly did NOT accept a batch (nothing was sent, or a definite
    client rejection); True when it may have. ``submit_info`` carries what is
    known of a submission that failed half-way (e.g. OpenAI's input file id)."""
    raw_id: str | None = None
    http_status: int | None = None
    batch_maybe_created: bool | None = None
    submit_info: dict | None = None


def definite_rejection(status: int | None) -> bool:
    """A 4xx that means "not accepted" -- not 408 (timeout), 409 (conflict),
    425 (too early) or 429 (rate limit), after which the request may still
    have been, or be, processed."""
    return isinstance(status, int) and 400 <= status < 500 and status not in (408, 409, 425, 429)


def _submit_failure(message: str, maybe_created: bool, info: dict | None = None) -> ProviderError:
    e = ProviderError(message)
    e.batch_maybe_created = maybe_created
    e.submit_info = info
    return e


# Prefix of ``Completion.error`` for a reply that arrived but could not be read.
UNPARSED = "answered but unparsed"
NO_TEXT = "succeeded but no text content"
# Errors of sync streams that are recorded as failed calls (re-sent by the
# next run, never within the same run).
STREAM_INTERRUPTED = "stream interrupted after output began"
STREAM_INCOMPLETE = "incomplete stream"
REDACTED = "[REDACTED]"
_CREDENTIAL_NAME = re.compile(r"key|token|secret|auth|passw|credential|cookie|signature", re.I)
# Query parameters of a base URL whose NAME says they carry a credential. Only
# their values are secrets: e.g. ``api-version=2024-10-21`` is left alone.
_CREDENTIAL_QUERY = re.compile(r"key|token|secret|sig|passw|auth|credential", re.I)
# Header names whose value is never a credential. Every other --header value
# is treated as a secret (when unsure: secret); every --header-env value is a
# secret whatever its header is called.
NON_SECRET_HEADERS = frozenset({"x-portkey-provider", "content-type", "accept",
                                "anthropic-version", "anthropic-beta"})
# Shorter values are never treated as secrets: replacing a 2-character string
# everywhere would corrupt the archived payloads.
MIN_SECRET_LEN = 8
_TOKEN_KEYS = ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens")


def _find_usage(obj, depth: int = 0):
    """The first ``usage`` object (one with a token count) anywhere in a
    payload, breadth-limited. Never raises."""
    if depth > 6:
        return None
    if isinstance(obj, dict):
        u = obj.get("usage")
        if isinstance(u, dict) and any(isinstance(u.get(k), (int, float)) and not isinstance(u.get(k), bool)
                                       for k in _TOKEN_KEYS):
            return u
        values = list(obj.values())
    elif isinstance(obj, list):
        values = obj[:50]
    else:
        return None
    for v in values:
        if isinstance(v, (dict, list)):
            found = _find_usage(v, depth + 1)
            if found is not None:
                return found
    return None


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


def _with_reasoning(usage: dict, details) -> dict:
    """``usage`` plus ``reasoning_tokens`` when the provider reported them.

    Informational only: reasoning tokens are PART OF ``output_tokens`` (billed
    as output), so nothing prices this key. The complete usage object, with
    every other detail, is in ``raw_responses.jsonl``."""
    n = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if isinstance(n, int) and not isinstance(n, bool):
        usage["reasoning_tokens"] = n
    return usage


def _httpx():
    try:
        import httpx
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ProviderError("the LLM track needs httpx: pip install -e '.[llm]' (run from the "
                            "repository root)") from e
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
    # The provider answered with a well-formed reply that holds no answer text
    # (e.g. the whole output budget went to reasoning): paid for, so it is
    # recorded as answered and NOT re-sent unless the run asks (--retry-empty).
    no_text: bool = False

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
            # Never echo the argument: it may be a credential typed as 'name=value'.
            raise ValueError("--header expects 'Name: value'; got an argument without a ':' "
                             "(for a credential use --header-env 'Name=ENV_VAR')")
        k, v = h.split(":", 1)
        out[k.strip()] = v.strip()
    return out


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
HEADER_ENV_USAGE = ("--header-env expects 'Header-Name=ENV_VAR': the NAME of an environment "
                    "variable that holds the header's value, never the value itself")
_NOT_ECHOED = "(what was typed is not repeated here: it may be a credential)"
_PLAUSIBLE_HEADER = re.compile(r"(?=.*[A-Za-z])[A-Za-z0-9-]{1,40}\Z")


def plausible_header_name(name: str) -> bool:
    """A conservative test for "this is a header name, safe to print": letters,
    digits and hyphens only, at least one letter, at most 40 characters, and
    not a long hyphen-less token (which is what an API key looks like)."""
    name = str(name or "")
    return bool(_PLAUSIBLE_HEADER.match(name)) and ("-" in name or len(name) <= 24)


def _parse_header_env(header_env) -> tuple[dict, dict]:
    """``['Header-Name=ENV_VAR', ...]`` (or a dict) -> ``({header name: env var
    name}, {header name: 1-based argument position})``. Errors name the
    argument's position and nothing else: never any part of what was typed,
    because the likeliest mistake is to have typed the credential on either
    side of the ``=`` -- and a short or hyphenated key passes for a header
    name."""
    if not header_env:
        return {}, {}
    items = list(header_env.items()) if isinstance(header_env, dict) else list(header_env)
    out, positions = {}, {}
    for i, item in enumerate(items, 1):
        where = f"--header-env argument {i}"
        if isinstance(item, tuple):
            name, var = item
        else:
            h = str(item)
            if "=" not in h:
                hint = (" -- 'Name: value' is --header syntax" if ":" in h else "")
                raise ValueError(f"{where} has no '=' {_NOT_ECHOED}{hint}. {HEADER_ENV_USAGE}")
            name, var = h.split("=", 1)
        name, var = str(name).strip(), str(var).strip()
        if not plausible_header_name(name):
            # Not echoed either: with the sides swapped ('<key>=Header-Name')
            # the credential is on the LEFT.
            raise ValueError(f"{where}: the part before '=' is not a plausible header name "
                             f"{_NOT_ECHOED}. {HEADER_ENV_USAGE}")
        if not _ENV_NAME.match(var):
            # Nor the name before the '=': plausible_header_name is a heuristic,
            # and a short hyphenated key ('pk-AbC123...') passes it.
            raise ValueError(f"{where}: the part after '=' is not an environment variable name "
                             f"{_NOT_ECHOED}. {HEADER_ENV_USAGE}")
        out[name] = var
        positions[name] = i
    return out, positions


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
    # Header name -> NAME of the environment variable holding its value
    # (``--header-env``): how a gateway credential is passed without putting
    # it on the command line, where any process listing shows it.
    header_env: dict = field(default_factory=dict)

    name = "base"
    key_env = ""

    def __post_init__(self):
        self.extra_headers = _parse_headers(self.extra_headers)
        self.header_env, positions = _parse_header_env(self.header_env)
        given = {h.lower() for h in self.extra_headers}
        self._env_header_names: set[str] = set()
        # Resolved HERE, before anything is written (dry runs and runs with
        # nothing to send included): an unset variable refuses the run, so a
        # name that is really the credential typed in the wrong place never
        # reaches describe(), run_meta.json or an error message.
        for name, var in self.header_env.items():
            where = f"--header-env argument {positions[name]}"      # position only, never the name
            if name.lower() in given:
                raise ValueError(f"{where}: that header is given by both --header and --header-env {_NOT_ECHOED}")
            value = os.environ.get(var, "").strip()
            if not value:
                raise ValueError(
                    f"{where}: the environment variable named after the "
                    f"'=' is not set (or is empty) {_NOT_ECHOED}. Set it in the environment first; "
                    f"{HEADER_ENV_USAGE}.")
            if len(value) < MIN_SECRET_LEN:
                raise ValueError(
                    f"{where}: the variable's value is shorter than "
                    f"{MIN_SECRET_LEN} characters -- too short to be a credential, and too short "
                    "to redact safely. Pass a header that is not a secret with --header.")
            self.extra_headers[name] = value
            self._env_header_names.add(name)
        self.effort = resolve_effort(self.name, self.effort)
        self._sleep = time.sleep
        # How many times a poll / result download is tried before giving up
        # (see _fetch): a paid batch must never hang on "retrying in 60s".
        self.max_attempts = MAX_FETCH_ATTEMPTS
        # Callable ``(custom_id, raw, **fields) -> raw_id``: the runner's raw
        # archive. Called with every response body BEFORE it is parsed.
        self.raw_sink = None

    # -- plumbing ------------------------------------------------------------
    def key(self) -> str:
        k = self.api_key or os.environ.get(self.key_env, "")
        if not k and not self.extra_headers:
            raise ProviderError(f"{self.key_env} is not set (or pass --header-env / --header "
                                "for a gateway)")
        return k

    def check_credentials(self) -> None:
        """Raise ProviderError once, up front, when no credential is configured
        (no network call)."""
        self.key()

    def batch_problem(self, status: dict) -> str | None:
        """A reason string when a finished batch did not complete normally."""
        return None

    def batch_list_hint(self) -> str:
        """Where to look for a batch whose id was never saved."""
        return "the provider's batch list"

    @staticmethod
    def batch_processed_count(status: dict) -> int | None:
        """How many requests a finished batch's status says were processed
        (each of which has a result line): Anthropic's ``request_counts``
        succeeded + errored + canceled + expired; the OpenAI / Portkey shape's
        completed + failed. None when the status carries no counts."""
        rc = status.get("request_counts") if isinstance(status, dict) else None
        if not isinstance(rc, dict):
            return None
        anthropic = ("succeeded", "errored", "canceled", "expired")
        keys = (anthropic if status.get("processing_status") is not None
                or any(k in rc for k in anthropic) else ("completed", "failed"))
        vals = [rc[k] for k in keys if isinstance(rc.get(k), int) and not isinstance(rc.get(k), bool)]
        # All zero (a gateway that fills the counts with zeros) is "unknown", not "none".
        return sum(vals) if vals and sum(vals) > 0 else None

    @staticmethod
    def batch_total_count(status: dict) -> int | None:
        """How many requests a batch holds, from its status: OpenAI / Portkey
        ``request_counts.total``; Anthropic, the sum of its counts (processing
        included). None when the status does not say."""
        rc = status.get("request_counts") if isinstance(status, dict) else None
        if not isinstance(rc, dict):
            return None
        if isinstance(rc.get("total"), int) and rc["total"] > 0:
            return rc["total"]
        vals = [rc.get(k) for k in ("processing", "succeeded", "errored", "canceled", "expired")]
        vals = [v for v in vals if isinstance(v, int) and not isinstance(v, bool)]
        return sum(vals) if vals and sum(vals) > 0 else None

    def fetch_batch_status(self, batch_id: str) -> dict:
        """One status read of a batch (bounded retries; a 404 raises a
        ProviderError with ``http_status`` 404)."""
        j = _body_of(self._get(self._status_urls(batch_id), f"batch {batch_id} retrieve"))
        if not isinstance(j, dict):
            raise ProviderError(f"batch {batch_id} retrieve: the status is not a JSON object")
        return j

    def _status_urls(self, batch_id: str) -> list[str]:  # pragma: no cover - overridden
        raise NotImplementedError

    # -- secrets ---------------------------------------------------------------
    def secrets(self) -> list[str]:
        """Every credential value this provider sends, and nothing else: the
        API key; the value of every header except the few in
        NON_SECRET_HEADERS (and of every ``--header-env`` header, whatever its
        name), plus the token of a ``Bearer <token>`` value; the userinfo of
        the base URL and the values of its query parameters whose NAME says
        credential (key, token, secret, sig, password, auth). Other query
        values -- ``api-version=2024-10-21`` -- are not secrets: scrubbing them
        would rewrite saved provider output. Longest first."""
        out = [self.api_key or os.environ.get(self.key_env, "")]
        for name, value in self.extra_headers.items():
            if not isinstance(value, str):
                continue
            if name in self._env_header_names or name.strip().lower() not in NON_SECRET_HEADERS:
                out.append(value)
                parts = value.split()
                if len(parts) == 2:         # "Bearer <token>": the token alone, too
                    out.append(parts[1])
        if self.base_url:
            from urllib.parse import parse_qsl, unquote, urlsplit
            try:
                p = urlsplit(self.base_url)
                if "@" in p.netloc:
                    userinfo = p.netloc.rsplit("@", 1)[0]
                    out += [userinfo, unquote(userinfo)]
                    out += [p.username or "", p.password or ""]
                out += [v for k, v in parse_qsl(p.query, keep_blank_values=True)
                        if _CREDENTIAL_QUERY.search(k)]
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

    def _batch_post(self, what: str, url: str, *, creates: bool, **kw):
        """POST one step of a batch submission and return the 200 response.
        Every failure is a ProviderError whose ``batch_maybe_created`` says
        whether the provider may have accepted a batch: False when nothing
        was sent (no connection) or the step does not create one (``creates``
        False: a file upload), or on a definite rejection; True otherwise --
        a 5xx, a timeout or a connection lost after the body was sent, any
        other status. A response is archived (raw) before it is judged."""
        httpx = _httpx()
        try:
            headers = self.headers()
        except ProviderError as e:
            e.batch_maybe_created = False
            raise
        try:
            r = self.http.post(url, headers=headers, **kw)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise _submit_failure(f"{what}: could not connect ({type(e).__name__}); nothing was "
                                  "sent", False) from e
        except httpx.HTTPError as e:
            raise _submit_failure(f"{what}: {type(e).__name__} after the request was sent: the "
                                  "provider may have accepted it", creates) from e
        body = _body_of(r)
        # A batch create's record carries the batch id it returned (an upload's
        # id is a file id, not a batch id: left out).
        bid = (body.get("id") if creates and isinstance(body, dict)
               and isinstance(body.get("id"), str) else None)
        raw_id = self._keep_raw(None, body, http_status=r.status_code, kind="batch_submit",
                                outcome=what.replace(" ", "_"), url=redact_url(url),
                                **({"batch_id": bid} if bid else {}))
        if r.status_code != 200:
            e = self._http_error(what, r, raw_id)
            e.batch_maybe_created = creates and not definite_rejection(r.status_code)
            raise e
        return r, body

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
        if c.unparsed and not (c.usage and any(c.usage.values())):
            # An answered reply is billed whether or not it could be read:
            # take its usage from wherever it sits in the payload, so
            # `llm cost` includes the call.
            c.usage = self.usage_from_raw(raw) or c.usage
        if c.custom_id is None:
            c.custom_id = custom_id
        if c.http_status is None:
            c.http_status = http_status
        c.raw_id = raw_id
        return c

    def usage_from_raw(self, raw) -> dict | None:
        """Best-effort usage of a payload the parser could not read: the first
        ``usage`` object found in it, normalized. Never raises."""
        try:
            u = _find_usage(raw)
            return self._normalize_usage(u) if u else None
        except Exception:  # noqa: BLE001 - best effort only
            return None

    @staticmethod
    def _normalize_usage(u: dict) -> dict:
        """A usage object as the four counters (Anthropic's spelling)."""
        if "prompt_tokens" in u or "completion_tokens" in u:
            return OpenAIProvider._usage_chat(u)
        return {k: int(u.get(k) or 0) for k in ("input_tokens", "output_tokens",
                                                 "cache_creation_input_tokens",
                                                 "cache_read_input_tokens")}

    @property
    def http(self):
        if self.http_client is None:
            self.http_client = _httpx().Client(timeout=BATCH_HTTP_TIMEOUT_S)
        return self.http_client

    def _fetch(self, urls, label: str, handle):
        """GET the first of ``urls`` that answers 200 and return
        ``(handle(response), url)``; ``handle`` runs while the response is
        still open (it may stream the body).

        ``urls`` are alternative routes to the SAME resource, tried in order
        (a gateway may serve a batch's results on its own route only).
        Transient failures -- a network error, a status in RETRY_STATUSES --
        are retried every ``poll_secs``, but only ``max_attempts`` times: then
        this stops with a ProviderError instead of waiting forever. A hard
        refusal (any other status) from EVERY route is raised at once."""
        httpx = _httpx()
        urls = [urls] if isinstance(urls, str) else list(urls)
        last = "no response"
        # Every route tried, with what it answered (redacted URLs): recorded
        # by the runner in batch.json, so a fallback is never silent.
        self.last_fetch_attempts = tried = []
        for attempt in range(1, self.max_attempts + 1):
            refused = []
            for url in urls:
                try:
                    with self.http.stream("GET", url, headers=self.headers()) as r:
                        tried.append({"url": redact_url(url), "status": r.status_code,
                                      "attempt": attempt})
                        if r.status_code == 200:
                            if url != urls[0]:
                                print(f"    {label}: {redact_url(urls[0])} failed ({last}); "
                                      f"served by the fallback route {redact_url(url)}")
                            return handle(r), url
                        r.read()
                        last = self.scrub(f"HTTP {r.status_code} -- {r.text[:300]}")
                        if r.status_code not in RETRY_STATUSES:
                            refused.append(self._http_error(label, r))
                except httpx.HTTPError as e:
                    tried.append({"url": redact_url(url), "status": None,
                                  "error": type(e).__name__, "attempt": attempt})
                    last = f"transient {type(e).__name__}"
            if len(refused) == len(urls):       # no route can serve it: retrying cannot help
                raise refused[-1]
            if attempt < self.max_attempts:
                print(f"    {label}: {last}; retrying in {self.poll_secs:.0f}s "
                      f"(attempt {attempt} of {self.max_attempts})")
                self._sleep(self.poll_secs)
        raise ProviderError(
            f"{label}: still failing after {self.max_attempts} attempts (last: {last}).\n"
            "  Stopped retrying. Nothing is lost and nothing was resubmitted: a submitted batch "
            "stays recorded\n  as uncollected in batch.json, and its results remain retrievable "
            "from the provider.\n  Rerun the same command to try again." + self._retry_hint())

    def _retry_hint(self) -> str:
        return ""

    def _get(self, url, label: str):
        """One JSON/text resource, fully read (bounded retries: :meth:`_fetch`)."""
        def read(r):
            r.read()
            return r
        return self._fetch(url, label, read)[0]

    def _download(self, url, label: str, dest: Path) -> str:
        """Stream ``url`` (or the first of several candidate routes that
        works) to ``dest`` verbatim: written to ``<dest>.part``, flushed and
        fsynced, then renamed -- so ``dest`` exists only complete. Returns the
        URL that served it. (The bytes are untouched unless they contain one
        of this provider's own secrets.)"""
        from . import archive as _archive
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        if part.exists():               # a download a killed process left behind: keep it
            _archive.move_aside(part, time.strftime("%Y%m%d-%H%M%S"))

        def save(r):
            with part.open("wb") as fh:
                tail = b""
                for chunk in r.iter_bytes():
                    head, nl, tail = (tail + chunk).rpartition(b"\n")
                    fh.write(self._scrub_bytes(head + nl))
                fh.write(self._scrub_bytes(tail))
                _archive.fsync_file(fh)

        _none, used = self._fetch(url, label, save)
        os.replace(part, dest)
        return used

    def batch_output_sources(self, batch_id: str, status: dict) -> list[tuple[str, list[str]]]:
        """``[(file name, [url, alternative url, ...])]`` of a finished
        batch's result files."""
        return []

    def download_batch_outputs(self, batch_id: str, status: dict, run_dir,
                               suffix: str | None = None) -> list[str]:
        """Save every result file of a finished batch into ``run_dir``,
        verbatim, BEFORE anything is parsed; returns the file names. A file
        that is already there is not downloaded again. ``suffix`` (e.g.
        ``redownload1``) saves a second download of the same batch under a
        new name (``batch_output__<id>.redownload1.jsonl``), never over the
        first. ``batch_downloads`` then maps each downloaded file to the
        (redacted) URL that served it."""
        names = []
        self.batch_downloads: dict[str, str] = {}
        self.batch_download_attempts: dict[str, list] = {}
        for name, urls in self.batch_output_sources(batch_id, status):
            if suffix:
                name = f"{name[:-len('.jsonl')]}.{suffix}.jsonl"
            dest = Path(run_dir) / name
            if not dest.exists():
                try:
                    used = self._download(urls, f"batch {batch_id} results ({name})", dest)
                finally:
                    self.batch_download_attempts[name] = list(getattr(self, "last_fetch_attempts", []))
                self.batch_downloads[name] = redact_url(used)
            names.append(name)
        return names

    def _iter_jsonl(self, url, label: str) -> Iterator[Completion]:
        r = self._get(url, label)
        # Split on "\n" only: JSON strings may carry U+2028 and friends verbatim.
        for line in r.content.split(b"\n"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                print("    WARN: non-JSON result line skipped")
                continue
            yield self.extract(None, obj, batch=True)

    def iter_batch_results(self, status: dict) -> Iterator[Completion]:
        """The results of a finished batch, parsed in memory (first result per
        ``custom_id``). The runner does NOT use this: it saves the output to
        disk first (:meth:`download_batch_outputs`) and parses the saved file."""
        seen: set = set()
        for name, urls in self.batch_output_sources(status["id"], status):
            for c in self._iter_jsonl(urls, f"batch {status['id']} results ({name})"):
                if c.custom_id in seen:
                    continue
                seen.add(c.custom_id)
                yield c

    def describe(self) -> dict:
        """What ``run_meta.json`` records. Header NAMES only, never values
        (for a ``--header-env`` header: the name of the variable it came
        from); the base URL without userinfo or query values; never the key."""
        d = {"provider": self.name, "model": self.model, "effort": self.effort,
             "max_tokens": self.max_tokens,
             "base_url": redact_url(self.base_url or self.default_base),
             "extra_header_names": sorted(set(self.extra_headers) | set(self.header_env))}
        if self.header_env:
            d["header_env"] = dict(sorted(self.header_env.items()))
        return d

    default_base = ""

    def headers(self) -> dict:  # pragma: no cover - overridden
        raise NotImplementedError


# ===========================================================================
# Anthropic
# ===========================================================================
@dataclass
class AnthropicProvider(Provider):
    # Which HTTP routes carry a BATCH (sync calls are unaffected):
    #   native  -- Anthropic's Message Batches API under {base}/v1/messages/batches.
    #   portkey -- the Portkey gateway's own batch API: POST {base}/v1/batches,
    #              GET {base}/v1/batches/{id}, GET {base}/v1/batches/{id}/output
    #              (Anthropic-native request and result bodies; an OpenAI-shaped
    #              status object). The gateway answers the native RESULTS route
    #              with HTTP 500 on an ended batch.
    #   auto    -- (default) native; and, when a base URL (a gateway) is set,
    #              the results are fetched from the native route or, failing
    #              that, from the gateway's /v1/batches/{id}/output.
    batch_route: str = "auto"

    name = "anthropic"
    key_env = "ANTHROPIC_API_KEY"
    default_base = ANTHROPIC_BASE

    def __post_init__(self):
        super().__post_init__()
        if self.batch_route not in BATCH_ROUTES:
            raise ValueError(f"batch_route must be one of {BATCH_ROUTES}, got {self.batch_route!r}")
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
        d["batch_route"] = self.batch_route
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
        err, unparsed, no_text = None, False, False
        if text is None:
            why = None if stop == "refusal" else cls._unread(msg)
            if stop == "refusal":
                err = "refusal"
            elif why:
                err, unparsed = f"{UNPARSED}: {why}", True
            elif msg.get("type") == "error" or (content is None and msg.get("error")):
                err = f"error: {_error_text(msg.get('error'))}"
            else:
                err, no_text = NO_TEXT, True
        return Completion(custom_id, text, "\n".join(think) or None, usage, err, stop,
                          unparsed=unparsed, no_text=no_text)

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
    def complete(self, system: str, user: str, custom_id: str | None = None) -> Completion:
        """One streamed Messages API call over plain HTTP -- the only sync path,
        with an API key or a gateway header alike. The event stream is
        archived as received (``sse_gzip_b64``) next to the message
        accumulated from it, before anything is extracted."""
        return self._complete_http(system, user, custom_id)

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
                        if _stop_reason_received(lines):
                            # The answer was complete: the final message_delta
                            # carried its stop_reason and only the closing
                            # message_stop was lost. Finish from the lines
                            # received, as when the stream ends cleanly -- a
                            # paid-for, complete answer is recorded, not re-sent.
                            return self._finish_stream(custom_id, lines, attempt + 1)
                        # The stream broke: keep the part that did arrive.
                        raw_id = self._keep_raw(custom_id, None, http_status=200, outcome="failed",
                                                via="http-sse", attempt=attempt + 1, sse=lines,
                                                error=f"stream interrupted: {type(e).__name__}: {e}")
                        if _content_started(lines):
                            # Output had begun, and is billed: do not pay for it
                            # again inside this run. The call is recorded as
                            # failed; the next run sends it again.
                            err = ProviderError(f"{STREAM_INTERRUPTED} ({type(e).__name__}); "
                                                "not retried in this run")
                            err.raw_id, err.http_status = raw_id, 200
                            raise err from e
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
        if failure is None and msg.get("_incomplete_stream"):
            # The stream ended without message_stop (or a final stop_reason):
            # not a complete answer. Archived, recorded as a failed call.
            failure = ProviderError(f"{STREAM_INCOMPLETE}: the event stream ended without "
                                    "message_stop or a stop_reason")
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
        r, j = self._batch_post("batch create", self._batch_url(self._batch_routes()[0]),
                                creates=True, json={"requests": reqs})
        if not isinstance(j, dict) or not isinstance(j.get("id"), str) or not j["id"]:
            # HTTP 200 without a readable id: the batch may well exist.
            raise _submit_failure(self.scrub(f"batch create returned no id: {r.text[:500]}"), True)
        return {"batch_id": j["id"], "n_requests": len(reqs)}

    def batch_list_hint(self) -> str:
        """Where to look for a batch whose id was never saved."""
        base = redact_url(self.base)
        lists = {"native": f"GET {base}/v1/messages/batches (Anthropic Console: Batches)",
                 "portkey": f"GET {base}/v1/batches (the gateway's batch list)"}
        return " and ".join(lists[r] for r in self._batch_routes()[:1])

    def _batch_routes(self) -> tuple[str, ...]:
        """The batch routes in use, in the order they are tried. A batch is
        CREATED on the first only (one submission, never two); reading its
        status and results falls back to the next when the first fails."""
        if self.batch_route == "auto":
            return ("native", "portkey") if self.base_url else ("native",)
        return (self.batch_route,)

    def _batch_url(self, route: str, batch_id: str | None = None, results: bool = False) -> str:
        if route == "portkey":
            root, tail = f"{self.base}/v1/batches", "/output"
        else:
            root, tail = f"{self.base}/v1/messages/batches", "/results"
        if batch_id is None:
            return root
        return f"{root}/{batch_id}" + (tail if results else "")

    def _retry_hint(self) -> str:
        if self.base_url and self.batch_route == "native":
            return ("\n  Through the Portkey gateway, --batch-route portkey (or the default, auto) "
                    "reads the batch from the\n  gateway's own batch API (/v1/batches/{id}/output).")
        return ""

    def _status_urls(self, batch_id: str) -> list[str]:
        return [self._batch_url(r, batch_id) for r in self._batch_routes()]

    def poll_batch(self, batch_id: str, max_polls: int | None = None) -> dict:
        n = 0
        last = None
        urls = self._status_urls(batch_id)
        while True:
            r = self._get(urls, f"batch {batch_id} retrieve")
            j = _body_of(r)
            if not isinstance(j, dict):
                raise ProviderError(self.scrub(
                    f"batch {batch_id} retrieve: the status is not a JSON object: {r.text[:300]}"))
            st = j.get("processing_status")
            line = f"status={st if st is not None else j.get('status')} {j.get('request_counts') or {}}"
            if line != last:
                print(f"    [{time.strftime('%H:%M:%S')}] {line}")
                last = line
            if self.batch_done(j):
                return j
            n += 1
            if max_polls is not None and n >= max_polls:
                return j
            self._sleep(self.poll_secs)

    # The gateway's batch API reports an OpenAI-shaped status object.
    GATEWAY_TERMINAL = ("completed", "ended", "failed", "expired", "cancelled", "canceled")

    @classmethod
    def batch_done(cls, status: dict) -> bool:
        """Decided from the status object's shape: Anthropic's own
        (``processing_status``), or the gateway's (``status`` plus
        ``request_counts {total, completed, failed}``; its ``status`` can be
        null while the counts are already complete)."""
        if status.get("processing_status") is not None:
            return status["processing_status"] == "ended"
        if status.get("status") in cls.GATEWAY_TERMINAL:
            return True
        rc = status.get("request_counts")
        rc = rc if isinstance(rc, dict) else {}
        total = rc.get("total") or 0
        return total > 0 and (rc.get("completed") or 0) + (rc.get("failed") or 0) >= total

    def batch_output_sources(self, batch_id: str, status: dict) -> list[tuple[str, list[str]]]:
        urls = [self._batch_url(r, batch_id, results=True) for r in self._batch_routes()]
        # Direct use: the server names its results URL. Through a gateway that
        # URL points past it (straight at the provider): fetch through the
        # configured base instead.
        if not self.base_url and self.batch_route != "portkey" and status.get("results_url"):
            urls[0] = status["results_url"]
        return [(batch_file_name("output", batch_id), urls)]

    def batch_problem(self, status: dict) -> str | None:
        if status.get("cancel_initiated_at") or status.get("processing_status") == "canceling":
            return "batch was canceled (unprocessed requests come back as 'canceled')"
        if status.get("processing_status") is None and \
                status.get("status") in ("failed", "expired", "cancelled", "canceled"):
            return f"batch {status['status']}"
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
    def _split_prompt(total, details) -> dict:
        """OpenAI reports cached (cache read) and cache-write tokens as SUBSETS
        of the prompt total (unlike Anthropic, whose three input counters are
        disjoint). Split the total into three disjoint counters, so each token
        is priced exactly once; without the details the whole total is plain
        input (an old record prices exactly as before)."""
        d = details if isinstance(details, dict) else {}
        total = total or 0
        cached = d.get("cached_tokens", 0) or 0
        written = d.get("cache_write_tokens", 0) or 0
        return {"input_tokens": max(total - cached - written, 0),
                "cache_creation_input_tokens": written, "cache_read_input_tokens": cached}

    @classmethod
    def _usage_chat(cls, u: dict) -> dict:
        split = cls._split_prompt(u.get("prompt_tokens", 0), u.get("prompt_tokens_details"))
        return _with_reasoning(
            {"input_tokens": split["input_tokens"],
             "output_tokens": u.get("completion_tokens", 0) or 0,
             "cache_creation_input_tokens": split["cache_creation_input_tokens"],
             "cache_read_input_tokens": split["cache_read_input_tokens"]},
            u.get("completion_tokens_details"))

    @classmethod
    def _usage_responses(cls, u: dict) -> dict:
        split = cls._split_prompt(u.get("input_tokens", 0), u.get("input_tokens_details"))
        return _with_reasoning(
            {"input_tokens": split["input_tokens"],
             "output_tokens": u.get("output_tokens", 0) or 0,
             "cache_creation_input_tokens": split["cache_creation_input_tokens"],
             "cache_read_input_tokens": split["cache_read_input_tokens"]},
            u.get("output_tokens_details"))

    @classmethod
    def _normalize_usage(cls, u: dict) -> dict:
        if "prompt_tokens" in u or "completion_tokens" in u:
            return cls._usage_chat(u)
        return cls._usage_responses(u)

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
        return Completion(custom_id, None, thinking, usage, NO_TEXT + note, stop, no_text=True)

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
        # The upload creates no batch: any failure there means nothing to collect.
        r, up = self._batch_post("file upload", f"{self.base}/files", creates=False,
                                 data={"purpose": "batch"},
                                 files={"file": ("batch_input.jsonl", payload, "application/jsonl")})
        file_id = up.get("id") if isinstance(up, dict) else None
        if not isinstance(file_id, str) or not file_id:
            raise _submit_failure(self.scrub(f"file upload returned no id: {r.text[:500]}"), False)
        info = {"input_file_id": file_id}
        try:
            r, j = self._batch_post("batch create", f"{self.base}/batches", creates=True,
                                    json={"input_file_id": file_id, "endpoint": self.endpoint,
                                          "completion_window": "24h"})
        except ProviderError as e:
            e.submit_info = info
            raise
        if not isinstance(j, dict) or not isinstance(j.get("id"), str) or not j["id"]:
            raise _submit_failure(self.scrub(f"batch create returned no id: {r.text[:500]}"),
                                  True, info)
        return {"batch_id": j["id"], "n_requests": len(lines), "input_file_id": file_id,
                "api_mode": self.api_mode}

    def batch_list_hint(self) -> str:
        return (f"GET {redact_url(self.base)}/batches (the provider's / gateway's batch list; "
                "the OpenAI dashboard: Batches)")

    TERMINAL = ("completed", "failed", "expired", "cancelled")

    def _status_urls(self, batch_id: str) -> list[str]:
        return [f"{self.base}/batches/{batch_id}"]

    def poll_batch(self, batch_id: str, max_polls: int | None = None) -> dict:
        n = 0
        last = None
        while True:
            r = self._get(f"{self.base}/batches/{batch_id}", f"batch {batch_id} retrieve")
            j = _body_of(r)
            if not isinstance(j, dict):
                raise ProviderError(self.scrub(
                    f"batch {batch_id} retrieve: the status is not a JSON object: {r.text[:300]}"))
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

    def batch_output_sources(self, batch_id: str, status: dict) -> list[tuple[str, list[str]]]:
        """The output file, then the error file (requests that failed)."""
        return [(batch_file_name(kind, batch_id), [f"{self.base}/files/{status[key]}/content"])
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
    finished = False                    # message_stop, or a message_delta with a stop_reason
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
                finished = finished or d["stop_reason"] is not None
            msg["usage"].update({k: v for k, v in (ev.get("usage") or {}).items() if v is not None})
        elif t == "error":
            err = ev.get("error") or {}
            raise ProviderError(f"stream error: {err.get('type')}: {err.get('message')}")
        elif t == "message_stop":
            finished = True
        elif t not in KNOWN_SSE_EVENTS:
            msg.setdefault("_unhandled_events", [])
            if str(t) not in msg["_unhandled_events"]:
                msg["_unhandled_events"].append(str(t))
    msg["content"] = [blocks[i] for i in sorted(blocks)]
    if not finished:
        msg["_incomplete_stream"] = True
    return msg


def _stop_reason_received(lines) -> bool:
    """Whether a ``message_delta`` carrying a ``stop_reason`` had arrived on a
    stream: the message is complete (``accumulate_sse`` takes it as finished,
    with or without the closing ``message_stop``)."""
    for x in lines:
        if isinstance(x, str) and x.startswith("data:") and '"message_delta"' in x:
            try:
                ev = json.loads(x[5:])
            except ValueError:
                continue
            delta = ev.get("delta") if isinstance(ev, dict) else None
            if (isinstance(ev, dict) and ev.get("type") == "message_delta"
                    and isinstance(delta, dict) and delta.get("stop_reason") is not None):
                return True
    return False


def _content_started(lines) -> bool:
    """Whether any output event (a content block, or the final message_delta)
    had arrived on a stream."""
    return any(isinstance(x, str) and x.startswith("data:")
               and ('"content_block_' in x or '"message_delta"' in x) for x in lines)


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
        if kw.pop("batch_route", "auto") not in ("auto", "native"):
            raise ValueError("--batch-route portkey applies to Anthropic batches only "
                             "(an OpenAI batch uses the OpenAI Batch API at --base-url)")
        return OpenAIProvider(model=model, **kw)
    raise ValueError(f"unknown provider {prov!r} (anthropic | openai)")
