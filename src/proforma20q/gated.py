"""Fetch + md5-verify the gated ProForma-20Q data artifacts from Hugging Face.

The code in this repository is Apache-2.0. The *data* it consumes is not: the
regularization statistics, the coverage mask and its row index, and the
canonical per-column drift statistics are all derived from Compustat via WRDS,
whose licence is non-commercial. They are therefore distributed from gated
Hugging Face repositories under the Forma Non-Commercial Research Licence
rather than bundled into an Apache-2.0 tree -- the dataset bundle under the
WRDS-Conditioned variant, the regularization statistics (which ship with the
model weights) under the plain variant. See docs/data-and-licensing.md and
NOTICE.

Both gates are ``auto``: any Hugging Face account can accept the terms and get
immediate access. The dataset bundle's WRDS condition costs an acceptance
click, not a capability -- every user of those artifacts already holds a
WRDS/Compustat entitlement, since without one there is no panel to score
against. The regularization statistics carry no such condition.

Two repositories, deliberately:

* ``forma-lab-mccombs/forma`` (model) -- ``reference/regularization_stats.parquet``,
  co-located with the weights so the ``(mu, sigma, k)`` that define the target
  space have a single source of truth shared with the trained models.
* ``forma-lab-mccombs/proforma-20q-artifacts`` (dataset) -- the released
  forecasts, the coverage mask and its row index, and the canonical column
  statistics ``report-drift`` compares against.

Every fetch is md5-verified against a pin recorded in the calling module. A
truncated or substituted download fails loudly rather than scoring silently
against the wrong bytes.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

# Gated repositories, by role. `url` is what a user without access must visit to
# accept the terms -- it is quoted verbatim in the error below, so a failure
# tells you exactly where to go rather than leaving you to guess the path from
# a repo id.
FORMA_MODEL_REPO = "forma-lab-mccombs/forma"
ARTIFACTS_REPO = "forma-lab-mccombs/proforma-20q-artifacts"

_REPO_URLS = {
    (FORMA_MODEL_REPO, "model"): f"https://huggingface.co/{FORMA_MODEL_REPO}",
    (ARTIFACTS_REPO, "dataset"): f"https://huggingface.co/datasets/{ARTIFACTS_REPO}",
}


def repo_url(repo_id: str, repo_type: str = "dataset") -> str:
    """The browser URL where a user accepts the gate for ``repo_id``."""
    if (repo_id, repo_type) in _REPO_URLS:
        return _REPO_URLS[(repo_id, repo_type)]
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"https://huggingface.co/{prefix}{repo_id}"


class GatedArtifactError(RuntimeError):
    """Raised when a gated artifact cannot be fetched.

    Covers every reason distinctly -- ``huggingface_hub`` not installed, no
    token, token without access, file absent from the repo -- because the fix
    differs for each and a generic "download failed" sends users to the wrong
    one.
    """


class HubUnreachableError(GatedArtifactError):
    """The Hub gave no usable answer: offline, DNS, proxy, timeout, offline
    mode, or a 5xx from the Hub or a gateway in front of it.

    A subclass, so every existing ``except GatedArtifactError`` still catches
    it -- but callers that offer a way *around* a closed gate must be able to
    tell this case apart. A network problem says nothing about the repository
    or the user's access, and the remedy is "get online", never "build in a
    different target space".

    ``host`` is the Hub host the request was addressed to (``HF_ENDPOINT``
    aware); ``kind`` is one of ``network`` / ``proxy`` / ``offline_mode`` /
    ``server``.
    """

    def __init__(self, message: str, *, host: str = "huggingface.co",
                 kind: str = "network"):
        super().__init__(message)
        self.host = host
        self.kind = kind


class HubHTTPError(GatedArtifactError):
    """The Hub (or a gateway in front of it) answered, with an HTTP status that
    is not an access problem (401/403), not "no such file" (404) and not a
    server error (5xx): a rate limit (429), a bad request (400), a removed
    resource (410), ...

    The request got through, so this is not a network problem -- and the Hub
    refused it, so it is not "the repository does not contain the file"
    either. ``status`` is the code the Hub returned.
    """

    def __init__(self, message: str, *, status: int, host: str = "huggingface.co"):
        super().__init__(message)
        self.status = status
        self.host = host


class LocalArtifactMismatchError(GatedArtifactError):
    """A *local* copy standing in for a pinned artifact does not hash to the pin.

    Distinct from a failed download: nothing was fetched, and the file on disk
    may be a perfectly good artifact of some other build. It just is not the
    published one, so it cannot be used under the published one's name.
    """


def md5sum(path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_md5(path, expected: str, label: str | None = None) -> None:
    """Raise unless ``path`` hashes to ``expected``.

    Callers stage downloads under a temporary name and only publish them at the
    real filename after this returns, so a failed verification can never leave a
    plausible-looking artifact where a later run would trust it.
    """
    label = label or str(path)
    got = md5sum(path)
    if got != expected:
        raise GatedArtifactError(
            f"md5 mismatch for {label}: got {got}, expected {expected}. "
            f"The download is truncated, substituted, or the pin is stale -- "
            f"refusing to use it (unverified file left at {path})."
        )


def _access_hint(repo_id: str, repo_type: str, detail: str) -> GatedArtifactError:
    url = repo_url(repo_id, repo_type)
    # `hf auth login`, not `huggingface-cli login`: in the pinned
    # huggingface_hub (1.27) the old entry point is a stub that prints a
    # deprecation notice and exits 1, and later releases drop it. HF_TOKEN is
    # listed alongside because it works on every version.
    return GatedArtifactError(
        f"Cannot access the gated repository {repo_id} ({detail}).\n"
        f"\n"
        f"  1. Request access (accepted automatically) at:\n"
        f"       {url}\n"
        f"  2. Authenticate, either with:\n"
        f"       hf auth login\n"
        f"     or by setting the HF_TOKEN environment variable to a token from\n"
        f"       https://huggingface.co/settings/tokens\n"
        f"     (`huggingface-cli login` no longer works in current\n"
        f"     huggingface_hub releases; if `hf` is not on your PATH, upgrade\n"
        f"     huggingface_hub or use HF_TOKEN.)\n"
        f"\n"
        f"This artifact is derived from Compustat via WRDS and is licensed for\n"
        f"non-commercial research use; it is therefore not distributed inside\n"
        f"this Apache-2.0 repository. See README.md and NOTICE."
    )


def hub_host() -> str:
    """The host Hub requests go to: ``huggingface.co`` unless ``HF_ENDPOINT``
    points at a mirror. Named in every network error so "could not reach" says
    *what* could not be reached."""
    endpoint = os.environ.get("HF_ENDPOINT")
    if not endpoint:
        hub = sys.modules.get("huggingface_hub.constants")
        endpoint = getattr(hub, "ENDPOINT", None)
    endpoint = (endpoint or "https://huggingface.co").strip()
    host = re.sub(r"^[a-z][a-z0-9+.-]*://", "", endpoint, flags=re.I)
    host = host.split("/", 1)[0].rsplit("@", 1)[-1]
    return host or "huggingface.co"


def _network_error_types() -> tuple:
    """Exception classes that mean "the request never got an answer".

    Built at call time from whichever HTTP stack huggingface_hub loaded: httpx
    from 1.0 (its errors are NOT ``OSError``), requests before that. Only
    modules already imported are consulted -- by the time a request can fail,
    the backend that made it is in ``sys.modules``.

    Deliberately not a bare ``OSError``: a full disk or an unwritable cache
    directory is an ``OSError`` too, and reporting that as "could not reach
    Hugging Face" would be the same class of mislabel this exists to remove.
    """
    import socket
    import ssl
    types: list = [ConnectionError, TimeoutError, socket.gaierror, ssl.SSLError]
    httpx = sys.modules.get("httpx")
    if httpx is not None and hasattr(httpx, "TransportError"):
        # ConnectError, the timeouts, ReadError, ProxyError, protocol errors
        types.append(httpx.TransportError)
    rexc = sys.modules.get("requests.exceptions")
    if rexc is not None:
        types.extend(getattr(rexc, n) for n in ("ConnectionError", "Timeout")
                     if hasattr(rexc, n))
    return tuple(types)


def _offline_mode_enabled() -> bool:
    hub = sys.modules.get("huggingface_hub.constants")
    return bool(getattr(hub, "HF_HUB_OFFLINE", False))


def _scrub(text: str) -> str:
    """Drop ``user:password@`` from any URL in an error message (a proxy URL
    can carry credentials, and this text is printed)."""
    return re.sub(r"://[^/@\s]+@", "://***@", text)


_HTTP_REASONS = {400: "bad request", 405: "method not allowed", 408: "request timeout",
                 409: "conflict", 410: "gone", 413: "request too large",
                 429: "too many requests -- rate limited"}


def _status_of(exc: BaseException | None):
    """The HTTP status a Hub exception carries, or ``None``."""
    return getattr(getattr(exc, "response", None), "status_code", None)


def _is_revision_not_found(exc: BaseException) -> bool:
    """``RevisionNotFoundError`` (an ``HfHubHTTPError``), whatever its response."""
    try:
        from huggingface_hub.errors import RevisionNotFoundError
    except ImportError:  # pragma: no cover - older huggingface_hub layout
        try:
            from huggingface_hub.utils import RevisionNotFoundError  # type: ignore[no-redef]
        except ImportError:
            return False
    return isinstance(exc, RevisionNotFoundError)


def _http_refused(action: str, status: int, cause: BaseException | None, *,
                  repo_id: str, repo_type: str, prefix: str | None = None) -> HubHTTPError:
    """The message for an HTTP status the Hub actually answered that is not
    auth (401/403), not-found (404) or a server error (5xx). The request
    reached the Hub, so it is not called a network problem."""
    host = hub_host()
    reason = _HTTP_REASONS.get(status)
    head = (f"Hugging Face ({host}) answered HTTP {status}"
            + (f" ({reason})" if reason else "") + f" while trying to {action}.")
    lines = [f"{prefix}: {head}" if prefix else head]
    if cause is not None:
        lines.append(f"  underlying error: {_scrub(f'{type(cause).__name__}: {cause}')}")
    lines += ["", "The request reached the Hub and was refused -- this is not a network "
                  "problem, not a missing\nfile, and not an access problem. Nothing was "
                  "downloaded."]
    if status == 429:
        lines.append("The Hub rate-limits requests: wait a few minutes and re-run. "
                     "Authenticated requests\n(HF_TOKEN or `hf auth login`) get a "
                     "higher limit.")
    else:
        lines.append("If it persists, report it with the status code above.")
    lines.append(f"Repository: {repo_url(repo_id, repo_type)}")
    return HubHTTPError("\n".join(lines), status=status, host=host)


def _unreachable(action: str, cause: BaseException | None, *,
                 repo_id: str, repo_type: str,
                 prefix: str | None = None) -> HubUnreachableError:
    """The one message for every "no usable answer from the Hub" failure.

    Says what could not be reached and why, lists what to check, and stops
    there. It never proposes a different way to obtain the artifact: the
    artifact is fine, the connection is not.
    """
    host = hub_host()
    status = getattr(getattr(cause, "response", None), "status_code", None)
    proxy_vars = [v for v in dict.fromkeys(
        ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"))
        if os.environ.get(v)]
    if os.name == "nt":  # environment names are case-insensitive on Windows
        proxy_vars = list(dict.fromkeys(v.upper() for v in proxy_vars))
    is_proxy = cause is not None and "proxy" in type(cause).__name__.lower()
    detail = _scrub(f"{type(cause).__name__}: {cause}") if cause is not None else None

    if isinstance(status, int) and status >= 500:
        kind = "server"
        head = (f"Hugging Face ({host}) answered HTTP {status} while trying to "
                f"{action}.")
        why = ("That is an error on the Hub's side, or in a gateway in front of "
               "it -- not a missing file,\na changed repository layout, or an "
               "access problem. Nothing was downloaded. Try again later.")
    elif (type(cause).__name__ == "OfflineModeIsEnabled"
          or (cause is None and _offline_mode_enabled())):
        kind = "offline_mode"
        detail = None  # the cause only repeats, at length, what is said here
        head = (f"Could not reach the Hugging Face Hub at {host} to {action}: "
                f"offline mode is on\n(HF_HUB_OFFLINE is set) and the file is "
                f"not in the local cache.")
        why = ("No request was sent -- this is a local setting, not a missing "
               "file, a changed repository\nlayout, or an access problem. Unset "
               "HF_HUB_OFFLINE, or run once with network access so the\nfile is "
               "cached.")
    else:
        kind = "proxy" if is_proxy else "network"
        head = f"Could not reach the Hugging Face Hub at {host} to {action}."
        why = ("That is a network problem -- the request got no usable answer "
               "-- not a missing file,\na changed repository layout, or an "
               "access problem. Nothing was downloaded.")
    lines = [f"{prefix}: {head}" if prefix else head]
    if detail:
        lines.append(f"  underlying error: {detail}")
    lines += ["", why]
    if kind in ("network", "proxy"):
        lines += [
            "Check:",
            f"  - that {host} is reachable from this machine;",
            "  - your proxy settings (HTTPS_PROXY / HTTP_PROXY / NO_PROXY)"
            + (f" -- set here: {', '.join(proxy_vars)}" if proxy_vars else "")
            + ("; the proxy refused or failed this request" if is_proxy else "") + ";",
            "  - HF_ENDPOINT, if you use a mirror"
            + (" (it is set)" if os.environ.get("HF_ENDPOINT") else "") + ";",
            "  - HF_HUB_OFFLINE, which forbids every Hub request when set"
            + (" (it is set)" if _offline_mode_enabled() else "") + ".",
        ]
    lines.append(f"Repository: {repo_url(repo_id, repo_type)}")
    return HubUnreachableError("\n".join(lines), host=host, kind=kind)


def hf_download(repo_id: str, filename: str, *, repo_type: str = "dataset",
                local_dir=None, revision: str | None = None) -> Path:
    """``hf_hub_download`` with the failure modes turned into actionable errors.

    Returns the path to the downloaded file. Does **not** verify the md5 --
    callers pin their own digests and call :func:`verify_md5`, so the pin lives
    next to the artifact list it describes rather than in here.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise GatedArtifactError(
            "huggingface_hub is required to fetch the gated data artifacts.\n"
            "  pip install huggingface_hub\n"
            "(or `pip install -e .[data]` in a checkout of this repository)."
        ) from e

    # Import the error classes defensively: huggingface_hub has moved them
    # between `huggingface_hub.utils` and `huggingface_hub.errors` across
    # versions, and a missing name here would mask the real error.
    try:
        from huggingface_hub.errors import (
            EntryNotFoundError, GatedRepoError, HfHubHTTPError,
            RepositoryNotFoundError,
        )
    except ImportError:  # pragma: no cover - older huggingface_hub layout
        from huggingface_hub.utils import (  # type: ignore[no-redef]
            EntryNotFoundError, GatedRepoError, HfHubHTTPError,
            RepositoryNotFoundError,
        )
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError:  # pragma: no cover - older huggingface_hub layout
        try:
            from huggingface_hub.utils import LocalEntryNotFoundError  # type: ignore[no-redef]
        except ImportError:
            class LocalEntryNotFoundError(Exception):  # type: ignore[no-redef]
                """Placeholder: never raised, so the clause below never fires."""

    action = f"fetch {filename!r} from {repo_id}"
    network_errors = _network_error_types()
    try:
        return Path(hf_hub_download(
            repo_id=repo_id, filename=filename, repo_type=repo_type,
            local_dir=local_dir, revision=revision,
        ))
    except LocalEntryNotFoundError as e:
        # MUST precede `EntryNotFoundError`, which it subclasses. This is what
        # hf_hub_download raises when the HEAD request got no usable answer and
        # the file is not cached: a refused connection, a timeout, offline
        # mode, or a non-auth HTTP error. Reporting it as "the repository does
        # not contain <file>; the layout may have changed" blames the
        # repository for the user's network. The real reason is the cause.
        cause = e.__cause__
        status = _status_of(cause)
        if status in (401, 403):
            raise _access_hint(repo_id, repo_type,
                               f"HTTP {status}: not authenticated or not authorized") from e
        if isinstance(cause, RepositoryNotFoundError):
            raise _access_hint(repo_id, repo_type,
                               "not found, or you are not authenticated") from e
        if isinstance(cause, EntryNotFoundError) or status == 404:
            raise GatedArtifactError(
                f"{repo_id} does not contain {filename!r}. The repository layout may "
                f"have changed; see {repo_url(repo_id, repo_type)}"
            ) from e
        if isinstance(status, int) and status < 500:
            # Answered, with something other than auth / not-found / a server
            # error (a 429 rate limit, a 400, a 410): an HTTP error from the
            # Hub, not "could not reach" it.
            raise _http_refused(action, status, cause, repo_id=repo_id,
                                repo_type=repo_type) from e
        raise _unreachable(action, cause, repo_id=repo_id, repo_type=repo_type) from e
    except GatedRepoError as e:
        raise _access_hint(repo_id, repo_type,
                           "your account has not been granted access") from e
    except RepositoryNotFoundError as e:
        # 404 is also what the Hub returns for a private/gated repo when the
        # token is absent or lacks read scope, so do not report it as "the repo
        # does not exist" -- that would send an unauthenticated user chasing a
        # typo instead of logging in.
        raise _access_hint(repo_id, repo_type,
                           "not found, or you are not authenticated") from e
    except EntryNotFoundError as e:
        raise GatedArtifactError(
            f"{repo_id} does not contain {filename!r}. The repository layout may "
            f"have changed; see {repo_url(repo_id, repo_type)}"
        ) from e
    except HfHubHTTPError as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403):
            raise _access_hint(repo_id, repo_type,
                               f"HTTP {status}: not authenticated or not authorized") from e
        if status == 404 or _is_revision_not_found(e):
            # A bare 404 (or a missing revision) the Hub answered is "absent",
            # not the generic answered-status branch ("not a missing file").
            raise GatedArtifactError(
                f"{repo_id} does not contain {filename!r}. The repository layout may "
                f"have changed; see {repo_url(repo_id, repo_type)}"
            ) from e
        if isinstance(status, int) and status >= 500:
            raise _unreachable(action, e, repo_id=repo_id, repo_type=repo_type) from e
        if isinstance(status, int):
            raise _http_refused(action, status, e, repo_id=repo_id, repo_type=repo_type,
                                prefix=f"Failed to download {filename!r} from {repo_id}") from e
        raise GatedArtifactError(
            f"Failed to download {filename!r} from {repo_id}: {e}") from e
    except network_errors as e:
        # hf_hub_download re-raises a proxy failure as-is (httpx.ProxyError,
        # which is not an OSError), and a connection that drops mid-download
        # surfaces here too. Without this clause they reach the user as a
        # traceback and exit 1 -- the code a real drift FAIL uses.
        raise _unreachable(action, e, repo_id=repo_id, repo_type=repo_type) from e


def list_repo_files(repo_id: str, *, repo_type: str = "dataset",
                    revision: str | None = None) -> list[str]:
    """Every file path in a gated repository, with the same actionable errors.

    Used to resolve an artifact's remote path by basename instead of hard-coding
    a directory layout this repository does not control. Publishing the bundle
    is a separate job from consuming it, and a downloader that breaks when the
    publisher adds a subdirectory would be needlessly brittle.
    """
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        raise GatedArtifactError(
            "huggingface_hub is required to fetch the gated data artifacts.\n"
            "  pip install huggingface_hub"
        ) from e
    try:
        from huggingface_hub.errors import (
            GatedRepoError, HfHubHTTPError, RepositoryNotFoundError,
        )
    except ImportError:  # pragma: no cover - older huggingface_hub layout
        from huggingface_hub.utils import (  # type: ignore[no-redef]
            GatedRepoError, HfHubHTTPError, RepositoryNotFoundError,
        )
    action = f"list {repo_id}"
    network_errors = _network_error_types()
    try:
        return list(HfApi().list_repo_files(repo_id, repo_type=repo_type,
                                            revision=revision))
    except GatedRepoError as e:
        raise _access_hint(repo_id, repo_type,
                           "your account has not been granted access") from e
    except RepositoryNotFoundError as e:
        raise _access_hint(repo_id, repo_type,
                           "not found, or you are not authenticated") from e
    except HfHubHTTPError as e:
        # Classified exactly as in `hf_download`: auth, then a server error
        # (the Hub's side -- reported as such, not as a missing repository),
        # then any other status the Hub answered.
        status = _status_of(e)
        if status in (401, 403):
            raise _access_hint(repo_id, repo_type,
                               f"HTTP {status}: not authenticated or not authorized") from e
        if status == 404 or _is_revision_not_found(e):
            raise GatedArtifactError(
                f"{repo_id} does not contain the requested files (revision "
                f"{revision!r}). The repository layout may have changed; see "
                f"{repo_url(repo_id, repo_type)}"
            ) from e
        if isinstance(status, int) and status >= 500:
            raise _unreachable(action, e, repo_id=repo_id, repo_type=repo_type,
                               prefix=f"Failed to list {repo_id}") from e
        if isinstance(status, int):
            raise _http_refused(action, status, e, repo_id=repo_id, repo_type=repo_type,
                                prefix=f"Failed to list {repo_id}") from e
        raise GatedArtifactError(
            f"Failed to list {repo_id}: {e}") from e
    except network_errors as e:
        # The offline / proxy / timeout case. httpx's errors (huggingface_hub
        # >= 1.0) are not OSError, so an `except OSError` alone let them escape
        # as a traceback. It must arrive as a GatedArtifactError like every
        # other failure here: callers catch that one class to print an
        # actionable message instead of a traceback.
        raise _unreachable(action, e, repo_id=repo_id, repo_type=repo_type) from e
    except OSError as e:
        # Anything else OS-level, on a call that touches no local file, is
        # still the network (requests' errors subclass OSError).
        raise _unreachable(action, e, repo_id=repo_id, repo_type=repo_type) from e


def resolve_remote_path(name: str, listing, repo_id: str, repo_type: str = "dataset") -> str:
    """Find ``name`` in a repo ``listing``, by exact path or unique basename.

    Refuses an ambiguous basename rather than picking one: two files with the
    same name in different directories are not interchangeable, and silently
    choosing would md5-fail at best and score against the wrong bytes at worst.
    """
    if name in listing:
        return name
    matches = [p for p in listing if p.rsplit("/", 1)[-1] == name.rsplit("/", 1)[-1]]
    if len(matches) == 1:
        return matches[0]
    url = repo_url(repo_id, repo_type)
    if not matches:
        raise GatedArtifactError(
            f"{repo_id} does not contain {name!r} (searched {len(listing)} files). "
            f"It may not have been published yet -- see {url}")
    raise GatedArtifactError(
        f"{name!r} is ambiguous in {repo_id}: {', '.join(sorted(matches))}. "
        f"Pin an explicit path; see {url}")


def fetch_verified(repo_id: str, filename: str, expected_md5: str, *,
                   repo_type: str = "dataset", revision: str | None = None) -> Path:
    """Download ``filename`` into the local Hugging Face cache and verify its md5.

    Suits the small always-needed artifacts (the regularization statistics, the
    canonical column statistics), where the shared cache is the right home and
    the caller just wants a trustworthy path. Bulk downloads that belong in a
    user-chosen directory compose :func:`hf_download` and :func:`verify_md5`
    directly -- see ``scripts/download_artifacts.py``.
    """
    path = hf_download(repo_id, filename, repo_type=repo_type, revision=revision)
    verify_md5(path, expected_md5, label=f"{repo_id}:{filename}")
    return path
