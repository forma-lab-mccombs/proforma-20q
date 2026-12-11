"""Durable, append-only files of a run directory.

Everything a provider returns is paid for, so it is written to disk before
anything is extracted from it and is never removed or truncated afterwards:

``raw_responses.jsonl``
    One JSON object per provider response -- sync or batch, success, refusal,
    truncation or error -- with the body **as received** under ``raw``::

        {"raw_id", "ts", "custom_id", "batch_id", "http_status", "kind",
         "outcome", "provider", "model", ..., "raw"}

    ``kind`` is ``sync`` or ``batch``; ``outcome`` is ``final`` (the response
    the runner extracted an archive record from), ``retried`` (a retryable
    status; another attempt followed) or ``failed`` (an error response, or a
    stream that broke). A sync call streamed over plain HTTP also carries the
    event stream it was accumulated from (``sse_gzip_b64``, see
    :func:`unpack_lines`); a batch record names the line of the saved output
    file it came from (``source``). ``responses.jsonl`` points here through
    its ``raw_id`` field.

Appends are flushed and ``fsync``-ed one record at a time, so a killed process
can tear at most the final line; readers skip a torn line, and the next append
starts on a fresh line instead of gluing itself onto the torn one.
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

RAW_RESPONSES = "raw_responses.jsonl"


class ArchiveError(RuntimeError):
    """A paid-for response could not be written to disk. Never swallowed: the
    run stops instead of sending more requests it cannot archive."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ends_with_newline(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                return True
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) == b"\n"
    except FileNotFoundError:
        return True


def fsync_file(fh) -> None:
    fh.flush()
    os.fsync(fh.fileno())


class JsonlAppender:
    """Thread-safe JSONL appends; each record is on disk (flushed and fsynced)
    before :meth:`append` returns. ``scrub`` is applied to every serialized
    line (see :meth:`Provider.scrub`): no credential reaches the file."""

    def __init__(self, path, scrub: Callable[[str], str] | None = None):
        self.path = Path(path)
        self._scrub = scrub or (lambda s: s)
        self._lock = threading.Lock()
        self._tail_checked = False

    @staticmethod
    def _encode(rec: dict) -> str:
        line = json.dumps(rec, ensure_ascii=False, default=str)
        try:
            line.encode("utf-8")
        except UnicodeEncodeError:        # a lone surrogate in model output: escape it
            line = json.dumps(rec, ensure_ascii=True, default=str)
        return line

    def append(self, rec: dict) -> None:
        data = (self._scrub(self._encode(rec)) + "\n").encode("utf-8")
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if not self._tail_checked:
                    # A previous process killed mid-append left a torn last
                    # line: start on a new one, or this record would be glued
                    # onto it and lost with it.
                    if not _ends_with_newline(self.path):
                        data = b"\n" + data
                    self._tail_checked = True
                with self.path.open("ab") as fh:
                    fh.write(data)
                    fsync_file(fh)
            except OSError as e:
                raise ArchiveError(f"could not append to {self.path}: {e}") from e


def iter_jsonl(path) -> Iterator[dict]:
    """The objects of a JSONL file, streamed. Lines are split on ``\\n`` only
    (never on U+2028 and the like, which JSON strings may carry verbatim); a
    line that is not a JSON object -- the torn last line of a killed run -- is
    skipped."""
    path = Path(path)
    if not path.exists():
        return
    with path.open("rb") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:            # JSONDecodeError, UnicodeDecodeError
                continue
            if isinstance(obj, dict):
                yield obj


def pack_lines(lines) -> str:
    """gzip + base64 of the lines joined by ``\\n`` (an event stream is ~10x
    the size of the message it carries, and compresses about as well)."""
    text = "\n".join(x if isinstance(x, str) else bytes(x).decode("utf-8", "replace")
                     for x in lines)
    return base64.b64encode(gzip.compress(text.encode("utf-8", "surrogatepass"))).decode("ascii")


def unpack_lines(packed: str) -> list[str]:
    return gzip.decompress(base64.b64decode(packed)).decode("utf-8", "surrogatepass").split("\n")


class RawArchive:
    """``raw_responses.jsonl``: see the module docstring."""

    def __init__(self, path, meta: dict | None = None,
                 scrub: Callable[[str], str] | None = None):
        self.path = Path(path)
        self.meta = meta or {}
        self._out = JsonlAppender(self.path, scrub)

    def write(self, custom_id, raw, *, batch_id: str | None = None,
              http_status: int | None = None, sse=None, **extra) -> str:
        """Append one provider response verbatim; returns its ``raw_id``."""
        raw_id = uuid.uuid4().hex
        rec = {"raw_id": raw_id, "ts": utc_now(), "custom_id": custom_id, "batch_id": batch_id,
               "http_status": http_status, "kind": "batch" if batch_id else "sync",
               "outcome": "final", "provider": self.meta.get("provider"),
               "model": self.meta.get("model")}
        rec.update(extra)
        if sse is not None:
            rec["sse_n_lines"] = len(sse)
            # Scrubbed line by line BEFORE packing: once compressed, a secret
            # echoed in the stream would be invisible to the record's scrub.
            scrub = self._out._scrub
            rec["sse_gzip_b64"] = pack_lines(
                [scrub(x if isinstance(x, str) else bytes(x).decode("utf-8", "replace"))
                 for x in sse])
        rec["raw"] = raw
        self._out.append(rec)
        return raw_id

    def batch_index(self, batch_id: str) -> dict[str, str]:
        """custom_id -> raw_id of the records already written for one batch."""
        return {r["custom_id"]: r["raw_id"] for r in iter_jsonl(self.path)
                if r.get("batch_id") == batch_id and r.get("custom_id") and r.get("raw_id")}


def atomic_write_text(path, text: str) -> None:
    """Replace ``path`` in one step (temp file, fsync, rename): a crash leaves
    either the old content or the new, never a truncated file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fsync_file(fh)
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:           # Windows: a scanner / indexer holds the file open
            if attempt == 9:
                raise
            time.sleep(0.2)


def move_aside(path, stamp: str) -> Path:
    """Rename ``path`` to ``<name>.<stamp>.bak`` -- never onto an existing file."""
    path = Path(path)
    target = path.with_name(f"{path.name}.{stamp}.bak")
    n = 1
    while target.exists():
        target = path.with_name(f"{path.name}.{stamp}-{n}.bak")
        n += 1
    path.rename(target)
    return target
