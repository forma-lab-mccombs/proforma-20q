"""The resumable LLM runner.

One run = one (prompt arm, model) pair over one sample. Its files live in
``<out>/<prompt_version>__<model>/``:

``run_meta.json``
    Everything that defines the run: provider, model, resolved effort and
    thinking parameters, max_tokens, base URL (never the key), prompt arm and
    the sha256 of the loaded system prompt, the sample fingerprint, package
    version. A resumed run must match it, so a forgotten flag can never append
    answers elicited under different settings onto the same archive.
``responses.jsonl``
    Append-only archive of every call: the fields EXTRACTED from the reply --
    completion, reasoning summary, usage, stop reason, error -- plus the user
    message (or only its sha with ``log_prompts=False``) and ``raw_id``, which
    points at the reply itself in ``raw_responses.jsonl``. Never truncated;
    ``score`` reads the last answering record per origin, and ``cost`` bills
    every call.
``raw_responses.jsonl``
    Append-only archive of every response body **as the provider sent it**
    (see :mod:`.archive`), written BEFORE anything is extracted from it. A
    parser bug or an unexpected response shape therefore cannot lose a
    paid-for answer: fix the parser and run ``proforma20q llm reparse``.
``batch_output__<batch_id>.jsonl`` (and OpenAI's ``batch_errors__<batch_id>.jsonl``)
    A finished batch's result file(s), downloaded verbatim and fsynced before
    a line is parsed. Collection reads the saved file, so a collection that
    was interrupted resumes from disk -- no second download, nothing written
    twice.
``batch.json``
    Sidecar of submitted batches (id, provider, request count, the saved
    output files, the provider's final status object, whether results were
    collected). A rerun polls an uncollected batch instead of resubmitting it
    -- no double spend.

Resuming is the default, and the rule is: **what the provider answered is
never sent again.** An origin is skipped when the model replied with text
(truncated replies included), with a refusal, or with a payload the parser
could not read (``unparsed`` -- kept verbatim, loudly reported, re-extracted
by ``llm reparse``), or with a well-formed reply holding no answer text
(``no_text``: e.g. the output budget spent on reasoning -- paid for, listed at
the end of the run, re-sent only with ``--retry-empty``). Only origins whose
call failed (transport / API error, errored / expired / canceled batch
request) are retried.

One process at a time works in a run directory (``run.lock``, see
:class:`RunLock`). A batch submission is never repeated automatically: if the
provider may have accepted it without its id being saved, the next run stops
until ``--adopt-batch`` / ``--clear-unsubmitted-batch`` says what it is; a
batch that yields no result is never marked collected on the strength of a
status alone (``--resubmit-failed-batch`` releases it).

Nothing in a run directory is ever deleted or truncated: the archives are
append-only (each record flushed and fsynced), ``--overwrite`` renames the
previous run's files to ``*.<stamp>.bak``, and ``batch.json`` /
``run_meta.json`` are replaced atomically. No file holds an API key or the
value of a credential-like header (:meth:`Provider.scrub`).
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .. import __version__
from .archive import (
    RAW_RESPONSES,
    ArchiveError,
    JsonlAppender,
    RawArchive,
    atomic_write_text,
    iter_jsonl,
    move_aside,
    unpack_lines,
    utc_now,
)
from .prompt import (
    DEFAULT_PROMPT_VERSION,
    OriginBuilder,
    PreparedOrigin,
    load_system_prompt,
    sha256_hex,
    short_sha,
)
from .providers import (
    NO_TEXT,
    STREAM_INCOMPLETE,
    STREAM_INTERRUPTED,
    UNPARSED,
    AnthropicProvider,
    Completion,
    Provider,
    ProviderError,
    accumulate_sse,
    make_provider,
)
from .sample import (
    CAMERA_READY_SAMPLE_FINGERPRINT,
    BuildPaths,
    check_fingerprint,
    origins_fingerprint,
    read_sample,
)

RESPONSES = "responses.jsonl"
BATCH_SIDECAR = "batch.json"
RUN_META = "run_meta.json"
DRY_RUN_REQUEST = "dry_run_request.json"
# Saved batch result files (and a download a killed process left unfinished).
BATCH_FILE_GLOBS = ("batch_output__*.jsonl", "batch_errors__*.jsonl", "batch_*__*.jsonl.part")
# A batch whose saved output holds fewer results than the provider reports
# processed is downloaded again this many times (one per run, each to a new
# file); after that the run stops and says so.
MAX_REDOWNLOADS = 1

# Run-meta keys that must agree for a resume to append to the same archive.
IDENTITY_KEYS = ("provider", "model", "effort", "thinking", "max_tokens", "api_mode",
                 "prompt_version", "system_prompt_sha256", "sample_fingerprint",
                 "industry", "present_in_q0", "build_suffix")


def sanitize(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_")


def run_dir_for(out_dir, prompt_version: str, model: str) -> Path:
    return Path(out_dir) / f"{prompt_version}__{sanitize(model)}"


def read_archive(path) -> list[dict]:
    """Every record of a JSONL archive; a torn last line (a killed run) is
    skipped."""
    return list(iter_jsonl(path))


def no_text_record(rec: dict) -> bool:
    """The provider answered with a well-formed reply holding no answer text
    (``no_text``; e.g. ``max_tokens`` spent on reasoning). A record written
    before that field existed is recognized by its error text (``legacy``,
    see :func:`legacy_no_text`)."""
    if rec.get("completion") or rec.get("unparsed") or rec.get("stop_reason") == "refusal":
        return False
    return bool(rec.get("no_text")) or legacy_no_text(rec)


def legacy_no_text(rec: dict) -> bool:
    return ("no_text" not in rec and not rec.get("completion")
            and str(rec.get("error") or "").startswith(NO_TEXT))


def answered(rec: dict, retry_empty: bool = False) -> bool:
    """A record is an answer -- never re-sent -- when the provider replied:
    with text (truncated replies included), with a refusal, with a payload the
    parser could not read (``unparsed``: the reply is in the raw archive), or
    with a well-formed reply holding no text (``no_text``: paid for; re-sent
    only with ``retry_empty``). Transport/API errors are retried by the next
    run."""
    return (bool(rec.get("completion")) or rec.get("stop_reason") == "refusal"
            or bool(rec.get("unparsed")) or (not retry_empty and no_text_record(rec)))


def successful(records: list[dict], retry_empty: bool = False) -> dict[str, dict]:
    """custom_id -> the LAST answering record (see :func:`answered`).

    A later ``reparsed`` record of the same raw payload that is NOT an answer
    withdraws it: ``llm reparse`` found the payload empty after all (or the
    user released it with ``--resend-unparsed``), so the origin is sent again."""
    best: dict[str, dict] = {}
    for r in records:
        cid = r["custom_id"]
        if answered(r, retry_empty):
            best[cid] = r
        elif (r.get("reparsed") and cid in best and r.get("raw_id")
              and best[cid].get("raw_id") == r.get("raw_id")):
            del best[cid]
    return best


LOCK_FILE = "run.lock"


class RunLock:
    """An exclusive lock on one run directory, held for a whole ``llm run``
    (sync or batch, ``--no-wait`` included) or ``llm reparse``: two processes
    appending to the same archives, or both submitting a batch, would bill
    twice. ``run.lock`` is created with ``O_CREAT | O_EXCL`` (atomic on
    Windows and POSIX), holds the owner's pid, host and start time, and is
    removed when the run ends. A lock left by a killed process is reported
    with its contents and is broken only with an explicit ``--break-lock``."""

    def __init__(self, run_dir, *, break_lock: bool = False, what: str = "llm run"):
        self.path = Path(run_dir) / LOCK_FILE
        self.break_lock = break_lock
        self.what = what
        self.token = None

    def __enter__(self):
        import os
        import socket
        import uuid
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.token = uuid.uuid4().hex
        body = json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "what": self.what,
                           "started_at": utc_now(), "token": self.token})
        for attempt in (1, 2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    held = self.path.read_text(encoding="utf-8", errors="replace")[:500]
                except OSError:
                    held = "(unreadable)"
                if self.break_lock and attempt == 1:
                    print(f"  --break-lock: breaking the lock on {self.path.parent} held by: {held}")
                    try:
                        os.remove(self.path)
                    except FileNotFoundError:
                        pass
                    continue
                raise SystemExit(
                    f"ERROR: {self.path.parent} is in use: {self.path} is held by\n    {held}\n"
                    "  Another `llm run` / `llm reparse` is working in this run directory; two at\n"
                    "  once could submit (and bill) the same origins twice. Wait for it to finish.\n"
                    "  If that process is NOT running any more (it was killed), rerun with "
                    "--break-lock.")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
            return self
        raise SystemExit(f"ERROR: could not take the lock {self.path}")  # pragma: no cover

    def __exit__(self, *exc):
        import os
        try:
            held = json.loads(self.path.read_text(encoding="utf-8"))
            if held.get("token") == self.token:
                os.remove(self.path)
        except (OSError, ValueError):
            pass
        return False


class Archive:
    """``responses.jsonl``: thread-safe, append-only; every record is flushed
    and fsynced before :meth:`write` returns."""

    def __init__(self, path: Path, meta: dict, log_prompts: bool, scrub=None):
        self.path = Path(path)
        self.meta = meta
        self.log_prompts = log_prompts
        self._out = JsonlAppender(self.path, scrub)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, origin: PreparedOrigin, c: Completion, batch_id: str | None = None,
              **extra) -> dict:
        rec = {
            "ts": utc_now(),
            "custom_id": origin.custom_id, "gvkey": origin.gvkey,
            "q0": origin.q0.strftime("%Y-%m-%d"), "max_horizon": origin.max_horizon,
            "provider": self.meta["provider"], "model": self.meta["model"],
            "effort": self.meta["effort"], "prompt_version": self.meta["prompt_version"],
            "system_prompt_sha": self.meta["system_prompt_sha"],
            "user_msg_sha": short_sha(origin.user_msg),
            "completion": c.text, "thinking": c.thinking, "usage": c.usage,
            "stop_reason": c.stop_reason, "error": c.error, "batch_id": batch_id,
            # The reply itself: raw_responses.jsonl, record `raw_id`.
            "raw_id": c.raw_id, "http_status": c.http_status, "unparsed": bool(c.unparsed),
            "no_text": bool(getattr(c, "no_text", False)),
        }
        rec.update(extra)
        if self.log_prompts:
            rec["user_msg"] = origin.user_msg
        self._out.append(rec)
        return rec

    def append(self, rec: dict) -> None:
        """Append an already-built record (``llm reparse``)."""
        self._out.append(rec)


@dataclass
class RunConfig:
    processed: str = "data/processed"
    tag: str | None = None
    sample: str = ""
    out: str = "results/llm"
    prompt_version: str = DEFAULT_PROMPT_VERSION
    industry: bool = True
    present_in_q0: bool = True
    expect_fingerprint: str | None = None
    mode: str = "batch"                # "batch" | "sync"
    limit: int | None = None
    concurrency: int = 1
    dry_run: bool = False
    overwrite: bool = False
    log_prompts: bool = True
    wait: bool = True                  # batch: poll until done (False: submit / check once, exit)
    max_polls: int | None = None
    retry_empty: bool = False          # re-send replies that were answered with no text
    break_lock: bool = False           # take over a run.lock left by a killed process
    adopt_batch: str | None = None     # put this id on a submission that never got one
    clear_unsubmitted_batch: bool = False   # give up a submission that never got an id
    resubmit_failed_batch: tuple = ()  # release these failed batches' origins for resubmission
    max_batch_requests: int | None = None   # split a submission into batches of at most N


def prepare_origins(paths: BuildPaths, sample: pd.DataFrame, *, industry: bool = True,
                    present_in_q0: bool = True, tuple_frame=None
                    ) -> tuple[list[PreparedOrigin], dict[str, int]]:
    builder = OriginBuilder(paths, sample["gvkey"].unique(), industry=industry,
                            present_in_q0=present_in_q0, tuple_frame=tuple_frame)
    origins: list[PreparedOrigin] = []
    skipped: dict[str, int] = {}
    for r in sample.itertuples(index=False):
        o, why = builder.prepare(r.gvkey, r.q0_date, int(r.max_horizon))
        if o is None:
            skipped[why] = skipped.get(why, 0) + 1
        else:
            origins.append(o)
    return origins, skipped


def build_meta(cfg: RunConfig, provider: Provider, system_prompt: str, fingerprint: str,
               n_sample: int) -> dict:
    d = provider.describe()
    return {
        **d,
        "api_mode": d.get("api_mode"),
        "thinking": d.get("thinking"),
        "prompt_version": cfg.prompt_version,
        "system_prompt_sha256": sha256_hex(system_prompt),
        "system_prompt_sha": short_sha(system_prompt),
        "sample_fingerprint": fingerprint,
        "sample_matches_camera_ready_pin": fingerprint == CAMERA_READY_SAMPLE_FINGERPRINT,
        "sample_n_origins": n_sample,
        "industry": cfg.industry,
        "present_in_q0": cfg.present_in_q0,
        "build_suffix": None,
        "mode": cfg.mode,
        "package_version": __version__,
    }


def _uncollected(sc: dict) -> list[dict]:
    """Batches still to collect. A submission that never got an id and was
    given up deliberately (``--clear-unsubmitted-batch``) is ``cleared``."""
    return [b for b in sc["batches"] if not b.get("collected") and not b.get("cleared")]


def _check_meta(run_dir: Path, meta: dict, overwrite: bool, dry_run: bool = False) -> bool:
    """Compare the settings with the archived run. Returns True when a
    ``run_meta.json`` exists and matches (so it is left untouched)."""
    p = run_dir / RUN_META
    if not p.exists():
        return False
    old = json.loads(p.read_text(encoding="utf-8"))
    diffs = {k: (old.get(k), meta.get(k)) for k in IDENTITY_KEYS if old.get(k) != meta.get(k)}
    if not diffs:
        return True
    if overwrite and _uncollected(_load_sidecar(run_dir)):
        ids = ", ".join(b.get("batch_id") or "<pending submit>"
                        for b in _uncollected(_load_sidecar(run_dir)))
        raise SystemExit(
            f"ERROR: {run_dir} has an uncollected batch ({ids}). Collect it first (rerun with\n"
            "  the ORIGINAL settings) before --overwrite; moving it aside would lose paid results.")
    if dry_run:
        lines = "\n".join(f"    {k}: archived={a!r} now={b!r}" for k, (a, b) in diffs.items())
        if not overwrite:
            raise SystemExit(f"ERROR: {run_dir} holds a run with different settings:\n{lines}\n"
                             "  A real run would refuse to append (pass --overwrite or another --out).")
        print(f"  DRY RUN: --overwrite would move the previous run's files aside:\n{lines}")
        return False
    if not overwrite:
        lines = "\n".join(f"    {k}: archived={a!r} now={b!r}" for k, (a, b) in diffs.items())
        raise SystemExit(
            f"ERROR: {run_dir} holds a run with different settings:\n{lines}\n"
            "  Appending would mix answers elicited under different settings. Use another\n"
            "  --out, or pass --overwrite to move the old files aside (they are kept,\n"
            "  renamed with a timestamp -- paid-for results are never deleted).")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    moved = [move_aside(f, stamp) for f in run_files(run_dir)]
    print(f"  --overwrite: moved the previous run's {len(moved)} file(s) aside (*.{stamp}*.bak); "
          "nothing was deleted")
    return False


def run_files(run_dir: Path) -> list[Path]:
    """Every file of a run that holds provider output or the state pointing at
    it: the two archives, the sidecar, the run meta and the saved batch
    outputs. ``--overwrite`` renames exactly these; nothing is ever deleted."""
    run_dir = Path(run_dir)
    files = [run_dir / n for n in (RESPONSES, RAW_RESPONSES, BATCH_SIDECAR, RUN_META)]
    for pattern in BATCH_FILE_GLOBS:
        files += sorted(run_dir.glob(pattern))
    return [f for f in dict.fromkeys(files) if f.exists()]


def _load_sidecar(run_dir: Path) -> dict:
    p = run_dir / BATCH_SIDECAR
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"batches": []}


def _save_sidecar(run_dir: Path, sc: dict, scrub=None) -> None:
    """Atomically (temp file, fsync, rename): the sidecar holds the ids of
    paid-for batches, so a crash must never leave it truncated."""
    text = json.dumps(sc, indent=2, default=str)
    atomic_write_text(run_dir / BATCH_SIDECAR, scrub(text) if scrub else text)


def dry_run_body(provider: Provider, system: str, user: str, custom_id: str) -> dict:
    if isinstance(provider, AnthropicProvider):
        return {"custom_id": custom_id, "params": provider.request_params(system, user)}
    return provider.batch_line(custom_id, system, user)


def run(cfg: RunConfig, provider: Provider, *, tuple_frame=None) -> dict:
    """Execute (or dry-run) one run; returns a summary dict."""
    sample = read_sample(cfg.sample)
    fp = origins_fingerprint(sample)
    print(f"Sample: {len(sample):,} origins, {sample['gvkey'].nunique():,} firms; "
          f"fingerprint {fp}")
    if not check_fingerprint(fp, cfg.expect_fingerprint):
        raise SystemExit(f"ERROR: sample fingerprint {fp} does not match --expect-fingerprint "
                         f"{cfg.expect_fingerprint}. Refusing to spend on a different sample.")
    if fp != CAMERA_READY_SAMPLE_FINGERPRINT:
        print(f"  NOTE: not the pinned camera-ready sample ({CAMERA_READY_SAMPLE_FINGERPRINT}); "
              "scores will not be comparable to runs on it.")

    system_prompt = load_system_prompt(cfg.prompt_version)
    meta = build_meta(cfg, provider, system_prompt, fp, len(sample))
    paths = BuildPaths.resolve(cfg.processed, cfg.tag)
    meta["build_suffix"] = paths.suffix
    print(f"Prompt arm: {cfg.prompt_version}  (loaded sha256 {meta['system_prompt_sha256'][:16]}...)")
    print(f"Provider: {meta['provider']}  model={meta['model']}  effort={meta['effort']}  "
          f"max_tokens={meta['max_tokens']}  mode={cfg.mode}"
          + (f"  thinking={meta['thinking']}" if meta.get("thinking") else ""))

    origins, skipped = prepare_origins(paths, sample, industry=cfg.industry,
                                       present_in_q0=cfg.present_in_q0, tuple_frame=tuple_frame)
    if skipped:
        print(f"  {sum(skipped.values())} origin(s) cannot be prompted on this build: {skipped}")

    run_dir = run_dir_for(cfg.out, cfg.prompt_version, provider.model)
    if cfg.max_batch_requests is not None and cfg.max_batch_requests < 1:
        raise SystemExit("ERROR: --max-batch-requests must be at least 1")
    if cfg.dry_run:                         # writes nothing but its example: no lock
        return _run_in_dir(cfg, provider, run_dir, meta, sample, fp, system_prompt, origins,
                           skipped)
    with RunLock(run_dir, break_lock=cfg.break_lock, what="llm run"):
        return _run_in_dir(cfg, provider, run_dir, meta, sample, fp, system_prompt, origins,
                           skipped)


def _run_in_dir(cfg, provider, run_dir, meta, sample, fp, system_prompt, origins, skipped) -> dict:
    # Settings check (and --overwrite's move-aside) BEFORE reading the archive:
    # after a move-aside nothing counts as answered any more.
    meta_matches = _check_meta(run_dir, meta, cfg.overwrite, dry_run=cfg.dry_run)
    pending = _uncollected(_load_sidecar(run_dir))
    if cfg.mode == "sync" and pending and not cfg.dry_run:
        ids = ", ".join(b.get("batch_id") or "<pending submit>" for b in pending)
        raise SystemExit(
            f"ERROR: {run_dir} has an uncollected batch ({ids}). Its origins would be sent\n"
            "  twice (billed twice). Collect it first: rerun with --mode batch.")
    by_id = {o.custom_id: o for o in origins}
    if meta_matches and not cfg.dry_run:
        # Replies that reached the raw archive but not responses.jsonl (the
        # process died in between) are answers too: adopt them, do not re-send.
        adopt_orphans(run_dir, provider, by_id, meta, cfg.log_prompts)
    done = successful(read_archive(run_dir / RESPONSES), retry_empty=cfg.retry_empty)
    todo = [o for o in origins if o.custom_id not in done]
    if cfg.limit is not None:
        todo = todo[: cfg.limit]
    summary = {"run_dir": str(run_dir), "n_sample": len(sample), "n_prompted": len(origins),
               "skipped": skipped, "already_done": len(done), "n_todo": len(todo),
               "fingerprint": fp, "meta": meta}
    if cfg.mode == "batch" and pending and not cfg.dry_run:
        # Nothing new is submitted while a batch is uncollected: these origins
        # are awaited from those batches (or sent by a later run), not sent now.
        # The requests sitting in those batches -- not `todo`, which --limit may cut.
        n_in_batches = sum(b.get("n_requests") or 0 for b in pending)
        print(f"  {len(origins):,} prompts; {len(done):,} already answered in {run_dir}; "
              f"{n_in_batches:,} without an answer yet, pending in {len(pending)} uncollected "
              "batch(es) -- nothing new is sent until they are collected")
    else:
        print(f"  {len(origins):,} prompts; {len(done):,} already answered in {run_dir}; "
              f"{len(todo):,} to send")

    if cfg.dry_run:
        n_chars = sum(len(o.user_msg) for o in todo) + len(system_prompt) * len(todo)
        summary["approx_input_tokens"] = n_chars // 4
        if todo:
            run_dir.mkdir(parents=True, exist_ok=True)
            body = dry_run_body(provider, system_prompt, todo[0].user_msg, todo[0].custom_id)
            (run_dir / DRY_RUN_REQUEST).write_text(provider.scrub(
                json.dumps({"meta": meta, "example_request": body}, indent=2, ensure_ascii=False)),
                encoding="utf-8")
            print(f"  DRY RUN: wrote one example request to {run_dir / DRY_RUN_REQUEST}")
        print(f"  DRY RUN: ~{n_chars // 4:,} input tokens (chars/4 estimate, system prompt "
              "counted per request before caching); no API call made.")
        return summary

    if todo or pending:
        provider.check_credentials()        # once, up front: no per-origin error spam
    run_dir.mkdir(parents=True, exist_ok=True)
    scrub = provider.scrub
    if not meta_matches:                    # a matching meta is left as first written
        atomic_write_text(run_dir / RUN_META, scrub(json.dumps(meta, indent=2)))
    archive = Archive(run_dir / RESPONSES, meta, cfg.log_prompts, scrub=scrub)
    raw_archive = RawArchive(run_dir / RAW_RESPONSES, meta, scrub=scrub)
    # Every response body goes to raw_responses.jsonl before it is parsed.
    provider.raw_sink = raw_archive.write
    try:
        if cfg.mode == "sync":
            summary.update(_run_sync(provider, system_prompt, todo, archive, cfg.concurrency))
        elif cfg.mode == "batch":
            summary.update(_run_batch(provider, system_prompt, todo, by_id, archive, raw_archive,
                                      run_dir, cfg, n_done=len(done)))
        else:
            raise ValueError(f"unknown mode {cfg.mode!r}")
    finally:
        provider.raw_sink = None
    after = successful(read_archive(run_dir / RESPONSES), retry_empty=cfg.retry_empty)
    summary["answered"] = sum(1 for o in origins if o.custom_id in after)
    summary["answered_unparsed"] = sum(1 for o in origins
                                       if after.get(o.custom_id, {}).get("unparsed"))
    no_text = [after[o.custom_id] for o in origins
               if o.custom_id in after and no_text_record(after[o.custom_id])]
    summary["answered_no_text"] = len(no_text)
    summary["answered_no_text_legacy"] = sum(1 for r in no_text if legacy_no_text(r))
    print(f"  {summary['answered']:,}/{len(origins):,} origins answered "
          f"(archive: {run_dir / RESPONSES})")
    if summary["answered_unparsed"]:
        warn_unparsed(summary["answered_unparsed"], run_dir)
    if no_text:
        warn_no_text(no_text)
    if cfg.retry_empty:
        records = read_archive(run_dir / RESPONSES)
        still = successful(records)                 # what counts as answered without the flag
        n_retry = sum(1 for o in origins if o.custom_id in still and o.custom_id not in after)
        if n_retry:
            print(f"  --retry-empty: {n_retry:,} origin(s) answered with no text are still without "
                  "an answer.")
    if summary.get("batches_blocked"):
        raise SystemExit(_blocked_message(run_dir, summary["batches_blocked"]))
    return summary


def warn_no_text(recs: list[dict], limit: int = 20) -> None:
    """List the origins answered with no answer text (paid; not re-sent)."""
    legacy = sum(1 for r in recs if legacy_no_text(r))
    print(f"  NOTE: {len(recs):,} origin(s) were ANSWERED with no answer text (e.g. the output "
          "budget went to reasoning).\n  They were paid for, the replies are kept verbatim in "
          f"{RAW_RESPONSES}, and they are NOT sent again:")
    for r in recs[:limit]:
        print(f"    {r.get('custom_id')}: stop_reason={r.get('stop_reason')!r} -- {r.get('error')}")
    if len(recs) > limit:
        print(f"    ... and {len(recs) - limit:,} more")
    if legacy:
        print(f"  {legacy:,} of them are records written before answered-with-no-text was recorded "
              "(no `no_text` field);\n  earlier versions re-sent such origins on every run, this "
              "one does not.")
    print("  To send them again (billed again): rerun with --retry-empty.")


def warn_unparsed(n: int, run_dir) -> None:
    run_dir = Path(run_dir)
    bar = "!" * 78
    print(f"\n{bar}\n"
          f"  WARNING: {n:,} origin(s) were ANSWERED by the provider, but the reply could not\n"
          "  be read (an unexpected response shape). They are recorded as answered-but-unparsed\n"
          "  and will NOT be sent again. The replies are on disk, verbatim, in\n"
          f"      {run_dir / RAW_RESPONSES}\n"
          "  Once the parser reads that shape, recover them without any API call:\n"
          f"      proforma20q llm reparse --run-dir \"{run_dir}\"\n"
          "  (to give up on them and have the next run send them again, add --resend-unparsed)\n"
          f"{bar}\n")


def _note_unparsed(c: Completion, shown: list) -> None:
    """One line per unparsed reply (the first five); the summary follows."""
    shown.append(c.custom_id)
    if len(shown) <= 5:
        print(f"    UNPARSED {c.custom_id}: {c.error}  [raw_id {c.raw_id}]")


def _run_sync(provider, system_prompt, todo, archive, concurrency) -> dict:
    n_err = 0
    unparsed: list = []

    def one(o: PreparedOrigin) -> Completion:
        try:
            c = provider.complete(system_prompt, o.user_msg, o.custom_id)
        except ArchiveError:
            raise                           # cannot write to disk: stop, do not keep sending
        except Exception as e:  # noqa: BLE001 - archived, then retried by a rerun
            status = getattr(e, "http_status", None) or getattr(e, "status_code", None)
            c = Completion(o.custom_id, error=f"{type(e).__name__}: {e}",
                           raw_id=getattr(e, "raw_id", None),
                           http_status=status if isinstance(status, int) else None)
        # Written by the caller that received the reply: with --concurrency, a
        # reply that lands while the run is being interrupted is still archived.
        archive.write(o, c)
        return c

    streams = {STREAM_INTERRUPTED: 0, STREAM_INCOMPLETE: 0}

    def tally(i: int, c: Completion, verb: str) -> None:
        nonlocal n_err
        n_err += c.text is None
        for k in streams:                   # sync streams recorded as failed calls
            streams[k] += bool(c.error and k in c.error)
        if c.unparsed:
            _note_unparsed(c, unparsed)
        if i % 25 == 0 or i == len(todo):
            print(f"    {i:,}/{len(todo):,} {verb} ({n_err} error(s))")

    try:
        _sync_loop(todo, one, tally, concurrency)
    finally:
        if streams[STREAM_INTERRUPTED]:
            print(f"  NOTE: {streams[STREAM_INTERRUPTED]:,} call(s) broke off AFTER output had begun; "
                  "they were NOT retried in this run (each may be billed for its partial output).\n"
                  f"  The partial streams are in {RAW_RESPONSES}; the next run sends these origins "
                  "again.")
        if streams[STREAM_INCOMPLETE]:
            print(f"  NOTE: {streams[STREAM_INCOMPLETE]:,} reply stream(s) ended without message_stop "
                  "(an incomplete stream): kept verbatim in\n"
                  f"  {RAW_RESPONSES}, recorded as failed calls, and sent again by the next run.")
    return {"sync_errors": n_err, "sync_unparsed": len(unparsed),
            "sync_stream_interrupted": streams[STREAM_INTERRUPTED],
            "sync_stream_incomplete": streams[STREAM_INCOMPLETE]}


def _sync_loop(todo, one, tally, concurrency) -> None:
    if concurrency <= 1:
        for i, o in enumerate(todo, 1):
            tally(i, one(o), "sent")
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(one, o) for o in todo]
            try:
                for i, f in enumerate(as_completed(futs), 1):
                    tally(i, f.result(), "done")
            except BaseException:
                for f in futs:              # send nothing more; in-flight replies
                    f.cancel()              # are archived by their own thread
                raise


def _iter_lines(path: Path):
    """``(line number, bytes)`` of a saved batch file, split on ``\\n`` only."""
    with Path(path).open("rb") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if line:
                yield n, line


def _collect(provider, batch_id, files, by_id, archive, raw_archive) -> dict:
    """Parse a finished batch FROM ITS SAVED FILES into the two archives.

    Idempotent per (batch, origin): a collection that was interrupted half-way
    is simply run again -- lines already in ``raw_responses.jsonl`` /
    ``responses.jsonl`` are not written (or billed) a second time. Each line
    reaches the raw archive before it is parsed. Lines that cannot be matched
    to an origin -- ``non_json`` (not a JSON line) and ``unknown_id`` (no
    ``custom_id`` of this run) -- are counted and stay in the saved file; the
    caller decides whether the batch can be marked collected. ``n_results``
    is the number of origins that have a result line."""
    have = {r["custom_id"]: r for r in read_archive(archive.path) if r.get("batch_id") == batch_id}
    raw_have = raw_archive.batch_index(batch_id)
    seen: set = set()
    out = {"n_ok": 0, "n_err": 0, "n_no_text": 0, "unparsed": [], "non_json": [],
           "unknown_id": []}

    def count(text, is_unparsed) -> None:
        out["n_ok" if text else "n_err"] += 0 if is_unparsed else 1

    for path in files:
        for lineno, line in _iter_lines(path):
            source = f"{Path(path).name}:{lineno}"
            try:
                obj = json.loads(line)
            except ValueError:
                obj = None
            cid = provider.batch_line_id(obj) if obj is not None else None
            if cid is None or cid not in by_id:
                out["non_json" if obj is None else "unknown_id"].append(source)
                if len(out["non_json"]) + len(out["unknown_id"]) <= 5:
                    print(f"    WARN: {source} cannot be matched to an origin ("
                          + ("not a JSON line" if obj is None else f"custom_id {cid!r}")
                          + "); kept in the saved file")
                continue
            if cid in seen:                 # e.g. in the output AND the error file: first wins
                continue
            seen.add(cid)
            raw_id = raw_have.get(cid)
            if raw_id is None:              # on disk, verbatim, before it is parsed
                raw_id = raw_archive.write(cid, obj, batch_id=batch_id, source=source,
                                           http_status=provider.batch_line_status(obj))
            if cid in have:
                if have[cid].get("unparsed"):
                    out["unparsed"].append(cid)
                count(have[cid].get("completion"), have[cid].get("unparsed"))
                out["n_no_text"] += no_text_record(have[cid])
                continue
            c = provider.extract(cid, obj, batch=True, raw_id=raw_id)
            c.custom_id = cid
            archive.write(by_id[cid], c, batch_id=batch_id)
            if c.unparsed:
                _note_unparsed(c, out["unparsed"])
            count(c.text, c.unparsed)
            out["n_no_text"] += bool(c.no_text)
    out["n_results"] = len(seen)
    out["unattributed"] = out["non_json"] + out["unknown_id"]
    return out


def _saved_outputs(run_dir: Path, b: dict) -> list[Path] | None:
    """The saved result files of a batch, when all of them are on disk."""
    names = b.get("output_files")
    if names is None:
        return None
    paths = [run_dir / n for n in names]
    return paths if all(p.exists() for p in paths) else None


def _blocked_message(run_dir: Path, blocked: list[dict]) -> str:
    lines = [f"ERROR: {len(blocked)} batch(es) could not be fully accounted for:"]
    for b in blocked:
        inc = b.get("incomplete")
        if inc:
            seen = (f"the provider reports {inc['n_processed_reported']:,} request(s) processed"
                    if inc["n_processed_reported"] is not None
                    else "its status reports no counts")
            lines.append(
                f"    batch {b['batch_id']}: the saved output ("
                + ", ".join(b["files"]) + f") holds a result line for only {b['n_results']:,} of "
                f"its {b['n_requests']:,} request(s) ({seen}): the download is INCOMPLETE.\n"
                "      The results that arrived were recorded; the missing origins are NOT "
                "resubmitted (they may have been answered and billed).\n"
                + ("      The next run downloads the results again, to a new file (the saved one "
                   "is kept)." if inc["retry_next"] else
                   f"      It is still incomplete after downloading again ({inc['redownloads']} "
                   "more time(s)). Check the batch in the provider's (or gateway's) console;\n"
                   "      the missing results may still be retrievable by hand. No further "
                   "download is attempted.")
                + ("" if inc["retry_next"] else
                   f"\n      To give up on the missing origins (submitted and billed again): "
                   f"--resubmit-failed-batch {b['batch_id']}"))
        elif b.get("problem") and not b["n_results"]:
            lines.append(f"    batch {b['batch_id']}: the provider reports \"{b['problem']}\" and "
                         f"returned no result for any of its {b['n_requests']:,} request(s) ("
                         + (", ".join(b["files"]) or "no output file") + ")")
        elif b["n_unattributed"]:
            lines.append(f"    batch {b['batch_id']}: {b['n_results']:,} of {b['n_requests']:,} "
                         f"origins have a result, and {b['n_unattributed']:,} result line(s) could "
                         "not be matched to an origin, e.g. " + ", ".join(b["examples"]))
        else:
            lines.append(f"    batch {b['batch_id']}: the output downloaded for its "
                         f"{b['n_requests']:,} request(s) holds no result at all ("
                         + (", ".join(b["files"]) or "no output file") + ")")
    lines += [
        "  What the provider returned is on disk, verbatim; nothing is lost and nothing was re-sent.",
        "  The batch is left UNCOLLECTED so its origins are not submitted (and billed) again.",
        "  - Unmatched lines: once the parser reads that shape, rerun the same command. It re-parses",
        "    the saved file(s): no download, no API call for that batch, nothing written twice.",
        "  - An empty or wrong download: rename the saved batch_output__<id>.jsonl (keep it) and",
        "    rerun the same command; the results are then fetched again.",
        "  - A batch the provider reports as failed / expired / cancelled: check it in the provider's",
        "    (or gateway's) console first -- a status alone is not proof that nothing was processed.",
        "  To give up on a batch and have its origins without an answer submitted (and billed) again,",
        "  rerun with --resubmit-failed-batch <batch id> (repeatable)."]
    return "\n".join(lines)


def _stale_message(run_dir: Path, stale: list[dict], provider) -> str:
    s = stale[0]
    when = s.get("started_at")
    err = f"\n  The submission failed with: {s['submit_error']}" if s.get("submit_error") else ""
    extra = (f"\n  Its input file was uploaded as {s['input_file_id']} (look for a batch made from it)."
             if s.get("input_file_id") else "")
    return (
        f"ERROR: {run_dir / BATCH_SIDECAR} records a batch submission that never got an id\n"
        f"  (started {when}, {s.get('n_requests')} request(s)): the request was sent but its id was "
        "never saved,\n  so the provider MAY have accepted it -- and will bill it."
        f"{err}{extra}\n"
        "  Nothing is resubmitted automatically. Check the batch list:\n"
        f"      {provider.batch_list_hint()}\n"
        f"  for a batch created at about {when} with {s.get('n_requests')} request(s). Then rerun the "
        "same command with\n"
        "      --adopt-batch <batch id>       if it is there (it is then polled and collected), or\n"
        "      --clear-unsubmitted-batch      if it is certainly NOT there (its origins are then\n"
        "                                     submitted again -- billed again if it did exist).")


def _now() -> str:
    return pd.Timestamp.now(tz="UTC").isoformat()


def _resolve_stale(sc: dict, run_dir: Path, provider, cfg, scrub) -> None:
    """Stop on a submission that never got an id, unless the user said what
    it is: ``--adopt-batch <id>`` or ``--clear-unsubmitted-batch``."""
    # A submission without an id -- or one adopted with an id the provider
    # then did not know (HTTP 404), which may be adopted again or cleared.
    stale = [b for b in _uncollected(sc) if not b.get("batch_id") or b.get("adopted_not_found")]
    known = {b.get("batch_id") for b in sc["batches"] if b.get("batch_id")}
    known |= {x for b in sc["batches"] for x in b.get("previous_adopted_ids", [])}
    if cfg.adopt_batch and cfg.adopt_batch in known and not stale:
        print(f"  --adopt-batch {cfg.adopt_batch}: already recorded in {BATCH_SIDECAR}")
        return
    if not stale:
        if cfg.adopt_batch or cfg.clear_unsubmitted_batch:
            raise SystemExit(f"ERROR: {run_dir / BATCH_SIDECAR} has no submission without an id; "
                             "--adopt-batch / --clear-unsubmitted-batch do not apply.")
        return
    if cfg.adopt_batch:
        if cfg.adopt_batch in known:
            raise SystemExit(f"ERROR: --adopt-batch {cfg.adopt_batch}: that id is already recorded "
                             f"in {run_dir / BATCH_SIDECAR} (for this or another submission); "
                             "not adopted.")
        s = stale[0]
        _verify_adoption(provider, s, cfg.adopt_batch, scrub, run_dir)
        if s.get("adopted_not_found"):
            s.setdefault("previous_adopted_ids", []).append(s["batch_id"])
            s.pop("adopted_not_found", None)
        s.update({"batch_id": cfg.adopt_batch, "adopted_at": _now(), "adopted_by": "--adopt-batch"})
        _save_sidecar(run_dir, sc, scrub)
        print(f"  --adopt-batch: the submission started {s.get('started_at')} is now batch "
              f"{cfg.adopt_batch}; it is polled and collected, not resubmitted")
        stale = stale[1:]
    elif cfg.clear_unsubmitted_batch:
        for s in stale:
            s.update({"cleared": True, "cleared_at": _now(), "cleared_by": "--clear-unsubmitted-batch"})
        _save_sidecar(run_dir, sc, scrub)
        print(f"  --clear-unsubmitted-batch: {len(stale)} submission(s) without an id given up (kept in "
              f"{BATCH_SIDECAR}, marked cleared); their origins are submitted again")
        stale = []
    if stale:
        raise SystemExit(_stale_message(run_dir, stale, provider))


ADOPT_MAX_AGE_AFTER_MARKER = pd.Timedelta(hours=24)
# The marker's time is the local clock's, the batch's the provider's: a clock that runs
# ahead must not make the right batch look older than its own submission.
ADOPT_CLOCK_SKEW_TOLERANCE = pd.Timedelta(minutes=15)


def _sibling_owner(run_dir: Path, bid: str) -> tuple[str | None, int]:
    """``(name of a sibling run directory whose batch.json holds ``bid``, number
    of sibling batch.json files read)``. The siblings are the other run
    directories under the same ``--out`` root: a batch id there belongs to
    another run, whatever its request count."""
    run_dir = Path(run_dir)
    n_read = 0
    root = run_dir.parent
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        p = d / BATCH_SIDECAR
        if d == run_dir or not p.is_file():
            continue
        try:
            batches = json.loads(p.read_text(encoding="utf-8")).get("batches", [])
        except (OSError, ValueError, AttributeError):
            continue
        n_read += 1
        for b in batches if isinstance(batches, list) else []:
            if isinstance(b, dict) and bid in [b.get("batch_id"), *b.get("previous_adopted_ids", [])]:
                return d.name, n_read
    return None, n_read


def _created_at(status: dict):
    """The batch's creation time (UTC Timestamp) when its status exposes one:
    an ISO string (Anthropic) or Unix seconds (OpenAI, gateways); else None."""
    v = status.get("created_at") if isinstance(status, dict) else None
    try:
        if isinstance(v, bool) or v is None:
            return None
        if isinstance(v, (int, float)):
            return pd.Timestamp(v, unit="s", tz="UTC")
        t = pd.Timestamp(str(v))
        return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    except (ValueError, TypeError, OverflowError):
        return None


def _verify_adoption(provider, s: dict, bid: str, scrub, run_dir=None) -> None:
    """Refuse to adopt a batch unless it plausibly is this submission's. Checked
    without network first: its id must not be in the ``batch.json`` of any
    sibling run directory under the same ``--out`` root. Then its status is read
    once: it must exist, hold as many requests as the submission (and, where the
    status says, the same endpoint / model), and -- where the status exposes a
    creation time -- have been created after this submission's marker was
    written (``started_at``) and not more than 24 hours after it. Prints what was
    compared."""
    refusal = ("\n  Not adopted; batch.json is unchanged. Pass the id of the batch made by that "
               "submission.")
    compared, sibling_note = [], None
    if run_dir is not None:
        owner, n_sib = _sibling_owner(run_dir, bid)
        if owner:
            raise SystemExit(f"ERROR: --adopt-batch {bid}: that id is recorded in the batch.json of "
                             f"another run directory under the same --out root ({owner}), so it "
                             "belongs to that run." + refusal)
        sibling_note = (f"not in the batch.json of {n_sib} other run director"
                        + ("y" if n_sib == 1 else "ies") + " under the same --out")
    try:
        st = provider.fetch_batch_status(bid)
    except ProviderError as e:
        raise SystemExit(scrub(f"ERROR: --adopt-batch {bid}: the provider did not return that "
                               f"batch ({e}).\n  Not adopted; batch.json is unchanged. Check the id "
                               "in the batch list.")) from None
    total = provider.batch_total_count(st)
    want = s.get("n_requests")
    ok = total is not None and total == want
    compared.append(f"requests: the batch has {total if total is not None else 'an unknown number'}, "
                    f"the submission had {want}")
    for key, mine in (("endpoint", getattr(provider, "endpoint", None)),
                      ("model", provider.model)):
        theirs = st.get(key)
        if theirs and mine:
            compared.append(f"{key}: {theirs!r} vs {mine!r}")
            ok = ok and theirs == mine
    if sibling_note:
        compared.append(sibling_note)
    created = _created_at(st)
    try:
        started = pd.Timestamp(s["started_at"]) if s.get("started_at") else None
    except (ValueError, TypeError):
        started = None
    if created is None or started is None:
        compared.append("created: the status gives no creation time, not compared")
    else:
        if started.tzinfo is None:
            started = started.tz_localize("UTC")
        within = (started - ADOPT_CLOCK_SKEW_TOLERANCE <= created
                  <= started + ADOPT_MAX_AGE_AFTER_MARKER)
        compared.append(f"created {created.isoformat()}, the submission started "
                        f"{started.isoformat()} (must be between 15 minutes before and 24 hours "
                        "after it started)")
        ok = ok and within
    print(f"  --adopt-batch {bid}: compared " + "; ".join(compared))
    if not ok:
        raise SystemExit(f"ERROR: --adopt-batch {bid} does not match the submission recorded in "
                         "batch.json (" + "; ".join(compared) + ")." + refusal)


def _submit(provider, system_prompt, chunk, sc, run_dir, scrub, part: str | None) -> dict:
    """Submit one batch. A marker is saved first, so a crash between the
    provider accepting the batch and its id being saved is detectable; it is
    removed only when the provider certainly accepted nothing."""
    marker = {"batch_id": None, "provider": provider.name, "model": provider.model,
              "started_at": _now(), "collected": False, "n_requests": len(chunk)}
    if part:
        marker["part"] = part
    if getattr(provider, "batch_route", None):
        marker["batch_route"] = provider.batch_route
    sc["batches"].append(marker)
    _save_sidecar(run_dir, sc, scrub)
    try:
        info = provider.submit_batch((o.custom_id, system_prompt, o.user_msg) for o in chunk)
    except BaseException as e:
        if getattr(e, "batch_maybe_created", None) is False:
            sc["batches"].remove(marker)        # certainly not accepted: nothing to collect
            _save_sidecar(run_dir, sc, scrub)
            raise
        # A 5xx, a timeout, an id-less 200, an interrupt: the provider MAY have
        # accepted it. Keep the marker; the next run stops until the user says
        # what it is (--adopt-batch / --clear-unsubmitted-batch).
        marker.update(getattr(e, "submit_info", None) or {})
        marker["submit_error"] = scrub(f"{type(e).__name__}: {e}")[:500]
        marker["submit_failed_at"] = _now()
        try:
            _save_sidecar(run_dir, sc, scrub)
        finally:
            print(scrub(_stale_message(run_dir, [marker], provider)))
        raise
    marker.update(info)
    marker["submitted_at"] = _now()
    try:
        _save_sidecar(run_dir, sc, scrub)
    except BaseException:
        # The provider ACCEPTED the batch; its id must not die with us.
        print(f"\n  !!! batch {marker.get('batch_id')} was ACCEPTED by the provider but its id "
              f"could not be saved to {run_dir / BATCH_SIDECAR}.\n  !!! Rerun with --adopt-batch "
              f"{marker.get('batch_id')}, or it will be paid for and never collected.\n")
        raise
    print(f"  submitted batch {marker['batch_id']} ({marker['n_requests']:,} requests"
          + (f", part {part}" if part else "") + f"); sidecar {run_dir / BATCH_SIDECAR}")
    return marker


def _run_batch(provider, system_prompt, todo, by_id, archive, raw_archive, run_dir, cfg,
               n_done: int = 0) -> dict:
    sc = _load_sidecar(run_dir)
    out = {"batches_collected": 0}
    scrub = provider.scrub
    _resolve_stale(sc, run_dir, provider, cfg, scrub)
    pending = _uncollected(sc)
    release = set(cfg.resubmit_failed_batch or ())
    if not pending:
        if not todo:
            print("  nothing to submit")
            return out
        n_collected = sum(1 for b in sc["batches"] if b.get("collected"))
        if n_collected:
            print(f"  NOTE: this run directory already has {n_collected:,} collected batch(es) and "
                  f"{n_done:,} answered origin(s);\n  about to submit {len(todo):,} NEW request(s) "
                  "(billed) for origins without an answer.")
        size = cfg.max_batch_requests or len(todo)
        chunks = [todo[i:i + size] for i in range(0, len(todo), size)]
        pending = []
        for k, chunk in enumerate(chunks, 1):
            part = f"{k}/{len(chunks)}" if len(chunks) > 1 else None
            pending.append(_submit(provider, system_prompt, chunk, sc, run_dir, scrub, part))
        if not cfg.wait:
            print("  --no-wait: rerun the same command (with --no-wait to check once and exit) "
                  "to poll and collect.")
            return out
    else:
        print(f"  resuming {len(pending)} uncollected batch(es) from {run_dir / BATCH_SIDECAR} "
              "(not resubmitting)" + ("; --no-wait: one status check each" if not cfg.wait else ""))
    max_polls = 1 if not cfg.wait else cfg.max_polls
    for b in pending:
        bid = b["batch_id"]
        files = _saved_outputs(run_dir, b)
        if files is None:
            try:
                status = provider.poll_batch(bid, max_polls=max_polls)
            except ProviderError as e:
                if e.http_status != 404 or not b.get("adopted_by"):
                    raise
                # An adopted id the provider does not know: the adoption was
                # wrong. Let it be corrected (or given up) explicitly.
                b["adopted_not_found"], b["adopt_failed_at"] = True, _now()
                _save_sidecar(run_dir, sc, scrub)
                raise SystemExit(
                    f"ERROR: batch {bid}, adopted with --adopt-batch, is not known to the provider "
                    "(HTTP 404). Nothing was resubmitted.\n  Find the right id in "
                    f"{provider.batch_list_hint()} and rerun with --adopt-batch <batch id>,\n"
                    "  or, if the submission certainly made no batch, with "
                    "--clear-unsubmitted-batch (its origins are then submitted again).") from None
            if not provider.batch_done(status):
                st = status.get("processing_status") or status.get("status")
                print(f"  batch {bid} still running (status {st!r}, "
                      f"{status.get('request_counts') or {}}); rerun to collect.")
                continue
            problem = provider.batch_problem(status)
            # The provider's final status object, verbatim, in the raw archive too.
            raw_archive.write(None, status, batch_id=bid, kind="batch_status",
                              outcome="final_status", http_status=200)
            # Save the provider's output to disk, verbatim, BEFORE parsing it;
            # then record where it is, so a rerun never downloads it again.
            try:
                names = provider.download_batch_outputs(bid, status, run_dir)
            except ProviderError:
                b["download_attempts"] = getattr(provider, "batch_download_attempts", {})
                if not (problem and bid in release):
                    _save_sidecar(run_dir, sc, scrub)
                    raise
                names = []                  # a failed batch with nothing to fetch: released below
            b["output_files"] = names
            b["downloaded_at"] = _now()
            # Enough to fetch the results again by hand: the provider's final
            # status object, its file ids, and the URL each file came from.
            b["final_status"] = status
            for key in ("output_file_id", "error_file_id", "results_url"):
                if status.get(key):
                    b[key] = status[key]
            if getattr(provider, "batch_downloads", None):
                b["output_urls"] = dict(provider.batch_downloads)
            if getattr(provider, "batch_download_attempts", None):
                # Every route tried, with its HTTP status: a fallback is on record.
                b["download_attempts"] = dict(provider.batch_download_attempts)
            if problem:
                b["problem"] = problem
            _save_sidecar(run_dir, sc, scrub)
            files = [run_dir / n for n in names]
            if names:
                print(f"  batch {bid}: output saved to " + ", ".join(str(f) for f in files))
        else:
            problem = b.get("problem")
            short = b.get("short_download") or {}
            if short and short.get("redownloads", 0) < MAX_REDOWNLOADS and b.get("final_status") \
                    and bid not in release:
                # The earlier download held fewer results than the provider
                # reports processed: fetch the results again, to a NEW file
                # (the earlier one is kept), and parse both.
                k = short.get("redownloads", 0) + 1
                print(f"  batch {bid}: the saved output was incomplete; downloading the results "
                      f"again (attempt {k + 1}, to a new file; the earlier file is kept)")
                names = provider.download_batch_outputs(bid, b["final_status"], run_dir,
                                                        suffix=f"redownload{k}")
                short["redownloads"] = k
                b["output_files"] = list(dict.fromkeys(list(b["output_files"]) + names))
                b.setdefault("redownloaded_at", []).append(_now())
                if getattr(provider, "batch_download_attempts", None):
                    b.setdefault("download_attempts", {}).update(provider.batch_download_attempts)
                _save_sidecar(run_dir, sc, scrub)
                files = [run_dir / n for n in b["output_files"]]
            else:
                print(f"  batch {bid}: output already on disk ("
                      + ", ".join(f.name for f in files) + "); parsing the saved file(s), no download")
        res = _collect(provider, bid, files, by_id, archive, raw_archive)
        n_ok, n_err, n_unp = res["n_ok"], res["n_err"], len(res["unparsed"])
        b["n_succeeded"], b["n_errored"], b["n_unparsed"] = n_ok, n_err, n_unp
        b["n_no_text"] = res["n_no_text"]
        # Lines that are not a result of this run stay in the saved file, and
        # are counted here and in the run summary.
        n_bad = len(res["unattributed"])
        b["n_non_json_lines"], b["n_unknown_custom_id"] = len(res["non_json"]), len(res["unknown_id"])
        out["batch_non_json_lines"] = out.get("batch_non_json_lines", 0) + len(res["non_json"])
        out["batch_unknown_custom_id"] = out.get("batch_unknown_custom_id", 0) + len(res["unknown_id"])
        n_req = b.get("n_requests") or 0
        n_absent = n_req - res["n_results"] if n_req else None     # origins with no result line
        # An incomplete download: every submitted request must be accounted
        # for by its OWN line (succeeded, errored, expired or canceled). An
        # origin with no line at all -- or a status reporting more requests
        # processed than the output holds lines for -- may well have been
        # answered and billed: never resubmit it on that evidence. (An
        # all-zero count is "unknown", see batch_processed_count.)
        processed = provider.batch_processed_count(b.get("final_status") or {})
        incomplete = bool(n_absent and n_absent > 0) or (
            processed is not None and processed > res["n_results"])
        b["n_processed_reported"] = processed
        blocked = ((n_bad and (n_absent is None or n_absent > 0))
                   or (n_req and not res["n_results"]) or incomplete)
        short_info = None
        if incomplete and res["n_results"] and not n_bad:
            short_info = b.setdefault("short_download", {"redownloads": 0})
            short_info.update({"n_results": res["n_results"], "n_processed_reported": processed,
                               "n_requests": n_req, "at": _now()})
        if blocked and bid in release:
            # The user looked and gave up on this batch: its origins without an
            # answer become eligible for resubmission (billed again).
            b["released_at"], b["released_by"] = _now(), "--resubmit-failed-batch"
            print(f"  --resubmit-failed-batch {bid}: released; its {max(n_absent or 0, 0):,} "
                  "origin(s) without a result are submitted (and billed) again by the next run")
        elif blocked:
            # Marking the batch collected would resubmit (and bill again) every
            # origin without a result -- but here that may be wrong: a line we
            # could not attribute may be one of their answers, or the download
            # holds no result at all (whatever status the provider or gateway
            # reports: a status alone is not proof nothing was processed).
            # Leave it uncollected; a rerun re-parses the saved file.
            b["collect_blocked"] = {"n_unattributed": n_bad, "examples": res["unattributed"][:5],
                                    "n_results": res["n_results"], "problem": problem,
                                    "at": _now()}
            _save_sidecar(run_dir, sc, scrub)
            if short_info:
                b["collect_blocked"]["incomplete_download"] = dict(short_info)
            out.setdefault("batches_blocked", []).append(
                {"batch_id": bid, "n_unattributed": n_bad, "examples": res["unattributed"][:3],
                 "n_results": res["n_results"], "n_requests": n_req, "problem": problem,
                 "files": [f.name for f in files],
                 "incomplete": ({"n_processed_reported": processed,
                                 "redownloads": short_info["redownloads"],
                                 "retry_next": short_info["redownloads"] < MAX_REDOWNLOADS}
                                if short_info else None)})
            continue
        if n_bad:
            print(f"  WARNING: batch {bid}: {n_bad:,} line(s) of the saved output are not a result "
                  f"of this run ({len(res['non_json']):,} not JSON, {len(res['unknown_id']):,} with "
                  "an unknown custom_id);\n  every origin of the batch has its result, so they are "
                  "counted and left in the saved file.")
        b.pop("collect_blocked", None)
        b["collected"] = True
        b["collected_at"] = _now()
        _save_sidecar(run_dir, sc, scrub)
        out["batches_collected"] += 1
        if problem:
            out.setdefault("batch_problems", []).append(problem)
            print(scrub(f"  WARNING: batch {bid} did not complete normally: {problem}"))
        n_missing = b.get("n_requests", 0) - n_ok - n_err - n_unp
        n_nt = res["n_no_text"]
        print(f"  batch {bid}: {n_ok:,} answered, {n_err - n_nt:,} errored"
              + (f", {n_nt:,} answered with NO text (kept, not re-sent)" if n_nt else "")
              + (f", {n_unp:,} answered but UNPARSED (kept, not re-sent)" if n_unp else "")
              + (f", {n_missing:,} with no result" if n_missing > 0 else "")
              + " (origins without an answer are resubmitted by the next run)")
    return out


# ---------------------------------------------------------------------------
# Re-extraction from the raw archive (no network)
# ---------------------------------------------------------------------------
def extract_raw(provider: Provider, raw_rec: dict) -> Completion:
    """The Completion of one ``raw_responses.jsonl`` record, re-extracted with
    the CURRENT parser. A sync call archived with its event stream is
    re-accumulated from the stream. Never raises; makes no network call."""
    batch = raw_rec.get("kind") == "batch"
    raw = raw_rec.get("raw")
    cid, raw_id, status = raw_rec.get("custom_id"), raw_rec.get("raw_id"), raw_rec.get("http_status")
    if not batch and raw_rec.get("sse_gzip_b64"):
        try:
            raw = accumulate_sse(unpack_lines(raw_rec["sse_gzip_b64"]))
        except Exception as e:  # noqa: BLE001 - still unreadable: stays unparsed
            return Completion(cid, unparsed=True, raw_id=raw_id, http_status=status,
                              error=f"{UNPARSED}: could not read the event stream: "
                                    f"{type(e).__name__}: {e}")
    c = provider.extract(cid, raw, batch=batch, http_status=status, raw_id=raw_id)
    c.custom_id = cid
    return c


def _is_final_sync_reply(raw_rec: dict) -> bool:
    return (raw_rec.get("kind") == "sync" and raw_rec.get("outcome") == "final"
            and raw_rec.get("http_status") == 200)


def adopt_orphans(run_dir, provider: Provider, by_id: dict, meta: dict, log_prompts: bool) -> int:
    """Write the ``responses.jsonl`` record of every sync reply that is in the
    raw archive but has none (the process died between the two appends, or
    was interrupted with replies in flight). They were paid for and are on
    disk, so they are extracted now instead of being requested again."""
    run_dir = Path(run_dir)
    raw_path = run_dir / RAW_RESPONSES
    if not raw_path.exists():
        return 0
    referenced = {r.get("raw_id") for r in iter_jsonl(run_dir / RESPONSES) if r.get("raw_id")}
    archive = Archive(run_dir / RESPONSES, meta, log_prompts, scrub=provider.scrub)
    n = 0
    for raw_rec in iter_jsonl(raw_path):
        if (not _is_final_sync_reply(raw_rec) or raw_rec.get("raw_id") in referenced
                or raw_rec.get("custom_id") not in by_id):
            continue
        archive.write(by_id[raw_rec["custom_id"]], extract_raw(provider, raw_rec), adopted=True)
        n += 1
    if n:
        print(f"  adopted {n:,} reply(ies) found in {raw_path.name} without a record in "
              f"{RESPONSES} (an interrupted run); they are not sent again")
    return n


_EXTRACTED = ("completion", "thinking", "usage", "stop_reason", "error")


def reparse(run_dir, provider: Provider | None = None, *, everything: bool = False,
            resend_unparsed: bool = False, break_lock: bool = False) -> dict:
    """See :func:`_reparse`. Appends to the run's archive, so it holds the run
    directory's lock (:class:`RunLock`) while it works."""
    with RunLock(run_dir, break_lock=break_lock, what="llm reparse"):
        return _reparse(run_dir, provider, everything=everything, resend_unparsed=resend_unparsed)


def _reparse(run_dir, provider: Provider | None = None, *, everything: bool = False,
             resend_unparsed: bool = False) -> dict:
    """Re-extract a run's replies from ``raw_responses.jsonl`` with the current
    parser -- after a parser fix -- and append the result to ``responses.jsonl``.
    **Never calls an API**, needs no key and no build; nothing is rewritten or
    deleted (superseding records are appended, pointing at the same ``raw_id``).

    By default only origins recorded as answered-but-unparsed are re-extracted:

    * the parser now finds text (or a refusal) -> the origin is answered;
    * the parser now recognizes an empty reply or an error -> the origin is
      released, and the next run sends it again;
    * still unreadable -> left as it is (never re-sent), unless
      ``resend_unparsed``: then it is released -- the explicit, manual way to
      give up on a reply after looking at it.

    ``everything=True`` re-extracts every origin's current record that has a
    raw payload and appends a record where the extracted fields changed (a
    parser fix that changes text, reasoning or usage). It never replaces a
    record that has text with one that has none.
    """
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / RUN_META).read_text(encoding="utf-8"))
    if provider is None:
        provider = make_provider(meta["provider"], meta["model"],
                                 max_tokens=meta.get("max_tokens") or 1024,
                                 api_mode=meta.get("api_mode") or "chat")
    records = read_archive(run_dir / RESPONSES)
    best = successful(records)
    current = {r["custom_id"]: r for r in records}          # last record per origin ...
    current.update(best)                                     # ... or its answering one
    n_unparsed = sum(1 for r in current.values() if r.get("unparsed"))
    targets = {r["raw_id"]: r for r in current.values()
               if r.get("raw_id") and (everything or r.get("unparsed"))}
    referenced = {r.get("raw_id") for r in records if r.get("raw_id")}
    out = {"run_dir": str(run_dir), "unparsed_before": n_unparsed, "recovered": 0,
           "released_for_resend": 0, "still_unparsed": 0, "changed": 0, "unchanged": 0,
           "raw_missing": 0, "orphans": 0, "no_text": 0}
    archive = Archive(run_dir / RESPONSES, meta, True, scrub=provider.scrub)

    def supersede(rec: dict, **fields) -> None:
        archive.append({**rec, **fields, "ts": utc_now(), "reparsed": True,
                        "reparsed_from_ts": rec.get("ts")})

    for raw_rec in iter_jsonl(run_dir / RAW_RESPONSES):       # streamed: it can be large
        rid = raw_rec.get("raw_id")
        rec = targets.pop(rid, None)
        if rec is None:
            out["orphans"] += _is_final_sync_reply(raw_rec) and rid not in referenced
            continue
        if raw_rec.get("outcome", "final") != "final":
            continue                                  # an error response: nothing to extract
        was_unparsed = bool(rec.get("unparsed"))
        c = extract_raw(provider, raw_rec)
        new = {"completion": c.text, "thinking": c.thinking, "usage": c.usage,
               "stop_reason": c.stop_reason, "error": c.error, "no_text": bool(c.no_text)}
        if c.unparsed:
            if was_unparsed and resend_unparsed:
                supersede(rec, completion=None, unparsed=False, no_text=False,
                          error=f"released for re-send by `llm reparse --resend-unparsed` "
                                f"(was: {rec.get('error')})")
                out["released_for_resend"] += 1
            elif was_unparsed:
                out["still_unparsed"] += 1
            continue
        if was_unparsed:
            supersede(rec, **new, unparsed=False)
            is_answer = bool(c.text) or c.stop_reason == "refusal"
            if c.no_text:
                out["no_text"] += 1           # answered, no text: kept (llm run --retry-empty re-sends)
            else:
                out["recovered" if is_answer else "released_for_resend"] += 1
        elif all(rec.get(k) == new[k] for k in _EXTRACTED):
            out["unchanged"] += 1
        elif rec.get("completion") and not c.text:
            out["unchanged"] += 1                     # never trade text for none
        else:
            supersede(rec, **new, unparsed=False)
            out["changed"] += 1
    out["raw_missing"] = sum(1 for r in targets.values() if r.get("unparsed"))
    out["still_unparsed"] += out["raw_missing"]

    print(f"Reparse {run_dir}: {n_unparsed:,} answered-but-unparsed origin(s)"
          + (f"; re-extracted every record with a raw payload ({out['changed']:,} changed, "
             f"{out['unchanged']:,} unchanged)" if everything else ""))
    if out["no_text"]:
        print(f"  answered with no text: {out['no_text']:,} (kept, not re-sent; `llm run "
              "--retry-empty` sends them again)")
    print(f"  recovered: {out['recovered']:,}; released for re-send: "
          f"{out['released_for_resend']:,}; still unparsed (not re-sent): "
          f"{out['still_unparsed']:,}")
    if out["raw_missing"]:
        print(f"  WARNING: {out['raw_missing']:,} unparsed record(s) have no entry in "
              f"{RAW_RESPONSES}")
    if out["orphans"]:
        print(f"  NOTE: {out['orphans']:,} reply(ies) in {RAW_RESPONSES} have no record in "
              f"{RESPONSES}; the next `llm run` adopts them before sending anything")
    if out["still_unparsed"] and not resend_unparsed:
        print("  The parser still cannot read those replies. They stay on disk and are not "
              "re-sent;\n  after inspecting them, `--resend-unparsed` releases them for the "
              "next run.")
    return out
