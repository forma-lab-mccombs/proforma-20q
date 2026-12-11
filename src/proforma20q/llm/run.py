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
by ``llm reparse``). Only origins whose call failed (transport / API error,
errored / expired / canceled batch request) or whose reply is recognizably
empty are retried.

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


def answered(rec: dict) -> bool:
    """A record is an answer -- never re-sent -- when the provider replied:
    with text (truncated replies included), with a refusal, or with a payload
    the parser could not read (``unparsed``: the reply is in the raw archive).
    Transport/API errors and recognizably empty replies are retried by the
    next run."""
    return (bool(rec.get("completion")) or rec.get("stop_reason") == "refusal"
            or bool(rec.get("unparsed")))


def successful(records: list[dict]) -> dict[str, dict]:
    """custom_id -> the LAST answering record (see :func:`answered`).

    A later ``reparsed`` record of the same raw payload that is NOT an answer
    withdraws it: ``llm reparse`` found the payload empty after all (or the
    user released it with ``--resend-unparsed``), so the origin is sent again."""
    best: dict[str, dict] = {}
    for r in records:
        cid = r["custom_id"]
        if answered(r):
            best[cid] = r
        elif (r.get("reparsed") and cid in best and r.get("raw_id")
              and best[cid].get("raw_id") == r.get("raw_id")):
            del best[cid]
    return best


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
    wait: bool = True                  # batch: poll until done (False: submit and exit)
    max_polls: int | None = None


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
    return [b for b in sc["batches"] if not b.get("collected")]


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
    done = successful(read_archive(run_dir / RESPONSES))
    todo = [o for o in origins if o.custom_id not in done]
    if cfg.limit is not None:
        todo = todo[: cfg.limit]
    summary = {"run_dir": str(run_dir), "n_sample": len(sample), "n_prompted": len(origins),
               "skipped": skipped, "already_done": len(done), "n_todo": len(todo),
               "fingerprint": fp, "meta": meta}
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
                                      run_dir, cfg))
        else:
            raise ValueError(f"unknown mode {cfg.mode!r}")
    finally:
        provider.raw_sink = None
    after = successful(read_archive(run_dir / RESPONSES))
    summary["answered"] = sum(1 for o in origins if o.custom_id in after)
    summary["answered_unparsed"] = sum(1 for o in origins
                                       if after.get(o.custom_id, {}).get("unparsed"))
    print(f"  {summary['answered']:,}/{len(origins):,} origins answered "
          f"(archive: {run_dir / RESPONSES})")
    if summary["answered_unparsed"]:
        warn_unparsed(summary["answered_unparsed"], run_dir)
    if summary.get("batches_blocked"):
        raise SystemExit(_blocked_message(run_dir, summary["batches_blocked"]))
    return summary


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

    def tally(i: int, c: Completion, verb: str) -> None:
        nonlocal n_err
        n_err += c.text is None
        if c.unparsed:
            _note_unparsed(c, unparsed)
        if i % 25 == 0 or i == len(todo):
            print(f"    {i:,}/{len(todo):,} {verb} ({n_err} error(s))")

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
    return {"sync_errors": n_err, "sync_unparsed": len(unparsed)}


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
    out = {"n_ok": 0, "n_err": 0, "unparsed": [], "non_json": [], "unknown_id": []}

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
                continue
            c = provider.extract(cid, obj, batch=True, raw_id=raw_id)
            c.custom_id = cid
            archive.write(by_id[cid], c, batch_id=batch_id)
            if c.unparsed:
                _note_unparsed(c, out["unparsed"])
            count(c.text, c.unparsed)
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
        if b["n_unattributed"]:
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
        f"  To give up instead, set \"collected\": true on the batch in {run_dir / BATCH_SIDECAR};",
        "  the next run then resubmits every origin without an answer."]
    return "\n".join(lines)


def _run_batch(provider, system_prompt, todo, by_id, archive, raw_archive, run_dir, cfg) -> dict:
    sc = _load_sidecar(run_dir)
    out = {"batches_collected": 0}
    scrub = provider.scrub
    pending = _uncollected(sc)
    stale = [b for b in pending if not b.get("batch_id")]
    if stale:
        raise SystemExit(
            f"ERROR: {run_dir / BATCH_SIDECAR} records a batch submission that never got an id\n"
            f"  (started {stale[0].get('started_at')}): the process died between sending the batch\n"
            "  and saving its id, so the provider MAY have accepted it. Check your provider's batch\n"
            "  console; then delete that entry from batch.json (or add its \"batch_id\") and rerun.")
    if not pending:
        if not todo:
            print("  nothing to submit")
            return out
        # Persist a marker first: a crash between the provider accepting the
        # batch and the id being saved is then detectable (see above).
        marker = {"batch_id": None, "provider": provider.name, "model": provider.model,
                  "started_at": pd.Timestamp.now(tz="UTC").isoformat(), "collected": False,
                  "n_requests": len(todo)}
        if getattr(provider, "batch_route", None):
            marker["batch_route"] = provider.batch_route
        sc["batches"].append(marker)
        _save_sidecar(run_dir, sc, scrub)
        try:
            info = provider.submit_batch((o.custom_id, system_prompt, o.user_msg) for o in todo)
        except ProviderError:
            sc["batches"].remove(marker)        # the provider answered with a refusal:
            _save_sidecar(run_dir, sc, scrub)   # nothing was accepted
            raise
        marker.update(info)
        marker.update({"submitted_at": pd.Timestamp.now(tz="UTC").isoformat()})
        info = marker
        try:
            _save_sidecar(run_dir, sc, scrub)
        except BaseException:
            # The provider ACCEPTED the batch; its id must not die with us.
            print(f"\n  !!! batch {info.get('batch_id')} was ACCEPTED by the provider but its id "
                  f"could not be saved to {run_dir / BATCH_SIDECAR}.\n  !!! Put "
                  f"\"batch_id\": \"{info.get('batch_id')}\" on the pending entry there before "
                  "rerunning, or it will be paid for and never collected.\n")
            raise
        print(f"  submitted batch {info['batch_id']} ({info['n_requests']:,} requests); "
              f"sidecar {run_dir / BATCH_SIDECAR}")
        pending = [info]
    else:
        print(f"  resuming {len(pending)} uncollected batch(es) from {run_dir / BATCH_SIDECAR} "
              "(not resubmitting)")
    if not cfg.wait:
        print("  --no-wait: rerun the same command to poll and collect.")
        return out
    for b in pending:
        bid = b["batch_id"]
        files = _saved_outputs(run_dir, b)
        if files is None:
            status = provider.poll_batch(bid, max_polls=cfg.max_polls)
            if not provider.batch_done(status):
                print(f"  batch {bid} still running; rerun to collect.")
                continue
            problem = provider.batch_problem(status)
            # Save the provider's output to disk, verbatim, BEFORE parsing it;
            # then record where it is, so a rerun never downloads it again.
            names = provider.download_batch_outputs(bid, status, run_dir)
            b["output_files"] = names
            b["downloaded_at"] = pd.Timestamp.now(tz="UTC").isoformat()
            # Enough to fetch the results again by hand: the provider's final
            # status object, its file ids, and the URL each file came from.
            b["final_status"] = status
            for key in ("output_file_id", "error_file_id", "results_url"):
                if status.get(key):
                    b[key] = status[key]
            if getattr(provider, "batch_downloads", None):
                b["output_urls"] = dict(provider.batch_downloads)
            if problem:
                b["problem"] = problem
            _save_sidecar(run_dir, sc, scrub)
            files = [run_dir / n for n in names]
            if names:
                print(f"  batch {bid}: output saved to " + ", ".join(str(f) for f in files))
        else:
            problem = b.get("problem")
            print(f"  batch {bid}: output already on disk ("
                  + ", ".join(f.name for f in files) + "); parsing the saved file(s), no download")
        res = _collect(provider, bid, files, by_id, archive, raw_archive)
        n_ok, n_err, n_unp = res["n_ok"], res["n_err"], len(res["unparsed"])
        b["n_succeeded"], b["n_errored"], b["n_unparsed"] = n_ok, n_err, n_unp
        # Lines that are not a result of this run stay in the saved file, and
        # are counted here and in the run summary.
        n_bad = len(res["unattributed"])
        b["n_non_json_lines"], b["n_unknown_custom_id"] = len(res["non_json"]), len(res["unknown_id"])
        out["batch_non_json_lines"] = out.get("batch_non_json_lines", 0) + len(res["non_json"])
        out["batch_unknown_custom_id"] = out.get("batch_unknown_custom_id", 0) + len(res["unknown_id"])
        n_req = b.get("n_requests") or 0
        n_absent = n_req - res["n_results"] if n_req else None     # origins with no result line
        if (n_bad and (n_absent is None or n_absent > 0)) or \
                (n_req and not res["n_results"] and not problem):
            # Marking the batch collected would resubmit (and bill again) every
            # origin without a result -- but here that may be wrong: a line we
            # could not attribute may be one of their answers, or the download
            # holds no result at all for a batch the provider did not report
            # as failed. Leave it uncollected; a rerun re-parses the saved file.
            b["collect_blocked"] = {"n_unattributed": n_bad, "examples": res["unattributed"][:5],
                                    "n_results": res["n_results"],
                                    "at": pd.Timestamp.now(tz="UTC").isoformat()}
            _save_sidecar(run_dir, sc, scrub)
            out.setdefault("batches_blocked", []).append(
                {"batch_id": bid, "n_unattributed": n_bad, "examples": res["unattributed"][:3],
                 "n_results": res["n_results"], "n_requests": n_req,
                 "files": [f.name for f in files]})
            continue
        if n_bad:
            print(f"  WARNING: batch {bid}: {n_bad:,} line(s) of the saved output are not a result "
                  f"of this run ({len(res['non_json']):,} not JSON, {len(res['unknown_id']):,} with "
                  "an unknown custom_id);\n  every origin of the batch has its result, so they are "
                  "counted and left in the saved file.")
        b.pop("collect_blocked", None)
        b["collected"] = True
        b["collected_at"] = pd.Timestamp.now(tz="UTC").isoformat()
        _save_sidecar(run_dir, sc, scrub)
        out["batches_collected"] += 1
        if problem:
            out.setdefault("batch_problems", []).append(problem)
            print(scrub(f"  WARNING: batch {bid} did not complete normally: {problem}"))
        n_missing = b.get("n_requests", 0) - n_ok - n_err - n_unp
        print(f"  batch {bid}: {n_ok:,} answered, {n_err:,} errored"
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
           "raw_missing": 0, "orphans": 0}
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
               "stop_reason": c.stop_reason, "error": c.error}
        if c.unparsed:
            if was_unparsed and resend_unparsed:
                supersede(rec, completion=None, unparsed=False,
                          error=f"released for re-send by `llm reparse --resend-unparsed` "
                                f"(was: {rec.get('error')})")
                out["released_for_resend"] += 1
            elif was_unparsed:
                out["still_unparsed"] += 1
            continue
        if was_unparsed:
            supersede(rec, **new, unparsed=False)
            is_answer = bool(c.text) or c.stop_reason == "refusal"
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
