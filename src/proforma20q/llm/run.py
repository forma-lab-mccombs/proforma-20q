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
    Append-only archive of every call: verbatim completion, reasoning summary,
    usage, stop reason, error, the user message (or only its sha with
    ``log_prompts=False``). Never truncated; ``score`` reads the last successful
    record per origin, and ``cost`` bills every record.
``batch.json``
    Sidecar of submitted batches (id, provider, request count, whether results
    were collected). A rerun polls an uncollected batch instead of resubmitting
    it -- no double spend.

Resuming is the default: origins the model answered (with text -- truncated
replies included -- or with a refusal) are skipped and never re-sent; origins
whose call errored or came back empty are retried.
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .. import __version__
from .prompt import (
    DEFAULT_PROMPT_VERSION,
    OriginBuilder,
    PreparedOrigin,
    load_system_prompt,
    sha256_hex,
    short_sha,
)
from .providers import AnthropicProvider, Completion, Provider, ProviderError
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

# Run-meta keys that must agree for a resume to append to the same archive.
IDENTITY_KEYS = ("provider", "model", "effort", "thinking", "max_tokens", "api_mode",
                 "prompt_version", "system_prompt_sha256", "sample_fingerprint",
                 "industry", "present_in_q0", "build_suffix")


def sanitize(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_")


def run_dir_for(out_dir, prompt_version: str, model: str) -> Path:
    return Path(out_dir) / f"{prompt_version}__{sanitize(model)}"


def read_archive(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn last line from a killed run
    return out


def answered(rec: dict) -> bool:
    """A record is an answer -- never re-sent -- when the model replied: with
    text (truncated replies included) or with a refusal. Transport/API errors
    and empty replies are retried by the next run."""
    return bool(rec.get("completion")) or rec.get("stop_reason") == "refusal"


def successful(records: list[dict]) -> dict[str, dict]:
    """custom_id -> the LAST answering record (see :func:`answered`)."""
    best: dict[str, dict] = {}
    for r in records:
        if answered(r):
            best[r["custom_id"]] = r
    return best


class Archive:
    """Thread-safe append-only JSONL writer."""

    def __init__(self, path: Path, meta: dict, log_prompts: bool):
        self.path = path
        self.meta = meta
        self.log_prompts = log_prompts
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, origin: PreparedOrigin, c: Completion, batch_id: str | None = None) -> None:
        rec = {
            "ts": pd.Timestamp.now(tz="UTC").isoformat(),
            "custom_id": origin.custom_id, "gvkey": origin.gvkey,
            "q0": origin.q0.strftime("%Y-%m-%d"), "max_horizon": origin.max_horizon,
            "provider": self.meta["provider"], "model": self.meta["model"],
            "effort": self.meta["effort"], "prompt_version": self.meta["prompt_version"],
            "system_prompt_sha": self.meta["system_prompt_sha"],
            "user_msg_sha": short_sha(origin.user_msg),
            "completion": c.text, "thinking": c.thinking, "usage": c.usage,
            "stop_reason": c.stop_reason, "error": c.error, "batch_id": batch_id,
        }
        if self.log_prompts:
            rec["user_msg"] = origin.user_msg
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)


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
    for name in (RESPONSES, BATCH_SIDECAR, RUN_META):
        f = run_dir / name
        if f.exists():
            f.rename(f.with_name(f"{name}.{stamp}.bak"))
    print(f"  --overwrite: moved the previous run's files aside (*.{stamp}.bak)")
    return False


def _load_sidecar(run_dir: Path) -> dict:
    p = run_dir / BATCH_SIDECAR
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"batches": []}


def _save_sidecar(run_dir: Path, sc: dict) -> None:
    (run_dir / BATCH_SIDECAR).write_text(json.dumps(sc, indent=2), encoding="utf-8")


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
            (run_dir / DRY_RUN_REQUEST).write_text(
                json.dumps({"meta": meta, "example_request": body}, indent=2, ensure_ascii=False),
                encoding="utf-8")
            print(f"  DRY RUN: wrote one example request to {run_dir / DRY_RUN_REQUEST}")
        print(f"  DRY RUN: ~{n_chars // 4:,} input tokens (chars/4 estimate, system prompt "
              "counted per request before caching); no API call made.")
        return summary

    if todo or pending:
        provider.check_credentials()        # once, up front: no per-origin error spam
    run_dir.mkdir(parents=True, exist_ok=True)
    if not meta_matches:                    # a matching meta is left as first written
        (run_dir / RUN_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    archive = Archive(run_dir / RESPONSES, meta, cfg.log_prompts)
    by_id = {o.custom_id: o for o in origins}

    if cfg.mode == "sync":
        summary.update(_run_sync(provider, system_prompt, todo, archive, cfg.concurrency))
    elif cfg.mode == "batch":
        summary.update(_run_batch(provider, system_prompt, todo, by_id, archive, run_dir, cfg))
    else:
        raise ValueError(f"unknown mode {cfg.mode!r}")
    after = successful(read_archive(run_dir / RESPONSES))
    summary["answered"] = sum(1 for o in origins if o.custom_id in after)
    print(f"  {summary['answered']:,}/{len(origins):,} origins answered "
          f"(archive: {run_dir / RESPONSES})")
    return summary


def _run_sync(provider, system_prompt, todo, archive, concurrency) -> dict:
    n_err = 0

    def one(o: PreparedOrigin) -> Completion:
        try:
            return provider.complete(system_prompt, o.user_msg, o.custom_id)
        except Exception as e:  # noqa: BLE001 - archived, then retried by a rerun
            return Completion(o.custom_id, error=f"{type(e).__name__}: {e}")

    if concurrency <= 1:
        results = ((o, one(o)) for o in todo)
        for i, (o, c) in enumerate(results, 1):
            archive.write(o, c)
            n_err += c.text is None
            if i % 25 == 0 or i == len(todo):
                print(f"    {i:,}/{len(todo):,} sent ({n_err} error(s))")
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = {ex.submit(one, o): o for o in todo}
            for i, f in enumerate(as_completed(futs), 1):
                c = f.result()
                archive.write(futs[f], c)
                n_err += c.text is None
                if i % 25 == 0 or i == len(todo):
                    print(f"    {i:,}/{len(todo):,} done ({n_err} error(s))")
    return {"sync_errors": n_err}


def _collect(provider, status, batch_id, by_id, archive) -> tuple[int, int]:
    n_ok = n_err = 0
    # A collect interrupted half-way leaves some of this batch's results in the
    # archive already; never write (or bill) a (batch, origin) result twice.
    have = {r["custom_id"] for r in read_archive(archive.path) if r.get("batch_id") == batch_id}
    for c in provider.iter_batch_results(status):
        o = by_id.get(c.custom_id)
        if o is None:
            print(f"    WARN: result for unknown custom_id {c.custom_id!r} skipped")
            continue
        if c.custom_id in have:
            continue
        have.add(c.custom_id)
        archive.write(o, c, batch_id=batch_id)
        if c.text is None:
            n_err += 1
        else:
            n_ok += 1
    return n_ok, n_err


def _run_batch(provider, system_prompt, todo, by_id, archive, run_dir, cfg) -> dict:
    sc = _load_sidecar(run_dir)
    out = {"batches_collected": 0}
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
        sc["batches"].append(marker)
        _save_sidecar(run_dir, sc)
        try:
            info = provider.submit_batch((o.custom_id, system_prompt, o.user_msg) for o in todo)
        except ProviderError:
            sc["batches"].remove(marker)        # the provider answered with a refusal:
            _save_sidecar(run_dir, sc)          # nothing was accepted
            raise
        marker.update(info)
        marker.update({"submitted_at": pd.Timestamp.now(tz="UTC").isoformat()})
        info = marker
        _save_sidecar(run_dir, sc)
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
        status = provider.poll_batch(b["batch_id"], max_polls=cfg.max_polls)
        if not provider.batch_done(status):
            print(f"  batch {b['batch_id']} still running; rerun to collect.")
            continue
        problem = provider.batch_problem(status)
        n_ok, n_err = _collect(provider, status, b["batch_id"], by_id, archive)
        b["collected"] = True
        b["collected_at"] = pd.Timestamp.now(tz="UTC").isoformat()
        b["n_succeeded"], b["n_errored"] = n_ok, n_err
        if problem:
            b["problem"] = problem
        _save_sidecar(run_dir, sc)
        out["batches_collected"] += 1
        if problem:
            out.setdefault("batch_problems", []).append(problem)
            print(f"  WARNING: batch {b['batch_id']} did not complete normally: {problem}")
        n_missing = b.get("n_requests", 0) - n_ok - n_err
        print(f"  batch {b['batch_id']}: {n_ok:,} answered, {n_err:,} errored"
              + (f", {n_missing:,} with no result" if n_missing > 0 else "")
              + " (origins without an answer are resubmitted by the next run)")
    return out
