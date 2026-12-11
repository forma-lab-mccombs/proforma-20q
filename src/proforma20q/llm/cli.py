"""``proforma20q llm ...`` subcommands.

    proforma20q llm sample  [--processed DIR] [--out FILE]      # draw + fingerprint the sample
    proforma20q llm prompts                                     # verify the shipped prompt arms
    proforma20q llm run     --sample FILE --model ID [--dry-run] [--mode batch|sync]
    proforma20q llm score   --sample FILE --model ID [--compare F ...] [--against baselines]
    proforma20q llm cost    --model ID [--rates rates.yaml]
    proforma20q llm reparse --run-dir DIR [--all] [--resend-unparsed]   # re-extract from raw_responses.jsonl

Only ``run`` without ``--dry-run`` makes network calls (and spends money).
Everything a provider returns is kept verbatim in the run directory
(``raw_responses.jsonl``, ``batch_output__<id>.jsonl``); ``reparse`` re-reads
it offline after a parser fix.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_OUT = "results/llm"


def _sample_default(processed: str, tag: str | None) -> Path:
    from .sample import build_suffix
    return Path(DEFAULT_OUT) / f"llm_sample__{build_suffix(tag)}.csv"


def cmd_sample(args) -> int:
    from .sample import (
        CAMERA_READY_NOISE_FINGERPRINT,
        CAMERA_READY_SAMPLE_FINGERPRINT,
        SUBMISSION_SAMPLE_FINGERPRINT,
        check_fingerprint,
        draw_llm_sample,
        write_sample,
    )
    try:
        s = draw_llm_sample(args.processed, args.tag, n_firms=args.n_firms, seed=args.seed,
                            noise_n=args.noise_n)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else _sample_default(args.processed, args.tag)
    noise_out = out.with_name(out.stem + "__noise.csv")
    write_sample(s.sample, out)
    write_sample(s.noise, noise_out)
    print(f"Eligible pool: {s.pool_n_origins:,} origins over {s.pool_n_firms:,} firms")
    print(f"Sample: {len(s.sample):,} origins, {s.sample['gvkey'].nunique():,} firms "
          f"(var-block {s.params['min_block']}-{s.params['max_block']}, seed {s.params['seed']}) "
          f"-> {out}")
    print(f"  fingerprint {s.fingerprint}")
    print(f"Noise subset: {len(s.noise):,} origins (seed {s.params['noise_seed']}) -> {noise_out}")
    print(f"  fingerprint {s.noise_fingerprint}")
    default_design = (args.n_firms, args.seed, args.noise_n) == (133, 20260615, 200)
    if default_design:
        if (s.fingerprint == CAMERA_READY_SAMPLE_FINGERPRINT
                and s.noise_fingerprint == CAMERA_READY_NOISE_FINGERPRINT):
            print("MATCH: this is the pinned camera-ready LLM sample "
                  f"({CAMERA_READY_SAMPLE_FINGERPRINT}).")
        else:
            print("MISMATCH: the pinned camera-ready LLM sample is "
                  f"{CAMERA_READY_SAMPLE_FINGERPRINT} (noise {CAMERA_READY_NOISE_FINGERPRINT}). "
                  "Expected on a different Compustat vintage or a non-canonical build; runs on "
                  "this sample are not comparable to runs on the pinned one.")
    print("(The paper's LLM column used a different sample, drawn on the paper-submission build, "
          f"{SUBMISSION_SAMPLE_FINGERPRINT}; it cannot be regenerated from a camera-ready "
          "build.)")
    print("The sample files hold Compustat-derived firm identifiers: keep them out of git.")
    if args.expect_fingerprint and not check_fingerprint(s.fingerprint, args.expect_fingerprint):
        print(f"ERROR: fingerprint {s.fingerprint} != --expect-fingerprint "
              f"{args.expect_fingerprint}", file=sys.stderr)
        return 1
    return 0


def cmd_prompts(args) -> int:
    from .prompt import PROMPT_VERSIONS, verify_prompt
    ok = True
    for v in PROMPT_VERSIONS:
        r = verify_prompt(v)
        good = r["file_md5_ok"] and r["loaded_sha256_ok"]
        ok &= good
        print(f"  [{'OK' if good else 'FAIL'}] {v:<12} file md5 {r['file_md5']}  "
              f"loaded sha256 {r['loaded_sha256']}")
    return 0 if ok else 1


def _provider(args):
    from .providers import make_provider
    from .providers import looks_like_credential, plausible_header_name
    kw = dict(effort=args.effort, max_tokens=args.max_tokens, base_url=args.base_url,
              extra_headers=args.header or [], poll_secs=args.poll_secs,
              header_env=getattr(args, "header_env", None) or [],
              batch_route=getattr(args, "batch_route", None) or "auto")
    for h in args.header or []:
        if ":" not in h:                    # malformed: rejected below, and never echoed
            continue
        name = h.split(":", 1)[0].strip()
        if looks_like_credential(name) and plausible_header_name(name):
            # the name only, and only when it is plainly a header name: never the value
            print(f"  NOTE: --header {name} puts a credential on the command line, where any "
                  f"process listing on this machine shows it.\n        Prefer: "
                  f"--header-env \"{name}=NAME_OF_AN_ENVIRONMENT_VARIABLE\"", file=sys.stderr)
    if getattr(args, "openai_api", None):
        kw["api_mode"] = args.openai_api
    return make_provider(args.provider, args.model, **kw)


def cmd_run(args) -> int:
    from .archive import ArchiveError
    from .providers import ProviderError
    from .run import RunConfig, run
    try:
        provider = _provider(args)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    cfg = RunConfig(processed=args.processed, tag=args.tag, sample=args.sample, out=args.out,
                    prompt_version=args.prompt_version, industry=not args.no_industry,
                    present_in_q0=not args.any_history, expect_fingerprint=args.expect_fingerprint,
                    mode=args.mode, limit=args.limit, concurrency=args.concurrency,
                    dry_run=args.dry_run, overwrite=args.overwrite,
                    log_prompts=not args.no_log_prompts, wait=not args.no_wait,
                    retry_empty=args.retry_empty, break_lock=args.break_lock,
                    adopt_batch=args.adopt_batch,
                    clear_unsubmitted_batch=args.clear_unsubmitted_batch,
                    resubmit_failed_batch=tuple(args.resubmit_failed_batch or ()),
                    max_batch_requests=args.max_batch_requests)
    try:
        run(cfg, provider)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2
    except ProviderError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        if getattr(e, "batch_maybe_created", None):
            print("  The provider MAY have accepted that batch: it is recorded in batch.json as a "
                  "submission without an id,\n  and the next run stops until --adopt-batch or "
                  "--clear-unsubmitted-batch says what it is (see above).", file=sys.stderr)
            return 2
        print("  Nothing was billed for the request that failed; rerun the same command once "
              "fixed (answered origins are kept;\n  a batch already submitted stays recorded in "
              "batch.json and is collected, not resubmitted).", file=sys.stderr)
        return 2
    except ArchiveError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        print("  A provider response could not be written to disk, so the run stopped instead "
              "of sending\n  more requests it could not archive. Free the disk / fix the path "
              "and rerun the same command.", file=sys.stderr)
        return 1
    return 0


def cmd_reparse(args) -> int:
    if not _need_run_dir(args):
        return 2
    from .archive import RAW_RESPONSES
    from .run import RUN_META, reparse, run_dir_for
    run_dir = Path(args.run_dir) if args.run_dir else run_dir_for(args.out, args.prompt_version,
                                                                  args.model)
    if not (run_dir / RUN_META).exists():
        print(f"No run found at {run_dir} (missing {RUN_META}).", file=sys.stderr)
        return 2
    if not (run_dir / RAW_RESPONSES).exists():
        print(f"{run_dir} has no {RAW_RESPONSES} (a run made before raw payloads were "
              "archived): nothing to re-extract.")
        return 0
    out = reparse(run_dir, everything=args.all, resend_unparsed=args.resend_unparsed,
                  break_lock=args.break_lock)
    return 1 if out["still_unparsed"] else 0


def _need_run_dir(args) -> bool:
    if args.run_dir or args.model:
        return True
    print("pass --model (with --prompt-version/--out) or --run-dir", file=sys.stderr)
    return False


def cmd_score(args) -> int:
    if not _need_run_dir(args):
        return 2
    from .cost import summarize_cost
    from .run import RESPONSES, RUN_META, read_archive, run_dir_for
    from .sample import BuildPaths, read_sample
    from .score import build_forecast, forecast_name, load_sample_truth, score, write_llm_forecast

    run_dir = Path(args.run_dir) if args.run_dir else run_dir_for(args.out, args.prompt_version,
                                                                  args.model)
    if not (run_dir / RUN_META).exists():
        print(f"No run found at {run_dir} (missing {RUN_META}).", file=sys.stderr)
        return 2
    meta = json.loads((run_dir / RUN_META).read_text(encoding="utf-8"))
    try:
        df, report = build_forecast(run_dir, args.processed, args.tag, args.sample)
    except (FileNotFoundError, ValueError) as e:
        print(str(e), file=sys.stderr)
        return 2
    name = forecast_name(run_dir)
    fc_path = run_dir / f"{name}__predictions.parquet"
    if df.empty:
        print("No scoreable rows: nothing answered yet?", file=sys.stderr)
        print(json.dumps(report, indent=2))
        return 1
    write_llm_forecast(df, fc_path)
    print(f"Forecast: {report['n_rows']:,} rows from {report['n_origins_scored']:,}/"
          f"{report['n_sample']:,} origins -> {fc_path}")
    print(f"  dropped: {report['origins_dropped'] or 'none'}; truncated completions: "
          f"{report['n_truncated_completions']}")
    cost = summarize_cost(read_archive(run_dir / RESPONSES), meta["model"],
                          batch=meta.get("mode") == "batch", rates_path=args.rates,
                          max_tokens=meta.get("max_tokens"))   # priced per record by batch_id
    report["cost"] = cost
    _print_cost(cost)

    paths = BuildPaths.resolve(args.processed, args.tag)
    truth_path = Path(args.truth) if args.truth else paths.processed_dir / f"tabular_test__{paths.suffix}.parquet"
    if not truth_path.exists():
        print(f"Ground truth not found at {truth_path}; wrote the forecast but did not score.",
              file=sys.stderr)
        (run_dir / "score_report.json").write_text(json.dumps(report, indent=2, default=str),
                                                    encoding="utf-8")
        return 2
    # Every model on the leaderboard needs its own name: a second forecast under
    # a name already taken would silently replace (or be replaced by) the first.
    forecasts = {name: fc_path}
    named = [(Path(f).stem.replace("__predictions", ""), Path(f), "--compare")
             for f in args.compare or []]
    if args.against == "baselines":
        for b in ("naive", "fade", "elasticnet", "linear"):
            p = Path(args.baseline_dir) / f"{b}__predictions.parquet"
            if p.exists():
                named.append((b, p, "baseline"))
    for other, p, what in named:
        if other in forecasts:
            print(f"ERROR: two forecasts are both named {other!r}:\n    {forecasts[other]}\n"
                  f"    {p}  ({what})\n  One would silently replace the other on the leaderboard. "
                  "Rename the --compare file (its name is the\n  file name without "
                  "'__predictions.parquet'), or drop --against baselines.\n"
                  f"  The run's own forecast was written to {fc_path}; nothing was scored.",
                  file=sys.stderr)
            return 2
        forecasts[other] = p
    truth = load_sample_truth(truth_path, read_sample(args.sample))
    print(f"Truth: {len(truth):,} sample origins from {truth_path.name}")
    res = score(forecasts, truth)
    lb = res.leaderboard("r2")
    print("\n=== LLM-sample leaderboard (global pool) ===")
    print(lb.to_string(index=False))
    out_dir = Path(args.metrics_out) if args.metrics_out else run_dir / "metrics"
    res.write_csvs(out_dir)
    report["leaderboard"] = lb.to_dict("records")
    report["n_common"] = res.n_common
    report["invariant_ok"] = res.invariant_ok
    (run_dir / "score_report.json").write_text(json.dumps(report, indent=2, default=str),
                                                encoding="utf-8")
    print(f"\nMetrics -> {out_dir}; report -> {run_dir / 'score_report.json'}")
    return 0 if res.invariant_ok else 1


def _print_cost(c: dict) -> None:
    t = c["tokens"]
    print(f"Usage: {c['billed_calls']:,} billed call(s); input {t.get('input_tokens', 0):,}, "
          f"output {t.get('output_tokens', 0):,}, cache read {t.get('cache_read_input_tokens', 0):,}, "
          f"cache write {t.get('cache_creation_input_tokens', 0):,}")
    if c.get("reasoning_tokens") is not None:
        print(f"  reasoning tokens: {c['reasoning_tokens']:,} of the output tokens "
              f"(reported by {c['reasoning_tokens_calls']:,} call(s); billed as output, "
              "not priced separately)")
    if c["cost_usd"] is None:
        print(f"  cost: unknown -- {c['note']}")
    else:
        how = (f"x{c['multiplier']} of list" if c.get("multiplier") is not None
               else f"batch calls x{c['batch_discount']}, sync calls at list")
        print(f"  cost: ${c['cost_usd']:.2f} at {c['pricing']} rates ({how})"
              + (f"; ${c['cost_per_call_usd']:.4f}/call" if c["cost_per_call_usd"] else ""))
    if c.get("answered_without_usage"):
        print(f"  WARNING: {c['answered_without_usage']:,} answered call(s) have no recorded usage: "
              "their cost is NOT in the total above\n  (the replies are in raw_responses.jsonl; "
              "`llm reparse` may recover the usage once the parser reads them)")
    if c.get("near_max_tokens_calls"):
        print(f"  WARNING: {c['near_max_tokens_calls']} call(s) used >= 94% of max_tokens "
              "(possible truncation)")


def cmd_cost(args) -> int:
    if not _need_run_dir(args):
        return 2
    from .cost import summarize_cost
    from .run import RESPONSES, RUN_META, read_archive, run_dir_for
    run_dir = Path(args.run_dir) if args.run_dir else run_dir_for(args.out, args.prompt_version,
                                                                  args.model)
    if not (run_dir / RESPONSES).exists():
        print(f"No archive at {run_dir / RESPONSES}", file=sys.stderr)
        return 2
    meta = json.loads((run_dir / RUN_META).read_text(encoding="utf-8")) if (run_dir / RUN_META).exists() else {}
    model = meta.get("model") or args.model
    batch = (meta.get("mode") == "batch") if meta else args.mode == "batch"
    c = summarize_cost(read_archive(run_dir / RESPONSES), model, batch=batch,
                       rates_path=args.rates, max_tokens=meta.get("max_tokens"))
    _print_cost(c)
    return 0


def _run_dir_args(p, need_model: bool = True) -> None:
    p.add_argument("--model", required=need_model, help="model id, e.g. claude-opus-5-5 or gpt-5.5")
    p.add_argument("--prompt-version", default="unstructured", choices=["unstructured", "structured"])
    p.add_argument("--out", default=DEFAULT_OUT, help="root of the run directories")
    p.add_argument("--run-dir", default=None, help="explicit run directory (overrides --out/--model)")


def add_llm_parser(sub) -> None:
    llm = sub.add_parser("llm", help="evaluate an LLM on the LLM sample (sample/run/score)",
                         description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    lsub = llm.add_subparsers(dest="llm_command", required=True)

    s = lsub.add_parser("sample", help="draw the LLM evaluation sample from a build and fingerprint it")
    s.add_argument("--processed", default="data/processed")
    s.add_argument("--tag", default=None)
    s.add_argument("--out", default=None, help=f"sample CSV (default {DEFAULT_OUT}/llm_sample__<suffix>.csv)")
    s.add_argument("--n-firms", type=int, default=133)
    s.add_argument("--seed", type=int, default=20260615)
    s.add_argument("--noise-n", type=int, default=200)
    s.add_argument("--expect-fingerprint", default=None, help="exit 1 unless the sample hashes to this")
    s.set_defaults(func=cmd_sample)

    pr = lsub.add_parser("prompts", help="verify the shipped prompt arms against their pinned digests")
    pr.set_defaults(func=cmd_prompts)

    r = lsub.add_parser("run", help="query a model over the sample (resumable)")
    _run_dir_args(r)
    r.add_argument("--sample", required=True, help="sample CSV from `llm sample`")
    r.add_argument("--processed", default="data/processed")
    r.add_argument("--tag", default=None)
    r.add_argument("--provider", choices=["anthropic", "openai"], default=None,
                   help="default: inferred from the model id")
    r.add_argument("--effort", default="paper",
                   help="reasoning effort. 'paper' (default): anthropic=high, openai=medium -- "
                        "what the paper's runs effectively used; 'default': send none (model "
                        "default); or any level the provider accepts (low/medium/high/xhigh/max)")
    r.add_argument("--max-tokens", type=int, default=64000)
    r.add_argument("--mode", choices=["batch", "sync"], default="batch",
                   help="batch (default; native batch API, ~50%% cheaper, async) or sync")
    r.add_argument("--concurrency", type=int, default=1, help="sync mode: parallel requests")
    r.add_argument("--base-url", default=None,
                   help="API base URL, e.g. a gateway. Anthropic: the root WITHOUT /v1 "
                        "(default https://api.anthropic.com); OpenAI: INCLUDING /v1 "
                        "(default https://api.openai.com/v1)")
    r.add_argument("--header-env", action="append", default=None, metavar="NAME=ENV_VAR",
                   help="extra HTTP header whose VALUE is read from the environment variable "
                        "ENV_VAR, e.g. --header-env \"x-portkey-api-key=PORTKEY_API_KEY\" "
                        "(repeatable). The way to pass a gateway credential: it never appears "
                        "on the command line, and the value is never written to disk or printed")
    r.add_argument("--header", action="append", default=None,
                   help="extra HTTP header 'Name: value' (repeatable). For values that are not "
                        "secret: a command line is visible to every process on the machine -- "
                        "pass credentials with --header-env")
    r.add_argument("--openai-api", choices=["chat", "responses"], default=None,
                   help="OpenAI wire protocol (default chat; responses returns a reasoning summary)")
    r.add_argument("--batch-route", choices=["auto", "native", "portkey"], default="auto",
                   help="Anthropic batches: which HTTP routes carry the batch. native = "
                        "/v1/messages/batches (Anthropic's API); portkey = the Portkey gateway's "
                        "own batch API (/v1/batches, /v1/batches/{id}/output); auto (default) = "
                        "native, and with --base-url the results are read from the native route "
                        "or, failing that, from the gateway's. Recorded in run_meta.json and "
                        "batch.json")
    r.add_argument("--expect-fingerprint", default=None,
                   help="refuse to run unless the sample hashes to this (>= 8 hex chars)")
    r.add_argument("--limit", type=int, default=None, help="send at most N new origins this time")
    r.add_argument("--poll-secs", type=float, default=60.0)
    r.add_argument("--no-wait", action="store_true",
                   help="batch: submit and exit; a rerun with --no-wait checks each pending batch "
                        "ONCE and collects it if it has ended, else prints its status and exits 0")
    r.add_argument("--retry-empty", action="store_true",
                   help="also re-send origins the provider ANSWERED with no answer text (e.g. "
                        "max_tokens spent on reasoning); by default they are kept and not re-sent "
                        "(they were paid for; sending them again is billed again)")
    r.add_argument("--max-batch-requests", type=int, default=None, metavar="N",
                   help="batch: split the submission into batches of at most N requests "
                        "(default: one batch). Every batch is recorded in batch.json before the "
                        "next is sent; an interrupted submission never resubmits an accepted one")
    r.add_argument("--adopt-batch", default=None, metavar="BATCH_ID",
                   help="batch: a submission was sent but its id never saved (the run stops and "
                        "says so). After finding it in the provider's batch list, pass its id: it "
                        "is then polled and collected instead of resubmitted")
    r.add_argument("--clear-unsubmitted-batch", action="store_true",
                   help="batch: give up a submission that never got an id, after checking the "
                        "provider's batch list that it does NOT exist; its origins are submitted "
                        "again (billed again if it did exist). The entry is kept, marked cleared")
    r.add_argument("--resubmit-failed-batch", action="append", default=None, metavar="BATCH_ID",
                   help="batch: release a batch that yielded no (attributable) result -- e.g. "
                        "reported failed/expired/cancelled -- so its origins without an answer are "
                        "submitted (and billed) again. Repeatable. Never done automatically")
    r.add_argument("--break-lock", action="store_true",
                   help="take over this run directory's run.lock left by a process that is no "
                        "longer running (the lock's contents are printed). Never automatic")
    r.add_argument("--dry-run", action="store_true",
                   help="build every prompt and one example request; no network, no key needed")
    r.add_argument("--overwrite", action="store_true",
                   help="move an existing run with different settings aside and start fresh")
    r.add_argument("--no-industry", action="store_true", help="ablation: omit the FF48 industry line")
    r.add_argument("--any-history", action="store_true",
                   help="ablation: ask for items present anywhere in history, not just at Q0")
    r.add_argument("--no-log-prompts", action="store_true",
                   help="archive only each user message's sha, not its text")
    r.set_defaults(func=cmd_run)

    sc = lsub.add_parser("score", help="parse a run, write its forecast parquet, score it")
    _run_dir_args(sc, need_model=False)
    sc.add_argument("--sample", required=True)
    sc.add_argument("--processed", default="data/processed")
    sc.add_argument("--tag", default=None)
    sc.add_argument("--truth", default=None, help="explicit tabular_test truth parquet")
    sc.add_argument("--compare", nargs="*", default=None,
                    help="other forecast parquets to score on the same sample (e.g. Forma)")
    sc.add_argument("--against", choices=["baselines"], default=None)
    sc.add_argument("--baseline-dir", default="results/forecasts")
    sc.add_argument("--rates", default=None, help="YAML/JSON rate table overriding the defaults")
    sc.add_argument("--metrics-out", default=None)
    sc.set_defaults(func=cmd_score)

    co = lsub.add_parser("cost", help="dollar cost of a run from its recorded usage")
    _run_dir_args(co, need_model=False)
    co.add_argument("--rates", default=None)
    co.add_argument("--mode", choices=["batch", "sync"], default="batch",
                    help="pricing when the run has no run_meta.json")
    co.set_defaults(func=cmd_cost)

    rp = lsub.add_parser(
        "reparse",
        help="re-extract a run's replies from raw_responses.jsonl (no API call, no key)",
        description="Re-read the verbatim provider payloads of a run with the current parser "
                    "and append the result to responses.jsonl. Use after a parser fix, when "
                    "`llm run` / `llm score` reported answered-but-unparsed origins. Makes no "
                    "API call and deletes nothing. Exit 1 while any origin is still unparsed.")
    _run_dir_args(rp, need_model=False)
    rp.add_argument("--all", action="store_true",
                    help="re-extract every origin that has a raw payload, not only the "
                         "unparsed ones (appends a record where the extracted fields changed)")
    rp.add_argument("--resend-unparsed", action="store_true",
                    help="after inspecting the raw payloads: release origins the parser still "
                         "cannot read, so the next run sends them again (they are billed again)")
    rp.add_argument("--break-lock", action="store_true",
                    help="take over this run directory's run.lock left by a killed process")
    rp.set_defaults(func=cmd_reparse)
