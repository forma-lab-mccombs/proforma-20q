# Operating this repository programmatically

Read [README.md](README.md) first for what the benchmark *is*. This file is the
set of rules for running it **unattended**. Each one corresponds to a real
failure that is cheap for a human to notice and expensive for an agent.

Facts about the benchmark live once, in README.md, the pages under
[`docs/`](docs/) and `task.yaml`; this file links to them rather than restating
them.

**The rules at a glance**

1. On any WRDS authentication failure, stop and ask a human. Never retry.
2. Never edit the task definition, pins or thresholds to make something pass.
3. Check memory and time budgets before launching a step.
4. A silent `build` is not a hung one.
5. Read exit codes directly, not through a pipe.
6. Never commit data.
7. Keep scratch work outside the repository.
8. Leaderboard entries need public model and training code.

---

## 1. WRDS authentication — the only rule that can cost real-world access

**On any authentication failure: stop, report the error, and ask a human.**

- **Never retry a WRDS connection programmatically.** No loops, no backoff, no
  "try once more". Repeated attempts without a Duo response cause **WRDS to
  deactivate the account**, which needs a support ticket to restore. The blast
  radius is the user's institutional access, not your run.
- **Duo 2FA applies even with a valid `pgpass` file.** A connection may block on
  a push to the user's phone. Running without a human present? Say so and stop.
- **A silent success proves nothing.** Device-trust windows mean auth can succeed
  with no prompt and require one later. Do not conclude 2FA is unenforced.
- `download()` makes exactly one connection attempt and never retries — it drives
  the `wrds` client's single-attempt path deliberately, because
  `wrds.Connection.connect()` falls back to prompting and connecting a *second*
  time. Do not replace it with a bare `wrds.Connection(...)`.
- **Prefer one `proforma20q download` call.** It opens one connection, pulls
  year-by-year over it, and caches each chunk. After an interruption that was
  **not** an authentication failure, a re-run resumes from the cache (one more
  authentication per re-run, never one per year). After an authentication
  failure, stop and ask a human, as above.
  `build` needs no WRDS connection once the raw panel exists.
- **If you must reuse a connection** from Python, `download()` is the only
  entry point that takes `connection=`. Open the connection with the
  single-attempt helper, not a bare `wrds.Connection(...)`:

  ```python
  from proforma20q.download import _connect_once, download
  db = _connect_once(USER)                      # ONE attempt with wrds 3.4.0 (see below)
  try:
      download(USER, connection=db)             # chunks internally; no new auth
  finally:
      db.close()
  ```

  `_connect_once` is internal (no public equivalent exists yet). It makes one
  attempt and raises on failure with wrds 3.4.0, as pinned in
  `requirements-lock.txt`; install from the lockfile. With a `wrds` version
  that lacks the single-attempt method, `_connect_once` (and so `download()`
  without `connection=`, and the CLI) refuses to connect and raises
  `WrdsSingleAttemptError`; the CLI exits 1. There is no fallback to
  `db.connect()`, which can prompt and connect again. Do **not**
  write your own per-year loop that calls `download()` without `connection=` —
  that is 55 separate authentications.
- Never read, log, echo, or copy the contents of the `pgpass` file.

## 2. Never edit the task definition to make something pass

These files *are* the benchmark. Changing any of them silently defines a
different benchmark and invalidates every published number:

- `src/proforma20q/checksums.json`
- `src/proforma20q/configs/task.yaml`
- `src/proforma20q/configs/feature_sets.yaml`
- `src/proforma20q/configs/ff48_sic_ranges.json`
- `src/proforma20q/reference/{account,industry}_id_map__*.csv`

The same rule covers the gated artifacts, which are not in this tree but still
define the benchmark — the regularization statistics
(`reference/regularization_stats.parquet`), the canonical per-column statistics
(`checksums/canonical_column_stats.json`), and the Full-sample mask and its row
index. Never work around a gate by re-estimating: `--reg-stats estimate` builds
a *different* target space, and its numbers are not comparable to any published
result. Never edit the md5 pins in `checksums.py` or
`scripts/download_artifacts.py` to make a mismatched download verify.

If checksum verification fails, or `report-drift` FAILs, reports **NOT
VERIFIED** (exit 3; a network failure is named in its reason line) or **NOT
COMPARED** (exit 2), **that is a result to report, not a test to fix.** Do not adjust
expected values, relax a threshold, or regenerate a pinned artifact to get a
green run. A benchmark built on an edited
definition is worse than a failing one, because it looks correct.

Two specific traps:

- **`report-drift` thresholds** live in `checksums.py::DRIFT_THRESHOLDS` and are
  documented in [docs/reproducing.md](docs/reproducing.md#reproducing-the-canonical-build).
  Widening them to turn a FAIL into a PASS is the same offence as editing
  `checksums.json`.
- **File md5 equality with `checksums.json` is not achievable** from this
  repository (reasons in the same section of docs/reproducing.md, and in
  `requirements-lock.txt`). A mismatch there is expected; do not go looking for
  a way to "fix" it.

Likewise, convert dollar forecasts with `proforma20q.usd`
([docs/dollar-forecasts.md](docs/dollar-forecasts.md)), never with a
hand-written transform: a wrong conversion validates and scores without error.

## 3. Resource preconditions — check before launching, not after

Measured on the [camera-ready build](docs/reproducing.md#camera-ready-and-paper-submission-builds)
(the canonical 1970–2024 panel) on a 64 GB workstation, with two exceptions
taken on the paper-submission build: the download, and the linear-family
timings, whose train split was ~15% smaller than the canonical one, so expect
them to run somewhat longer:

| step | wall | peak RSS |
|---|---|---|
| `download` (default: 1-year chunks, 82-column projection) | ~1 h | a few GB |
| `download --all-columns` in one call | — | **~100 GB; does not complete** |
| `build` (default: tabular + tuple) | ~20–35 min | **29 GB** |
| `build --which tabular` | ~26 min | 21.2 GB |
| `build --which tuple` | ~7.5 min | 19.4 GB |
| `baselines --which naive,fade` | ~11 min | 10.4 GB |
| `baselines --which linear` | **7–14 h** | ~10 GB |
| `baselines --which elasticnet` | **2–4 h** | ~10 GB **+ ~2.5 GB per CPU thread** |

A 34 GB machine cannot run the default `build` in one go. Build the views
separately (`--which tabular`, then `--which tuple`).

- `linear` is the **most** expensive baseline, not the cheapest. Do not treat
  "reproduce the baselines" as a quick check.
- `elasticnet` runs its CV grid with `n_jobs=-1`, and every worker copies the
  ~2.4 GB fold. On a 32-thread, 64 GB machine it OOMs within two minutes.
  Set `LOKY_MAX_CPU_COUNT` to a worker count that fits in memory before
  launching it.
- A full-coverage forecast is **617,034,600 rows**. Never assemble one as a
  single frame; use `proforma20q.schema.write_forecast_blocks`. Reading one back
  as a frame needs ~81 GB, so nothing in the CLI does: `validate` and `evaluate`
  both stream it by row-group. Measured end to end, scoring one full-scale
  submission against the canonical truth took **3.9 min at 13.0 GB peak**.
  Most of that is the truth frame plus a dense float32 residual array of ~2.5 GB
  per model, so budget that much again for each extra model in the comparison.
  `read_forecast` still materializes; it is for small files.
- When concatenating per-year panels yourself, take dtypes from the **Postgres
  declarations**, not from the chunks: a column that is entirely NULL in one year
  arrives as `object` and will stringify a genuinely numeric column across every
  other year. `download()` already does this.

## 4. Long-running steps look like hangs

- Run with `python -u` (or `PYTHONUNBUFFERED=1`). `build` prints progress bars;
  through a pipe, block buffering can still make them invisible.
- Do not kill a silent `build`. Poll RSS or the output directory instead.

## 5. Exit codes

| code | meaning |
|---|---|
| `0` | success (for `report-drift`: PASS, for the views that were built) |
| `1` | authentication failure; invalid forecast file (`validate`); common-sample invariant violated or an empty scored sample (`evaluate`); `report-drift` **FAIL**: drift beyond a threshold, an artifact missing from a view that was built, a view whose build did not finish (`incomplete`), or an id-map mismatch — even when the canonical statistics could not be fetched |
| `2` | precondition missing: no build present, no raw panel, canonical statistics unobtainable (network, HTTP error, gate, or a local file that fails the pin), `--reg-stats <path>` not found; `report-drift` **NOT COMPARED** (nothing to compare); for `evaluate`, a missing or unreadable forecast, a missing `--sample-mask`/`--grid-rows` file or a mask that cannot be applied, a `.npy` mask without `--grid-rows`/`--mask-is-grid-aligned`, or a forecast whose name collides with a baseline or another forecast |
| `3` | `report-drift` **NOT VERIFIED**: the canonical statistics could not be fetched or do not apply to this build, and nothing has definitely failed (a definite failure is `1`, with the fetch problem printed as a note) |

When checking exit status in a shell, **do not read `$?` after a pipeline** —
`cmd | tail` reports `tail`'s status. Redirect to a file, or use
`${PIPESTATUS[0]}`.

## 6. Do not commit data

`.gitignore` excludes `data/`, `results/`, and `*.parquet`. Never override it
(`git add -f`) for WRDS-derived content. Committing derived data is a licence
violation, not a style issue.

The LLM track writes Compustat-derived content too: the `llm sample` CSVs (firm
ids and origins), `responses.jsonl` (the prompts carry firm values), dry-run
requests and LLM forecast parquets. They default to `results/llm/`; keep them
there or in scratch. `proforma20q llm run` without `--dry-run` spends the
user's API credit: run it only when asked to.

`llm run` also keeps raw archives in the run directory (`raw_responses.jsonl`,
`batch_output__*` / `batch_errors__*`: Compustat-derived like `responses.jsonl`)
and a `run.lock`. When it stops on purpose (a submission without an id, a batch
with no or incomplete results, an adopted id not found, a held lock), report the
message to a human rather than clearing it: never pass `--adopt-batch`,
`--clear-unsubmitted-batch`, `--resubmit-failed-batch`, `--break-lock`,
`--retry-empty` or `--overwrite` unattended, each can bill the same origins again
(see [docs/evaluating-an-llm.md](docs/evaluating-an-llm.md)).

## 7. Scratch work goes outside the repository

Write intermediate panels, logs, and experiments outside the clone. Do not add
helper scripts to `scripts/` as a side effect of a task; propose them.

## 8. Leaderboard entries need public model and training code

The leaderboard lists only models whose model and training code are in a public
repository. Prompted LLMs on the LLM track are the one exception: for them, the
public prompts and query harness suffice. The rules are in
[SUBMISSION.md](SUBMISSION.md#adding-a-model-to-the-leaderboard).

- Do not add a row to `docs/leaderboard/leaderboard.csv` for a model without such
  a repository, however good its score. Every row needs a `link`.
- Do not hand-edit the leaderboard block in README.md or the bar images. Edit
  the CSV and run `python scripts/make_leaderboard.py`; CI fails if they drift.
- A Full-track score comes from `evaluate --sample-mask … --grid-rows` on the
  Full-sample mask and its row index. The CSV's `cells` column is the canonical sample size; report your own
  `n_complete` separately, never in its place.

---

## Reporting back

State:

- the exact commands run and their exit codes;
- for any build: row counts per split, which reg-stats space was used
  (`--reg-stats canonical` vs `estimate` — they are different ground truths;
  read it from the `target space :` line `report-drift` prints, or from
  `build_provenance__<suffix>.json`, not from memory of the command line),
  and the `report-drift` verdict;
- for any score: `n_complete`, the `Scored sample:` line (which sample was
  scored), each model's coverage line and the model that binds the common
  sample, any `*** WARNING` lines, and whether the common-sample invariant held;
- **anything you could not verify**, explicitly.

Coverage numbers are load-bearing: `evaluate` scores on the strict intersection
of every model passed, so one submission with non-finite predictions silently
shrinks *everyone's* sample. Report `n_complete`, never just the metric.
