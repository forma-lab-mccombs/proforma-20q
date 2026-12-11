# Baselines and reproduction

[← README](../README.md)

The reference baselines, how to check that your build matches the canonical
one, and how to score on the paper's fixed pooled samples.

## Reference baselines

They anchor the leaderboard and let you verify your pipeline.

| baseline     | what it is | cost at canonical scale |
|--------------|------------|-------------------------|
| `naive`      | **seasonal random walk** — forecast for horizon *h* is the newest lagged level a whole number of years before the forecast quarter (`level_{(4−h mod 4) mod 4}`: h=1 ← `level_3`, h=2 ← `level_2`, h=3 ← `level_1`, h=4 ← `level_0`, repeating). Same-fiscal-quarter alignment; the paper's baseline anchor. Every model worth shipping beats it. | measured on the canonical build (64 GB workstation): naive+fade together **11.3 min / 10.4 GB peak**, writing two full-coverage 617M-row forecasts (~3.2 GB each) |
| `fade`       | AR(1) / fade-to-mean — one `(ρ_{i,h}, b_{i,h})` per **(item, horizon)** pair (1,560 closed-form OLS fits on train+val), so each item fades toward its mean at its own speed. | ″ |
| `elasticnet` | per-horizon `(alpha, l1_ratio)` cross-validated on `niq` over 2002–2009 and reused across all 78 targets; refits on train+val. | **hours.** Measured one refit on a 578,831 × 985 train split (~15% smaller than the canonical one): 5.3 s at h=1, 1.8 s at h=20 → ~1–2 h for the 1,560 refits, plus ~1 h for the 840-fit CV grid (42 combos × 20 horizons) |
| `linear`     | plain OLS per (target, horizon). | **the most expensive of the four, not the cheapest.** Measured one fit on that same smaller train split: 32.5 s at h=1, 15.2 s at h=20 → **7–14 h** for 1,560 fits. OLS solves by SVD; coordinate descent with an L1 penalty is ~6× faster here |

Both linear-family baselines peaked at ~10 GB RSS in that (smaller-split, fewer-core)
measurement. **ElasticNet's memory scales with your core count.** Its CV grid
runs with `n_jobs=-1`, and each worker holds its own ~2.4 GB copy of the
fold. On a 32-thread, 64 GB workstation it ran out of memory within two
minutes. Cap the workers before running it, e.g. `LOKY_MAX_CPU_COUNT=6`, and
budget roughly 10 GB plus 2.5 GB per worker. The cap matters on Windows even
when memory is ample: with ~30 loky workers the CV grid can deadlock
intermittently (idle workers, no progress), which a small pool avoids. For a
quick end-to-end pipeline check, run just the fast two:

```bash
proforma20q baselines --which naive,fade
```

**Always pass `--which`.** `proforma20q baselines` with no `--which` runs all
four, `linear` (7–14 h) included.

**Where the files go, and how `evaluate` finds them.** Each baseline writes
`<name>__predictions.parquet` (`naive`, `fade`, `elasticnet`, `linear`) into
`--out`, which defaults to `results/forecasts`. `evaluate --against baselines`
looks for those four names in `--baseline-dir` (same default), adds the ones it
finds to the comparison and prints which it found and which it did not; with
none found it says so and scores your file alone. Pass a different directory
with `--baseline-dir` if you wrote the baselines elsewhere. Because `evaluate`
scores on the common sample of every file it is given, a baseline that covers
fewer cells than your model (for example a partial run) shrinks the sample for
all of them. `evaluate` takes several forecast files at once
(`evaluate a.parquet b.parquet --against baselines`), each named by its file
stem, and `--allow-missing` scores the files that can be read and skips the
rest with a warning instead of exiting 2.

**The Forma model is not included** — it is released separately.

## Camera-ready and paper-submission builds

Two builds of the benchmark appear in these docs.

- **The camera-ready build** is the canonical one: the 1970–2024 panel,
  untrimmed (no [CRSP link filter](building.md#no-crsp-link-filter)), built
  against the published regularization statistics. `checksums.json`, the
  drift statistics, the Full-sample mask and the default `--tag` all describe
  it, and the Full track is scored on it.
- **The paper-submission build** is the earlier build used by the version of
  the paper first submitted. Some measurements quoted here were taken on it
  (the download time, the linear-family timings), and the paper's three LLM
  entries were elicited on its LLM sample and then re-scored on the
  camera-ready build ([details](evaluating-an-llm.md#entering-the-llm-track)).

## Reproducing the canonical build

Compustat is **revised over time**, so a fresh WRDS pull today will not be
bit-identical to the canonical snapshot (the camera-ready build).

> **Bit-for-bit md5 equality with `checksums.json` is not achievable, and is not
> the target.** Three independent reasons, none removable by pinning
> dependencies: the canonical artifacts were written by a *different
> implementation* (the authors' research pipeline) that agrees with this one to
> float32 epsilon rather than exactly; that implementation emits rows in a
> different order — `(year, firm, quarter)` vs `(firm, quarter)` here — and both
> file md5s and per-column hashes are position-sensitive; and Compustat is
> revised. **The supported check is the drift report below.**

1. **Pin the environment.** For a rebuild against pinned dependencies, install
   the pins and then the package under them, from the root of your clone:
   ```bash
   pip install -r requirements-lock.txt
   pip install -e '.[wrds,data,dev]' -c requirements-lock.txt
   ```
   The first line alone installs no `proforma20q` command; the second without
   `-c` can pull newer releases than the pins.
   The lockfile pins the **direct** dependencies (no hashes; transitive deps float), so two
   people on the same Compustat vintage get the same numbers. It is *not* the
   environment that produced the canonical artifacts — see the file's own header.
2. **Pin the query.** The exact WRDS SQL lives in `src/proforma20q/download.py`;
   the sample window and filters are in `src/proforma20q/configs/task.yaml`.
3. **Pin the target space.** Build with `--reg-stats canonical` so your targets
   are normalized against the published statistics rather than re-estimated
   from your own vintage — see [Which reg-stats?](building.md#which-reg-stats-the-flag-that-changes-your-ground-truth).
   The statistics are gated; the build fetches and md5-verifies them on first
   use, and **fails rather than silently re-estimating** — a re-estimated target
   space shares ~0% of its target cells with the published one.
4. **Publish statistics, not data.** `src/proforma20q/checksums.json` holds file
   md5s plus, per tabular artifact, the row/column counts — all Apache-2.0,
   since a hash is not the hashed content. The **per-column distribution
   summary** (coverage, mean, sd, p05/p50/p95 of the regularized values) is what
   makes drift *comparable* where a hash cannot be, but it is Compustat-derived,
   so it ships from the [gated dataset repo](data-and-licensing.md#code-and-data-are-licensed-separately)
   as `checksums/canonical_column_stats.json` and `report-drift` fetches it.
   Provenance: the md5 pins and the distribution summary both come from the
   canonical build itself, produced by the authors' research pipeline (dataset
   suffix `r14_node_optionD_indfe_val8`). This package's builder, run on the same
   panel, reproduces it with zero row delta and worst |Δsd| 1e-06 (see the
   calibration below). The statistics are order-invariant, so the two builders'
   differing row order cannot affect them. The exact recipe is
   `scripts/merge_canonical_column_stats.py` and the file records its own
   provenance in `_column_stats_source`, which `report-drift` echoes.
5. **Check drift, with a verdict.**
   ```bash
   proforma20q report-drift                       # vs the published statistics
   proforma20q report-drift --reference <dir>     # vs a build you already trust
   ```
   It first prints the build's provenance, including the `target space :`
   line ([what it records](building.md#running-the-build)). For each artifact
   it then reports the row-count delta and the worst per-column move in mean,
   sd and coverage, and gives a verdict against documented thresholds. The exit
   code is the verdict (`build --report-drift` returns the same codes):

   | exit | verdict | meaning |
   |:-:|---|---|
   | `0` | PASS | every view that was built is inside the thresholds |
   | `1` | FAIL | drift beyond a threshold, an artifact missing from a view that was built, a view whose build call did not finish (`incomplete`), or an id-map mismatch. A definite failure is FAIL even when the canonical statistics could not be fetched; the reason they could not is printed as a note |
   | `2` | NOT COMPARED | nothing was compared: no build present, a tag the reference does not describe, no tabular view, or a reference with nothing comparable. A missing precondition, not a verdict on the build |
   | `3` | NOT VERIFIED | the canonical statistics could not be fetched (network, gate, HTTP error) or do not apply to this build, and nothing has definitely failed |

   Only the views that were built are judged. After a tabular-only build the
   tuple view is listed as `not built` and the verdict reads `PASS (tabular
   view only)`; see [On a machine with less memory](building.md#on-a-machine-with-less-memory).

   > If the canonical statistics cannot be fetched, the verdict is **NOT
   > VERIFIED** and the command exits 3, unless something has definitely
   > failed (then FAIL, exit 1). A network failure is named as the reason. It never degrades to a pass
   > or a quietly skipped step: the promise is *verified by published
   > checksums*, so an unreachable reference means unverified, and a check the
   > user believes ran but did not is worse than no check.
   >
   > `--reference <dir>` computes its statistics locally and needs no gate, but
   > its verdict is relative to that build and is labelled so
   > (`VERDICT: PASS -- relative to a local reference, not the published
   > canonical statistics`). It is not verification against the published
   > statistics and does not replace this check.

   It also checks the build's
   [id maps](building.md#if-you-train-on-the-tuple-view-the-id-maps) against the pinned
   canonical reference: account/industry orderings must match exactly
   (embedding permutation is a FAIL); the firm map is checked for the ordering
   rule and a bounded count delta.

   | threshold | value |
   |---|---|
   | split row count, relative | ≤ 1% |
   | per column, \|Δ mean\| (z units) | ≤ 0.05 |
   | per column, \|Δ sd\| (z units) | ≤ 0.05 |
   | per column, \|Δ coverage\| (fraction finite) | ≤ 0.02 |

   Calibration: the same task built by this package versus the research
   pipeline's builder off the same panel gives **0 of 2,497 columns out of
   tolerance** in every split (row delta 0, worst \|Δ mean\| 0, worst
   \|Δ sd\| 1e-06). The package's re-estimated regularization statistics
   match the canonical ones exactly (all 79 `k`, every `mu`/`sigma`). A build off a *synthetic* panel gives
   **290–317 of 321 columns out of tolerance** (worst \|Δ mean\| 1.39, rows −99%).
   The thresholds sit between those by five orders of magnitude. A genuine
   vintage difference stays well inside them. A Feb-2026 pull, five months
   newer than the canonical Sep-2025 one, moved the test split by 0.03%
   (127 rows gone, 1 new; worst |Δ mean| 3e-04) and the validation split not
   at all. Its train split FAILs, and that is correct: the pull starts in
   1975, so it lacks 1971–74 (−2.8% of train rows, 486 columns out of
   tolerance). That is a sample-window difference, not a vintage one, and the
   report catches it.

   > If the canonical statistics are unavailable, the report falls back to
   > printing the fraction of per-column *hashes* that differ. That is **not a
   > drift measure**: it read **100.0% for both** of those cases, because one
   > changed cell in 1.34M flips a whole column's hash. It is labelled as such
   > and never decides pass/fail.

**Definition of done for a reproduction:** a fresh machine + WRDS login →
`build --reg-stats canonical` completes (both views) → `report-drift` prints
`target space : CANONICAL` and returns **PASS** (exit 0; exit 1, 2 or 3 is a
result to report, not to fix) → `proforma20q baselines --which naive,fade`
regenerates the two cheap baselines → `evaluate` on the Full-sample mask
reproduces their published numbers (naive −0.040, fade 0.201; see the table
under [the pooled tables](#reproducing-the-papers-pooled-tables)). No baseline
forecasts are shipped. The published ElasticNet number was scored on the
research pipeline's forecast; regenerating it with `--which elasticnet` takes
hours ([costs](#reference-baselines)).

## Reproducing the paper's pooled tables

`evaluate` scores on the **all-submitted-models common sample** (a cell counts
only if every model you pass predicts it finitely). The paper's headline table
instead scores each column on a **fixed pooled sample** — the common sample of a
specific set of models, so that adding a new entrant never moves a published
number. Its primary column is the **Full sample: 379,859,933 cells**.

`--sample-mask` reproduces that. Pass a mask of the pooled cells and every metric
is computed on `mask ∩ your models' common sample`:

```bash
proforma20q evaluate my_forecasts.parquet --against baselines \
    --sample-mask data/artifacts/full_sample_mask_bits.npy \
    --grid-rows data/artifacts/full_sample_grid_rows.parquet
```

(A `.npy` mask needs `--grid-rows` (or `--mask-is-grid-aligned`); `evaluate` exits 2 without one. Why is below.)

The mask comes in two interchangeable forms, and **which one you need depends on
your vintage**:

| form | matches by | survives vintage drift? |
|---|---|---|
| grid-aligned bit array (`.npy`, `np.packbits` of the canonical cell order — no firm identifiers) | **position** | **not alone** — it is a bitmap over an exact 395,535-row set; `evaluate` refuses it on its own (exit 2) unless you pass the row index below, or `--mask-is-grid-aligned` to assert that your truth file is row-for-row the canonical one |
| bit array **+ `--grid-rows`** (the published row index) | **value** | **yes** — the bitmap is realigned onto your grid by `(firm, origin)` |
| keys table (`firm, target, origin, horizon`) | **value** | **yes** — but building it needs the canonical `tabular_test`, which is not published |

**The prebuilt grid-aligned mask comes from the gated dataset repository**
([`full_sample_mask_bits.npy`](data-and-licensing.md#data--artifacts), 74 MB; md5 `5a36dd44…`, pinned
in [`scripts/full_sample_mask.manifest.json`](../scripts/full_sample_mask.manifest.json)).
It is Compustat-derived, so it is not bundled in this Apache-2.0 tree — fetch it
and the row index once, into the directory the commands here use:

```bash
python scripts/download_artifacts.py --out data/artifacts \
    --only full_sample_mask_bits.npy full_sample_grid_rows.parquet
```

That downloads both files the command above needs. Without `--grid-rows` the bitmap
would be applied by row position, which is only right if your `tabular_test` is
row-identical to the canonical one; `evaluate` does that only when you assert
it with `--mask-is-grid-aligned`, and can check nothing but the mask's size.
Your build will not be row-identical: this package writes rows in a different
order, and Compustat is revised, so a
fresh pull drifts. **Pass the canonical row index alongside it and the
bitmap works anyway** — the index came down with the same command
([`data/artifacts/full_sample_grid_rows.parquet`](data-and-licensing.md#data--artifacts), 2.0 MB):

```bash
proforma20q evaluate my_forecasts.parquet --against baselines \
    --sample-mask data/artifacts/full_sample_mask_bits.npy \
    --grid-rows data/artifacts/full_sample_grid_rows.parquet
```

`--grid-rows` names which `(firm, origin)` row each bit belongs to, so `evaluate`
translates the mask onto *your* grid by value and scores the paper's cells minus
the rows your vintage lacks — reporting exactly how many that is. **This is the
route that keeps "score me on Forma's cells" a 76 MB proposition rather than a
3.7 GB one**: you never need the Forma forecast to define the sample.

The index cannot be derived from the published forecast, which is why it is
published alongside the mask:
16,847 canonical rows (4.3%) carry no forecast at all — they contribute no mask
cells, yet still occupy grid positions the bitmap counts through.

> **Measured, on the canonical mask against a later vintage** (a Feb-2026
> pull, five months newer: 127 canonical test rows gone, 1 new):
> **379,850,097 of the 379,859,933 canonical cells realign, 99.997%.** Scoring
> the canonical Forma forecast through this route lands on 379,822,149 cells and
> gives R² **0.314882** / MAE **0.407663**, against **0.314885** / **0.407668**
> on the canonical build itself. Those are sixth-decimal moves, well inside the
> precision the paper reports. Dropping the mask and scoring on your own model's
> coverage would instead change the sample itself.

The keys form remains available and needs only the bit array plus the canonical
`tabular_test` — but that artifact is never published, so `--grid-rows` is the
supported route for outside users. `evaluate` names it in the error message if
you hand it a bit array that does not fit your grid. Because the reference
model's coverage is the binding constraint, the Full mask is exactly *its
finite-prediction cells ∩ truth*; `scripts/build_full_sample_mask.py` also
rebuilds and verifies it (`--expect 379859933`) offline from the Forma forecast,
reproducing the same md5.

Restricted to the Full mask, the shipped baselines and the released Forma
forecast reproduce the paper's Panel A Full column **to the digit**. Every row
below is scored on the identical 379,859,933-cell sample. Where this repo
produced the forecast or scored it, its scores agree with the research
pipeline's to ~15 significant digits:

| model | R² (this repo) | R² (paper) |
|---|:--:|:--:|
| naive | −0.0396 | −0.040 |
| fade / AR(1) | 0.2013 | 0.201 |
| ElasticNet | 0.2825 | 0.282 |
| Forma (released 5-seed Gaussian mixture) | 0.3149 | 0.315 |

The ElasticNet row scores the research pipeline's forecast with this
repo's `evaluate`. That forecast comes from the same scikit-learn estimator
and grid as `baselines --which elasticnet`. Its R² (0.28248669203808174) and
MAE (0.4488147199216988) agree with the research pipeline's to the last
digit. The forecast was not regenerated with this package's `baselines`
command; see the memory note under
[Reference baselines](#reference-baselines) before running it yourself.

**Sub-sample analysis.** The same flag scores any narrower pool — e.g. a mask
intersected with a model that only covers 25 targets (the paper's GBM column,
127.2 M cells). Such masks are *not* part of standard scoring; they are examples
of the sub-sample analyses the package enables for entrants with structural or
budgetary coverage limits. The LLM track has its own sample and scoring
command: see [Evaluating an LLM](evaluating-an-llm.md).

## Scoring from Python

Everything the CLI does is available as a library. The tabular test file a
build writes is the ground truth:

```python
from proforma20q.evaluate import evaluate_forecasts
from proforma20q.baselines.common import load_tabular

truth = load_tabular("data/processed/tabular_test__pf_full__r14_node_optionD_indfe_val8.parquet")
result = evaluate_forecasts({"mine": "my_forecasts.parquet"}, truth)
print(result.leaderboard("r2"))
```

`evaluate_forecasts` takes the CLI's options as keywords (`sample_mask=`,
`grid_rows=`, `min_common_share=`). One default differs from the CLI: with a
`.npy` mask and no `grid_rows`, `mask_is_grid_aligned=None` applies it by row
position and records a warning on the result, where the CLI refuses; pass
`False` to refuse (`SampleMaskError`) or `True` to assert row identity. The
result carries what the CLI prints: `result.sample_line()`,
`result.report_lines()` (sample, per-model coverage, warnings),
`result.sample`, `result.models` and `result.warnings`. An unreadable forecast
raises `ForecastReadError`.

`proforma20q.build.build` and `proforma20q.baselines.run_baselines` are the
library entry points for `build` and `baselines`.

## Probabilistic track status

The leaderboard accepts **point forecasts only** for now; quantile and density
submissions are not accepted yet. `evaluate` already scores a `sigma` column
when you supply one ([density family](../SUBMISSION.md#density-family)), and
those numbers are for your own analysis.

The point-forecast metrics (R²/MAE/MSE) and the single-family NLL/CRPS/calibration
metrics are final. Mixture NLL, PIT histograms, and Diebold–Mariano tests are
being finalized and will be added here to match the paper's evaluation to the
digit.
