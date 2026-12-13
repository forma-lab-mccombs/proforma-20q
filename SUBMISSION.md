# ProForma-20Q submission format

A submission is a **single parquet file**: one row per forecasted cell. You
produce it by training your model on the ProForma-20Q build and predicting the
78 `pf_full` statement items at horizons 1–20 for every test-set firm-quarter.

This page is the whole submission spec: the [file format](#schema), its
[size](#how-big-a-submission-is), [naming the file](#naming-the-file),
[reading the `evaluate` output](#what-the-evaluator-reports), and
[what to put in the pull request](#adding-a-model-to-the-leaderboard).

## Schema

| column       | type            | required | meaning |
|--------------|-----------------|:--------:|---------|
| `firm`       | string          | ✓ | firm identifier — the gvkey string from the truth file (e.g. `"001045"`) |
| `target`     | string          | ✓ | statement item, one of the 78 `pf_full` targets (e.g. `"niq"`) |
| `origin`     | timestamp / Period[Q] | ✓ | the base quarter *t* (last quarter observed before forecasting) |
| `horizon`    | int (1..20)     | ✓ | forecast is for quarter *t + horizon* |
| `prediction` | float           | ✓ | point forecast of the item at *t+h*, **in regularized space** |
| `sigma`      | float (> 0)     | optional | predictive standard deviation, same regularized space (for `student_t`, the t **scale** parameter — see [Density family](#density-family)). Scored by `evaluate`, but the leaderboard ranks point forecasts only for now |

Notes:

- **Everything is in the regularized target space** defined by the build
  (`scale → asinh → z-score with the item's mean and SD for the origin quarter
  → clamp |z| ≤ 6`; the mean and SD move every quarter, see
  [What the statistics are](docs/building.md#which-reg-stats-the-flag-that-changes-your-ground-truth)).
  Predictions are the
  **level** at *t+h* (not the change); the evaluator forms the change internally
  as `prediction − {target}_level_0`.
- **If your model forecasts in dollars**, convert with `proforma20q.usd`: see
  [docs/dollar-forecasts.md](docs/dollar-forecasts.md). A wrong conversion
  validates and scores without an error.
- Write with **`engine="fastparquet"`** (never pyarrow). The helper
  `proforma20q.schema.write_forecast` does this and downcasts the float payload
  to float32; for a full-coverage submission use
  `proforma20q.schema.write_forecast_blocks` instead (see *How big a submission
  is*).
- Forma's column names `firm_id` / `quarter` / `forecast_horizon` are accepted
  as aliases and normalized on read, so the released Forma forecast files score
  without conversion.
- One row per `(firm, target, origin, horizon)`. Duplicates keep the first.
- **A cell your model does not predict is left out of the file** (a `NaN`
  prediction has the same effect). That includes cells it fails on, such as an
  LLM reply that did not parse. Missing cells drop out of the common sample,
  and `evaluate` reports each model's coverage
  ([below](#what-the-evaluator-reports)); a leaderboard entry below 99%
  coverage of the track's sample carries a footnote.
- `firm` must be the gvkey **string**. `validate` rejects integer ids and warns
  about ids that are not gvkey-shaped (a whole number of up to six digits);
  `evaluate` reports the rows it could not match.

## How big a submission is

Plan for the size before you write the file. On the canonical build the test
split has **395,535 firm-quarters** (the count `checksums.json` pins and the
shipped Full-sample mask is sized to), so **full coverage is**

```
395,535 origins × 78 targets × 20 horizons = 617,034,600 rows
```

Your own rebuild will differ slightly from this: Compustat is revised, so a
fresh pull drifts by vintage. Measured against a pull five months newer than
the canonical one: 127 canonical test rows gone, 1 new, net −126 (0.03%). Treat the numbers above as
canonical sizing figures, not as a target your build must hit — the evaluator
scores on the common sample either way.

Measured: **~3.2 GB on disk** for the point track (float32 predictions; add
~2 GB if you carry `sigma`), and **~81 GB as a single in-memory frame** — the
`firm` and `target` string columns cost ~112 of the 132 bytes per row. Building
it as one frame raises `ArrayMemoryError` well before that on an ordinary
machine. Partial coverage is allowed (missing
cells simply drop out of the common sample), so a subset of targets or horizons
is a legitimate, much smaller entry — but do not plan a full-coverage run around
a single in-memory frame.

**Write it in blocks.** `proforma20q.schema.write_forecast_blocks` takes any
iterable of submission-schema frames — typically one per `(target, horizon)` —
validates each and appends it as a parquet row-group, so the forecast itself is
never held in memory; what you pay for is your own model state plus a ~4M-row
write buffer (a few hundred MB). Measured end to end, the shipped `naive` and
`fade` baselines write their full 617,034,600-row forecasts at **10.4 GB peak**,
nearly all of which is the tabular splits they read, not the forecast they
write:

```python
from proforma20q.schema import write_forecast_blocks

def blocks(test_origins, model):
    for target in TARGETS:                       # 78
        for h in range(1, 21):                   # 20
            yield pd.DataFrame({
                "firm":       test_origins["firm"].to_numpy(),
                "target":     target,
                "origin":     test_origins["origin"].to_numpy(),
                "horizon":    h,
                "prediction": model.predict(test_origins, target, h),
            })

n = write_forecast_blocks(blocks(test_origins, model), "my_forecasts.parquet")
```

The shipped baselines use exactly this path
(`proforma20q.baselines.iter_baseline_blocks` → `write_forecast_blocks`).

Two properties worth knowing:

- **Every block is validated**, duplicate keys included. Rows accumulate in
  `<name>.parquet.partial` and are renamed into place only when the last block
  is written, so a run that dies at block 1,400 of 1,560 cannot leave a
  well-formed parquet that would score as an intentional partial-coverage entry.
- **`validate` and `evaluate` both stream the finished file row-group by
  row-group** — neither loads it, since ~617M rows is ~81 GB as a frame,
  dominated by the `firm` and `target` string columns. Measured: scoring a
  full-scale submission against the canonical truth takes **3.9 min at 13.0 GB
  peak**. `validate` checks every row-group in full but does **not** detect
  duplicate keys that span two row-groups; a writer that emits one row-group per
  `(target, horizon)` cannot produce them.

`write_forecast` and `write_forecast_blocks` write `firm` and `target` as plain
string columns. You may hold them as pandas categoricals in memory to save RAM;
the writers convert them on the way out.

## Naming the file

`evaluate` names each model after its **file stem**, with a trailing
`__predictions` removed: `acme_gbm.parquet` and `acme_gbm__predictions.parquet`
both score as `acme_gbm`. Use the `model_id` you will give the
[leaderboard CSV](#adding-a-model-to-the-leaderboard) as the stem.

- Do not use the stems `naive`, `fade`, `elasticnet` or `linear`. With
  `--against baselines`, such a file is refused (exit 2) when that baseline's
  own file exists in `--baseline-dir` (it would otherwise take the baseline's
  row); when it does not, nothing stops the name, and your model is listed
  under the baseline's name. Two files with the same stem are refused too.
- If you carry a non-Gaussian `sigma`, keep its [density sidecar](#density-family)
  next to the parquet, named like it with `.nll.json` in place of `.parquet`.

## Density family

The leaderboard ranks **point forecasts only** for now. Quantile and density
submissions are not accepted yet. You can still carry `sigma`, and `evaluate`
reports NLL, CRPS and calibration for it, as described here.

`sigma` is interpreted under a predictive **family**, defaulting to Gaussian. To
declare Laplace or Student-t, drop a sidecar `myforecast.nll.json` next to the
parquet:

```json
{ "family": "student_t", "df": 5.0 }
```

`family ∈ {gaussian, laplace, student_t}`. For **gaussian** and **laplace**,
`sigma` is the predictive **standard deviation** (Laplace's scale `b = sigma/√2`
is derived internally, so its SD is `sigma`). For **student_t**, `sigma` is the t
**scale** parameter directly — the standard deviation `sigma·√(ν/(ν−2))` is finite
only for `ν > 2`, so the scale (not the SD) is the primary parameter; the
evaluator uses this same scale for both NLL and CRPS, so the two scores describe
the identical predictive density. NLL and CRPS are always computed **by the
evaluator** against the single shared ground truth — never trusted from the
generator.

## Minimal example

```python
import pandas as pd
from proforma20q.schema import write_forecast

fc = pd.DataFrame({                  # illustrative values; "000123" is a placeholder gvkey
    "firm":       ["000123", "000123", "000123"],
    "target":     ["niq",    "niq",    "revtq"],
    "origin":     pd.Timestamp("2011-12-31"),
    "horizon":    [1, 2, 1],
    "prediction": [0.42, 0.55, -1.13],
    "sigma":      [0.8, 0.9, 0.7],   # optional
})
write_forecast(fc, "my_forecasts.parquet")   # validates + writes with fastparquet
```

Score it:

```bash
proforma20q validate my_forecasts.parquet
proforma20q evaluate my_forecasts.parquet --against baselines
```

Without `--sample-mask`, that score is on the models' own common sample and is
not comparable with the leaderboard; `evaluate` says so.
[Step 1 below](#adding-a-model-to-the-leaderboard) gives the leaderboard
command.

A ready-made **synthetic** example lives in [`examples/`](examples/)
(`example_forecast.parquet` + a matching `example_truth.parquet`); regenerate it
with `python examples/make_example.py`.

### Try the whole loop offline

No WRDS or Hugging Face account is needed. `example_truth.parquet` holds 25
synthetic firms at 8 origins (2010Q1 to 2011Q4), with the targets `niq`,
`revtq`, `atq` and `ltq`, each as `{target}_level_0` and `{target}_t1` to
`{target}_t20`. This forecast predicts no change from `level_0`:

```python
import pandas as pd
from proforma20q.schema import write_forecast

truth = pd.read_parquet("examples/example_truth.parquet")
targets = [c[: -len("_level_0")] for c in truth.columns if c.endswith("_level_0")]
blocks = [
    pd.DataFrame({
        "firm": truth["firm"],
        "target": t,
        "origin": truth["origin"],
        "horizon": h,
        "prediction": truth[f"{t}_level_0"],     # zero predicted change
    })
    for t in targets
    for h in range(1, 21)
]
write_forecast(pd.concat(blocks, ignore_index=True), "zero_change.parquet")
```

```bash
proforma20q validate zero_change.parquet
proforma20q evaluate zero_change.parquet --truth examples/example_truth.parquet
```

Run both from the repository root. `validate` prints `OK` (16,000 rows) and
`evaluate` scores all 16,000 cells; the R² is far below zero because the
synthetic truth drifts upward with the horizon. The same steps work on your own
build, with `data/processed/tabular_test__<suffix>.parquet` as the truth.

## What the evaluator reports

Per aggregation level (`global` / `by_target` / `by_horizon` /
`by_target_horizon`):

- **R²** in change space, against the variance of realized changes, with a
  denominator **shared across all compared models**.
- **MAE**, **MSE** (identical in levels and changes).
- **NLL**, **CRPS**, **z2** (calibration), **cover95** — only for the rows your
  forecast carried a valid `sigma`.
- `avg_obs`, `n_complete` — coverage diagnostics.

A cell scores for everyone only if the truth, the baseline, and **every** compared
model's prediction are all finite (the strict common-sample inner join); a
self-check asserts each model's `n_metric` equals the block's `n_complete`.

### Reading the output

Besides the metric table, `evaluate` prints what it scored. Read these lines
before the numbers:

- **`Truth:` and `Scoring N forecast file(s):`** — the truth file and the path
  behind each model name; reference baselines are marked.
- **`Scored sample:`** — which sample the table is on. With the Full-sample
  mask it names the mask, how many of its cells are on your build's grid, and
  how many were scored. With no mask it says the score is on the models' own
  common sample and is **not comparable with the leaderboard**.
- **`Coverage by model`** — each model's finitely predicted cells as a share of
  the mask (of the truth grid's scoreable cells with no mask), its non-finite
  predictions, and its rows that matched no truth cell. The model with the
  lowest coverage is marked `<-- BINDS the common sample`: every model in the
  table is scored on that model's cells.
- **Unmatched rows** — a line per model with the count and share of rows that
  matched no truth cell, the reason (firm not in the truth file, origin
  quarter, firm-quarter, target or horizon) and the first five keys. Over 1% of
  the file is a `*** WARNING`. Check the firm ids (gvkey strings), the origin
  quarters and the target names.
- **`*** WARNING: the common sample is only …`** — the common sample is below
  `--min-common-share` (default 0.99) of the mask, or of the truth grid with no
  mask. The option only sets when this warning is printed; it does not change
  the score.
- **`Common-sample invariant holds`** — every model was scored on the same
  cells. It says nothing about how large that set is; the coverage lines do.

`validate` checks one file against the schema. It warns (and still exits 0)
about firm ids that are not gvkey-shaped and about values far outside the
regularized range; it fails (exit 1) on schema errors such as integer firm
ids, null keys, unknown targets or duplicate keys within a row group.

### Exit codes

| command | `0` | `1` | `2` |
|---|---|---|---|
| `validate` | the file conforms (warnings may be printed) | the file is invalid | the file cannot be read |
| `evaluate` | scored | the common-sample invariant failed (the `--out` CSVs are still written), or the scored sample is empty (no CSVs are written) | the command was refused before scoring: no truth file, a missing or unreadable forecast, a missing `--sample-mask` or `--grid-rows` file, a mask that cannot be applied, a `.npy` mask without `--grid-rows` or `--mask-is-grid-aligned`, or a file name that collides with a baseline or another file |

A score printed with exit 0 can still be on the wrong sample: the exit code
does not look at coverage. Read the lines above.

## Adding a model to the leaderboard

**Entries must publish their code.** Every leaderboard row links to a public
repository that specifies the model and its training: the model code, the
training code and configuration, and the steps to go from a `proforma20q build`
to your forecast file. The repository may use any licence that lets others read
and run the code for research.
[`forma-lab-mccombs/forma-release`](https://github.com/forma-lab-mccombs/forma-release)
shows what that looks like. A score alone, or one backed only by a paper, is not
listed.

**Exception: prompted LLMs (LLM track).** A closed model can enter the LLM
track if its prompts and the harness that queries it and parses its answers are
public. For the paper's entries that is
[`scripts/llm`](https://github.com/forma-lab-mccombs/forma-release/tree/main/scripts/llm)
in forma-release, with the prompts also in [`docs/prompts/`](docs/prompts/).
New LLM entries are produced with this package's own `proforma20q llm`
harness on the [camera-ready build](docs/reproducing.md#camera-ready-and-paper-submission-builds)'s LLM sample, which is the LLM
track's default sample. That sample is not the one the paper's three LLM
entries were elicited on (the two share almost no firms), so scores on the two
are not like-for-like, and the leaderboard marks the paper's three with a
dagger; see
[Entering the LLM track](docs/evaluating-an-llm.md#entering-the-llm-track).

**What the leaderboard accepts.** Point forecasts in the regularized space, in
the format above. Quantile and density submissions are not accepted yet. Score
against a build made with the default `--reg-stats canonical`
(`report-drift` prints `target space : CANONICAL`). A model's coverage is
reported with its score; an entry below 99% coverage of the track's sample
carries a footnote.

**Do not put data in the pull request.** Your forecast file, the truth file,
the gated artifacts and the LLM-track files are Compustat-derived: do not commit
or attach them ([licensing](docs/data-and-licensing.md#what-the-licences-require)).
The PR carries your scores, the evaluate output and the md5 of the forecast
file; say where the file is kept.

To submit:

1. **Score on the Full sample** so your number is comparable with the
   leaderboard's:

   ```bash
   python scripts/download_artifacts.py --out data/artifacts \
       --only full_sample_mask_bits.npy full_sample_grid_rows.parquet
   proforma20q evaluate my_model.parquet --against baselines \
       --sample-mask data/artifacts/full_sample_mask_bits.npy \
       --grid-rows   data/artifacts/full_sample_grid_rows.parquet
   ```

   Keep the whole output. Note `n_complete` and your model's coverage line. On
   a fresh WRDS pull `n_complete` is usually a little below the canonical
   379,859,933 cells, because Compustat revises its history
   ([details](docs/reproducing.md#reproducing-the-papers-pooled-tables)). If
   your model binds the common sample, the baselines in that table are scored
   on your cells too.
2. **Compute the md5 of your forecast file:**

   ```bash
   python -c "import hashlib, sys; h = hashlib.md5(); f = open(sys.argv[1], 'rb'); [h.update(b) for b in iter(lambda: f.read(1 << 20), b'')]; print(h.hexdigest())" my_model.parquet
   ```
3. **Open a pull request with the leaderboard-submission template**
   ([`.github/PULL_REQUEST_TEMPLATE/leaderboard-submission.md`](.github/PULL_REQUEST_TEMPLATE/leaderboard-submission.md)).
   Fork the repository, push your branch to your fork, then open this URL
   (GitHub applies the template when the compare URL carries `template=`):

   ```
   https://github.com/forma-lab-mccombs/proforma-20q/compare/main...<your-user>:<your-branch>?quick_pull=1&template=leaderboard-submission.md
   ```

   The PR adds your rows to
   [`docs/leaderboard/leaderboard.csv`](docs/leaderboard/leaderboard.csv) and
   re-runs `python scripts/make_leaderboard.py`. Add an `r2` row, plus an `mae`
   row if you have a median forecast. In the CSV:
   - `model_id` is the stem of your forecast file
     ([naming](#naming-the-file)).
   - `score` is the metric as `evaluate` prints it: R² as a fraction, not a
     percentage.
   - `cells` is the track's canonical sample size (379,859,933 for the Full
     track), the same on every row. Do not put your own `n_complete` there.
   - `family` is one of `Forma`, `Machine learning`, `Statistical`,
     `Foundation model` or `Frontier LLM`. Propose a new one in the PR if none
     fits.
   - `description` is a few words shown under the name, and `link` points to
     your repository.

   The script stops with a message naming the row if one of these is wrong.
   Leave the optional `sample` and `coverage` columns to the maintainers: you
   give your sample fingerprint (LLM track) and your model's coverage in the PR
   description, and they record them in the CSV. The `sample` column is empty
   for a track's default sample (on the LLM track, the camera-ready build's
   LLM sample). An LLM-track row on another sample, such as the paper's three
   LLM entries, is marked with a dagger and a note naming its sample; a row
   with coverage under 99% gets a footnote.
4. **In the PR description** (the template asks for each item):
   - the link to the public repository with the model and training code;
   - the exact commands, from `proforma20q build` to the forecast file and the
     `evaluate` call;
   - the build's `target space :` line and `report-drift` verdict, and the
     package version (`proforma20q --version`);
   - the full `evaluate` output, including `n_complete`, the `Scored sample:`
     line and the coverage lines;
   - your model's coverage of the track's sample, from its coverage line;
   - for the LLM track, the sample fingerprint `llm sample` printed;
   - the md5 of the forecast file and where the file is kept (not in the PR).
