# ProForma-20Q submission format

A submission is a **single parquet file**: one row per forecasted cell. You
produce it by training your model on the ProForma-20Q build and predicting the
78 `pf_full` statement items at horizons 1–20 for every test-set firm-quarter.

## Schema

| column       | type            | required | meaning |
|--------------|-----------------|:--------:|---------|
| `firm`       | string          | ✓ | firm identifier — the gvkey string from the truth file (e.g. `"001045"`) |
| `target`     | string          | ✓ | statement item, one of the 78 `pf_full` targets (e.g. `"niq"`) |
| `origin`     | timestamp / Period[Q] | ✓ | the base quarter *t* (last quarter observed before forecasting) |
| `horizon`    | int (1..20)     | ✓ | forecast is for quarter *t + horizon* |
| `prediction` | float           | ✓ | point forecast of the item at *t+h*, **in regularized space** |
| `sigma`      | float (> 0)     | optional | predictive standard deviation, same regularized space (for `student_t`, the t **scale** parameter — see *Density family*) — include it to enter the **probabilistic track** |

Notes:

- **Everything is in the regularized target space** defined by the build
  (`scale → asinh → per-item z-score → clamp |z| ≤ 6`). Predictions are the
  **level** at *t+h* (not the change); the evaluator forms the change internally
  as `prediction − {target}_level_0`.
- Write with **`engine="fastparquet"`** (never pyarrow). The helper
  `proforma20q.schema.write_forecast` does this and downcasts the float payload
  to float32; for a full-coverage submission use
  `proforma20q.schema.write_forecast_blocks` instead (see *How big a submission
  is*).
- Forma's column names `firm_id` / `quarter` / `forecast_horizon` are accepted
  as aliases and normalized on read, so the released Forma forecast files score
  without conversion.
- One row per `(firm, target, origin, horizon)`. Duplicates keep the first;
  missing cells are simply absent (they drop out of the common sample).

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

Write your submission with **pandas categorical metadata** on `firm` and
`target` if you can (`write_forecast_blocks` does). It costs nothing to read and
keeps the string columns dictionary-encoded rather than widening to `object`.

## Density family (probabilistic track)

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

fc = pd.DataFrame({
    "firm":       ["001045", "001045", "001045"],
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

A ready-made **synthetic** example lives in [`examples/`](examples/)
(`example_forecast.parquet` + a matching `example_truth.parquet`); regenerate it
with `python examples/make_example.py`.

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
public. For the current entries that is
[`scripts/llm`](https://github.com/forma-lab-mccombs/forma-release/tree/main/scripts/llm)
in forma-release, with the prompts also in [`docs/prompts/`](docs/prompts/).
A new LLM run with this package's own `proforma20q llm` harness meets the rule
as it stands; see [Evaluating an LLM](docs/evaluating-an-llm.md).

To submit:

1. **Score on the Full sample** so your number is comparable with the
   leaderboard's:

   ```bash
   python scripts/download_artifacts.py --out data/artifacts \
       --only full_sample_mask_bits.npy full_sample_grid_rows.parquet
   proforma20q evaluate my_forecasts.parquet --against baselines \
       --sample-mask data/artifacts/full_sample_mask_bits.npy \
       --grid-rows   data/artifacts/full_sample_grid_rows.parquet
   ```

   Note the `n_complete` it prints. On a fresh WRDS pull it is usually a little
   below the canonical 379,859,933 cells, because Compustat revises its history
   ([details](docs/reproducing.md#reproducing-the-papers-pooled-tables)). If your
   model cannot cover the Full sample, open an issue before submitting.
2. **Open a pull request** that adds your rows to
   [`docs/leaderboard/leaderboard.csv`](docs/leaderboard/leaderboard.csv) and
   re-runs `python scripts/make_leaderboard.py`. Add an `r2` row, plus an `mae`
   row if you have a median forecast. In the CSV:
   - `cells` is the track's canonical sample size (379,859,933 for the Full
     track), the same on every row. Do not put your own `n_complete` there.
   - `family` is one of `Forma`, `Machine learning`, `Statistical`,
     `Foundation model` or `Frontier LLM`. Propose a new one in the PR if none
     fits.
   - `description` is a few words shown under the name, and `link` points to
     your repository.

   The script stops with a message naming the row if one of these is wrong.
3. **In the PR description**, give the link to your repository, your
   `n_complete`, the md5 of your forecast file, and the exact commands that
   produced it.
