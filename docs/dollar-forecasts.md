# Submitting a model that forecasts in dollars

The benchmark scores every forecast in a regularized space, not in dollars
([SUBMISSION.md](../SUBMISSION.md)). If your model predicts statement items in
USD millions, convert its output before you submit. The conversion is fixed by
the outputs of a build, and `proforma20q.usd` does it for you.

A wrong conversion does not fail. It produces a schema-valid file of plausible
z-scores that `validate` and `evaluate` accept, and the score is simply bad.
Read the [checklist](#checklist) before trusting a number.

The firm, item and statistics values in the examples on this page are made up.

## The rule

For a forecast of item `i`, made from origin quarter `t`, for quarter `t + h`:

```
z = clip( (asinh(k_i * v / S_t) - mu_i,t) / sigma_i,t , -6, +6 )
```

| symbol | what it is | where it comes from |
|---|---|---|
| `v` | your forecast of the item's **level** in quarter `t + h`, in USD millions | your model |
| `S_t` | the firm's size proxy **at the origin quarter**: `abs(ltq) + abs(seqq) + 0.001`, or `abs(atq) + 0.001` when either is missing, in USD millions | the `scale` account of the build's tuple view (`tuple_test__<suffix>.parquet`); defined in `task.yaml` under `scaling` |
| `k_i` | a constant per item | column `k` of `regularization_stats__<suffix>.parquet` |
| `mu_i,t`, `sigma_i,t` | the item's mean and standard deviation **at the origin quarter** | columns `mu`, `sigma` of the same file, at `feature == i` and `quarter == t` |
| `6` | the clamp | `task.yaml`, `feature_engineering.max_abs_zscore` |

Three things in that formula are easy to get wrong:

- `S`, `mu` and `sigma` are all read at the **origin** `t`, for every horizon.
  Nothing is read at `t + h`. The size at `t + h` is not known when the forecast
  is made, and the truth file is built the same way.
- `k` in the statistics file is **not** a size deflator. It is a per-item
  constant; the division by `S` is separate.
- The clamp is part of the rule. The truth is clamped, so an unclamped forecast
  is penalized wherever it overshoots.

One cell by hand. A firm has `S = 800.0` at the origin. For `revtq` the
statistics at the origin quarter are `k = 2.0`, `mu = 0.10`, `sigma = 1.50`. The
model forecasts revenue of `120.0` four quarters ahead:

```
asinh(2.0 * 120.0 / 800.0) = asinh(0.30) = 0.2957
z = (0.2957 - 0.10) / 1.50 = 0.1304
```

The same forecast written in USD thousands (`120000.0`) gives `z = 4.1980`, and
with the statistics file's `k` but no division by `S` it gives `4.0492`. Both
are inside the clamp and both validate.

## Converting with the helper

You need a build of the benchmark with the tuple view (`proforma20q build`, or
`proforma20q build --which tuple`): the statistics and the size proxy are read
from it.

Put your forecasts in a long frame, one row per cell:

| column | meaning |
|---|---|
| `firm` | gvkey string, as in the truth file (a placeholder: `"000123"`). Ids are matched like the evaluator matches them, so `123`, `"000123"` and `"123.0"` are the same firm; write them as zero-padded strings all the same, because the helper passes `firm` through unchanged and `validate` rejects integer ids |
| `target` | one of the 78 items |
| `origin` | the last quarter observed before forecasting: a quarter-end timestamp, a date string or a `Period[Q]` |
| `horizon` | 1 to 20, in calendar quarters after the origin |
| `prediction_musd` | the forecast level at `origin + horizon`, in USD millions |

```python
import pandas as pd
from proforma20q import usd_to_submission

dollars = pd.DataFrame({
    "firm":            ["000123", "000123", "000123"],
    "target":          ["revtq",  "revtq",  "niq"],
    "origin":          pd.Timestamp("2011-12-31"),
    "horizon":         [1, 2, 1],
    "prediction_musd": [120.0, 124.5, -3.2],
})

submission, report = usd_to_submission(
    dollars, "data/processed", out="my_forecasts.parquet", return_report=True)
print(report.summary())
```

`submission` has the submission columns (`firm`, `target`, `origin`, `horizon`,
`prediction`) and `out=` writes it with `proforma20q.schema.write_forecast`.
Then `proforma20q validate my_forecasts.parquet` and `proforma20q evaluate` as
usual.

A full-coverage forecast is 617,034,600 rows and cannot be one frame. Convert it
block by block, typically one block per `(target, horizon)`, and hand the
iterator to the streaming writer:

```python
from proforma20q.schema import write_forecast_blocks
from proforma20q.usd import UsdConverter

conv = UsdConverter.from_build("data/processed")     # reads the build once

def dollar_blocks():
    for target in TARGETS:
        for h in range(1, 21):
            yield pd.DataFrame({
                "firm": origins["firm"].to_numpy(), "target": target,
                "origin": origins["origin"].to_numpy(), "horizon": h,
                "prediction_musd": model.predict_musd(origins, target, h),
            })

n = write_forecast_blocks(conv.convert_blocks(dollar_blocks()), "my_forecasts.parquet")
print(conv.report.summary())
```

Other things the helper accepts:

- `tag=` for a build with a non-default dataset tag.
- `reg_stats=` and `scale=` instead of a build directory: the statistics as a
  path or frame, and the size proxy as a frame with columns `firm`, `quarter`,
  `scale`. `proforma20q.usd.load_origin_scale(processed)` returns that frame
  for a build.
- `value_col=` if the dollar column has another name.
- `firm_id` and `forecast_horizon` as column names. `quarter` is not accepted:
  see the checklist.

### What the helper does with a row it cannot convert

The row stays in the output with its key and a `NaN` prediction, and the report
counts it:

| report field | cause |
|---|---|
| `n_no_scale` | no usable size proxy for that `(firm, origin)`: the firm-quarter is not in the build, or `origin` is not really the origin |
| `n_no_stats` | no statistics for that `(target, origin quarter)` |
| `n_nan_stats` | the statistics for that `(target, origin quarter)` have a `NaN` `mu` or `sigma` (also warned with `UsdConversionWarning`) |
| `n_nonfinite_input` | the dollar forecast was `NaN` or infinite |

A `NaN` prediction is not scored. It also removes that cell from the common
sample of every model scored alongside yours, so look at the counts.

The helper refuses outright, with an error: a target that is not one of the 78,
a missing key, a horizon outside 1 to 20, a `sigma` column, a frame with
`quarter` but no `origin`, and a `target_quarter` column that does not equal
`origin + horizon`.

It warns (`UsdConversionWarning`, also listed in `report.summary()`) when the
values look wrong for the firm's size:

- more than 20% of all rows, or more than half of one item's rows, exceed 30
  times the size proxy: the values are probably in thousands or dollars;
- more than half of the `atq` forecasts are below 1/30 of the size proxy: the
  values are probably in billions;
- more than half of the nonzero forecasts of an outflow item are negative: the
  sign is probably flipped.

These are coarse heuristics. Passing them does not show the conversion is
right. In particular, the units check compares values with the firm's size, so
it can miss a thousands-for-millions error in a small item: an item smaller
than 3% of the firm's size stays under the 30× threshold even when multiplied
by 1,000 (and the share rules let a minority of rows through), so a file whose large items are right but whose small
ones are in thousands passes without a warning.

### Check the rule against your own build

```python
from proforma20q.usd import round_trip_check
print(round_trip_check("data/processed"))
```

This takes the realized dollar values in the build's tuple view, converts them
as if they were forecasts, and compares the result with the truth file's
regularized targets. A perfect forecast has to reproduce the truth, so
`ok: True` (with `max_abs_err` at float32 rounding) confirms that the rule
above, with the origin-quarter deflator and statistics, is the one your build
was made with. It samples 500 firms by default.

If you convert with your own code instead of the helper, run the same test on
it: feed it realized values and require the truth back.

## Checklist

Each of these produces a file that validates and scores without an error.

1. **Units are USD millions.** Compustat's own units. Not thousands, not
   dollars, not per share.
2. **The deflator and the statistics are those of the origin quarter**, not of
   the quarter being forecast. The helper does this lookup, so the mistake
   moves to the next item.
3. **`origin` is the quarter you forecast from.** In a submission file a column
   named `quarter` is read as `origin`. In the dollar truth panel written by
   `scripts/build_usd_truth.py`, `quarter` is the **realized** quarter. A
   forecast keyed on that realized quarter and submitted as is has every row
   shifted by its horizon; the rows near the end of the sample then find no
   truth and drop out, and the rest are scored against the wrong quarter. The
   helper requires a column called `origin` and refuses a bare `quarter`. If
   your frame has the realized quarter, the origin is that quarter minus
   `horizon` calendar quarters. `scripts/build_usd_truth.py --quarter-column
   target_quarter` writes the truth panel with an unambiguous name.
4. **Horizons count calendar quarters.** The build puts each firm on a grid
   with no gaps (`prepare_panel` in `build.py`) and takes `t + h` on that grid.
   If a firm skips a quarter, the next row it reports is two calendar quarters
   after the previous one, not one. Counting reported rows instead of calendar
   quarters mislabels every later horizon of that firm. Gaps are not rare: on
   the canonical build roughly one firm in six has at least one in the test
   period.
5. **Forecast the quarterly level of the benchmark's item, not a like-named
   Compustat column.** 26 of the 78 targets are not raw `comp.fundq` columns:
   - 20 are quarterly flows that the build de-cumulates from a fiscal
     year-to-date item (`oancfq` from `oancfy`, and so on): `fopoq`, `oancfq`,
     `capxq`, `ivchq`, `aqcq`, `ivacoq`, `sivq`, `sppeq`, `ivstchq`, `ivncfq`,
     `sstkq`, `prstkcq`, `dltisq`, `dltrq`, `dvq`, `dlcchq`, `txbcofq`, `fiaoq`,
     `fincfq`, `exreq`. A seasonal naive built from the raw `...y` columns
     forecasts a year-to-date total where a single quarter is wanted. The
     de-cumulation follows the fiscal year, so quarter 1 is the fiscal first
     quarter, not the calendar one.
   - 6 are computed: `gpq`, `fcfq`, `wcapq`, `aoq_ex_intanq`, `loq_ex_dr`,
     `xsgaq_ex_rd`. `wcapq` is `actq - lctq`; Compustat ships a column of that
     name that means something else.
6. **Predictions are levels at `t + h`**, not changes from the origin and not
   growth rates. The evaluator forms the change itself.
7. **Signs follow Compustat.** Cash outflows are recorded as positive numbers:
   `capxq`, `ivchq`, `aqcq`, `prstkcq`, `dltrq`, `dvq`. A model that reports
   capital expenditure as a negative cash flow has the sign flipped. Expenses
   (`cogsq`, `xsgaq`, `xintq`, ...) are positive, and treasury stock (`tstkq`)
   is a positive number that reduces equity.
8. **Clamp to `[-6, 6]`.** The helper does. If you convert yourself and skip
   it, overshoots are scored against a clamped truth.
9. **Reporting currency is not read.** The build never looks at the currency a
   firm reports in, so "USD millions" means "the number in Compustat". For the
   firms that report in another currency, the regularized value is still right,
   because the item and the size proxy are in the same currency and their ratio
   has none. Do not convert such a firm's forecasts to dollars before using the
   helper: `S` is in the reporting currency.
10. **Do not score in dollars to compare models.** Squared dollar error is
    carried by a small number of very large firms and items: for a seasonal
    random walk on the canonical build, the 1% of cells with the largest errors
    account for about 96% of the total. A dollar-space ranking mostly reports
    who did best on those cells. Convert to the regularized space and score
    there.
11. **Some cells are never scored.** A target is scored only if the item is
    reported at the origin, and only for firm-quarters that are origins of the
    build. Forecasts elsewhere are ignored, not penalized.

The leaderboard ranks point forecasts only for now; quantile and density
submissions are not accepted yet. If you carry a `sigma` for your own analysis,
it has to be a standard deviation in the regularized space (for Student-t, the
scale; see [Density family](../SUBMISSION.md#density-family)). A dollar standard
deviation does not convert, because the transform is not linear. Convert dollar
quantiles instead: the transform is monotone, so the 16th and 84th percentiles
in dollars map to the 16th and 84th in z. Half the distance between them is the
standard deviation **only if the predictive distribution in z is Gaussian**,
the family `evaluate` assumes when there is no `.nll.json` sidecar. For Laplace
or Student-t that half-distance is not the parameter the evaluator reads, so
derive `sigma` from that family's own quantiles instead. Where the clamp at ±6
collapses both quantiles to the same value, the half-distance is 0, which
`write_forecast` rejects (`sigma` must be > 0). The helper refuses a `sigma`
column so that a dollar one is not passed through by accident.

## Where the conventions come from

| convention | defined in |
|---|---|
| The rule and the clamp | `build.py` (`_normalize`, `_regularize`), `transforms.regularize(..., scale=, clip=, eps=0)` |
| Size proxy | `task.yaml` `scaling`; `build.py` `compute_scale` |
| `k`, `mu`, `sigma` | `build.py` `create_regularization_stats`; estimated on the training years only for `k`, per quarter for `mu` and `sigma` |
| Calendar-quarter grid | `build.py` `prepare_panel` |
| Year-to-date items and their de-cumulation | [`src/proforma20q/configs/ytd_features.yaml`](../src/proforma20q/configs/ytd_features.yaml); `build.py` `convert_ytd_to_quarterly` |
| Computed items | `build.py` `_computed_definitions`, `add_computed_features` |
| Signs, and the identities that link the items | the glossary in [`prompts/llm_benchmark_v8_system.txt`](prompts/llm_benchmark_v8_system.txt) (the sign column of each row); `llm/identities.py` `derive_all` |
| Dollar truth panel | `scripts/build_usd_truth.py`; [data-and-licensing.md](data-and-licensing.md#dollar-space-forecasts-and-the-truth-panel-they-merge-against) |
| The LLM track's own dollar conversion | `llm/score.py` (`RegStatLookup`, `reg_value`); [evaluating-an-llm.md](evaluating-an-llm.md) |

The helper uses the same statistics lookup as the LLM track. It differs from it
in two details, both taken from the build: it divides by `sigma` where the LLM
harness divides by `sigma + 1e-8`, and it returns `NaN` for an origin quarter
with no statistics where the harness borrows the nearest quarter's.

`proforma20q.regularize(v, k, mu, sigma)` on its own is the bare transform: it
multiplies `v` by `k` and nothing else. To use it on dollars pass
`scale=S_t, clip=6.0, eps=0` with the statistics file's `k`, or fold the size
into `k` yourself (`k = k_i / S_t`).
