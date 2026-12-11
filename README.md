# ProForma-20Q

**A public benchmark for joint probabilistic forecasting of complete quarterly
financial statements at horizons 1–20 quarters.**

ProForma-20Q defines a *task*, not a model. Given your own WRDS credentials, one
command rebuilds the exact data environment and evaluation used in the companion
ICAIF '26 paper; you then train *your* model and score a forecast file with our
CLI. It is usable by someone who has never heard of the Forma model — build the
data, train, submit.

> **No Compustat-derived data is distributed here.** This repository is
> Apache-2.0 and holds code, configs and file digests only. Every
> Compustat-*derived* artifact — the canonical regularization statistics, the
> Full-sample coverage bitmap and its row index, the canonical per-column drift
> statistics, and the released forecasts — is published separately under the
> Forma Non-Commercial Research Licence from gated Hugging Face repositories,
> and fetched on demand. The gates are automatic. See
> [Code and data are licensed separately](#code-and-data-are-licensed-separately).
> WRDS / Compustat credentials and license are entirely the user's
> responsibility.

> **This is the ICAIF '26 camera-ready release.** It is built on the
> camera-ready build (dataset tag `r14_node_optionD_indfe_val8`) and supersedes
> the paper-submission build, the one the paper was reviewed on. The camera-ready
> build changes the task definition in two places, so **paper-submission-round and
> camera-ready numbers are not comparable**: the sample is no longer trimmed
> to CRSP link windows (see [No CRSP link filter](#no-crsp-link-filter)), and
> the asinh constant `k` now targets total kurtosis 3 (the paper-submission build
> effectively targeted 6). Every pin, artifact and leaderboard number here is
> from the camera-ready build. The paper-submission release stays available at the
> `r13` tag of this repository and of the Hugging Face repositories.

---

## What it is

- **Universe.** Compustat Fundamentals Quarterly (`comp.fundq`) via WRDS,
  1970–2024, financial firms (SIC 6000–6999) excluded.
- **Targets.** The **78 `pf_full` statement items** — the full income statement,
  balance sheet, and cash-flow statement — forecast **jointly** at horizons
  **h = 1..20** quarters. No firm identifiers are used as features
  (universal-forecaster rule).
- **Splits (by calendar time).** train 1971–2001 / val 2002–2009 / test 2010–2024.
- **Transform.** Every item is scaled by a firm-size proxy, passed through
  `asinh`, z-scored per item, and clamped to `|z| ≤ 6`. All forecasting and
  scoring happen in this regularized space. (The transform is `asinh`, *not*
  signed-log — some legacy docs are wrong.)
- **Two data views.** A **tabular** lagged feature matrix (4 recent levels + 8
  YoY changes per item, plus FF48 industry dummies) and a **tuple**
  `(account, quarter, value)` sparse form. Both builders ship.
- **Evaluation.** Change-space R² (shared denominator), MAE/MSE, and — for
  forecasts that carry a `sigma` — NLL, CRPS, and calibration (z2, cover95), on a
  strict all-models common sample. See [SUBMISSION.md](SUBMISSION.md).

---

## Install

Install from source — the supported path today (any modern Python 3.10+):

```bash
# from the ROOT of a clone of this repository:
pip install -e '.[wrds,dev]'        # scoring + baselines + WRDS client + tests
```

(The quotes matter under zsh, macOS's default shell, which otherwise globs the
brackets.) Use `pip install -e '.[wrds]'` if you only need the data build, or
`pip install -e .` for the scoring/baseline path alone (no WRDS client).

> **PyPI — not yet published.** Once it is, the package will also install
> straight from PyPI:
>
> ```bash
> pip install proforma-20q          # scoring + baselines
> pip install proforma-20q[wrds]    # also the WRDS client, for the data build
> ```

---

## Before you start: data access and preconditions

ProForma-20Q is a **protocol, not a dataset**. Every artifact is rebuilt from
your own Compustat licence, so the benchmark cannot be run at all without the
access below.

| source | used for | required? |
|---|---|---|
| WRDS account | all data access, via the [`wrds`](https://pypi.org/project/wrds/) client | **yes** |
| Compustat Fundamentals Quarterly (`comp.fundq`) | the 78 statement items | **yes** |
| Compustat `comp.co_industry` | SIC/NAICS → FF48 industry dummies, and the financial-sector exclusion | **yes** |

No CRSP entitlement is needed. Builds before the camera-ready one also merged the
CRSP-Compustat link table; the camera-ready build removed that step (see [No CRSP link filter](#no-crsp-link-filter)).

### Step 0 — authenticate to WRDS

Do this first, and verify it, before running anything else.

**1. Install the client:** `pip install -e '.[wrds]'`

**2. Create a `pgpass` file** so the build is non-interactive. The path is
platform-specific — the POSIX one is not the only one:

| platform | path |
|---|---|
| Linux / macOS | `~/.pgpass` (must be `chmod 600`) |
| **Windows** | `%APPDATA%\postgresql\pgpass.conf` |

One line, five colon-delimited fields:

```
wrds-pgdata.wharton.upenn.edu:9737:wrds:<your_wrds_username>:<your_wrds_password>
```

**3. ⚠ Expect Duo two-factor — even with a valid `pgpass` file.** A `pgpass`
supplies your *password*; it does not satisfy WRDS's second factor. Connecting
may send a **Duo push to your phone that you must approve**.

> **Do not retry a failed connection in a loop.** Repeated authentication
> attempts without a Duo response cause **WRDS to deactivate the account**, which
> takes a support ticket to undo. If a connection fails, stop and fix the cause.
>
> Duo may *not* prompt on every connection — device-trust windows mean an
> authentication can succeed silently now and require a push later, from a new
> machine or IP. **One silent success does not mean 2FA is not enforced.**

`proforma20q download` makes exactly one connection attempt per run and never
retries. If you are driving this repo programmatically, read
[AGENTS.md](AGENTS.md) first.

**4. Verify once:**

```bash
python -c "import wrds; db = wrds.Connection(wrds_username='<user>'); print(db.raw_sql('select count(*) from comp.fundq limit 1')); db.close()"
```

### What you can do *without* credentials

Works with **no credentials and no network**: `pip install -e '.[dev]'` and the
full test suite (all synthetic, no WRDS); `proforma20q validate <file>`;
`proforma20q evaluate <file> --truth examples/example_truth.parquet`; reading
`task.yaml` / `feature_sets.yaml`.

Needs a **Hugging Face account** (free, auto-accepted gate — see [Code and data
are licensed separately](#code-and-data-are-licensed-separately)) but no WRDS:
downloading the released forecasts, the Full-sample mask and its row index, and
therefore `evaluate --sample-mask`.

Requires **WRDS credentials**, no workaround: `proforma20q build` and therefore
every real artifact, any leaderboard number, and `report-drift`.

---

## Quickstart

### 1. Build the data (needs WRDS)

```bash
proforma20q build --wrds-user <your_wrds_user>
# -> authenticates ONCE (see Step 0; expect a Duo push)
# -> downloads Compustat, processes both views, verifies checksums
proforma20q report-drift
# -> the PASS/FAIL vintage-drift verdict (see "Reproducing the canonical build")
```

The build ends with a **bit-exact md5 verification**, and on any fresh WRDS
pull it will print `mismatch` for every artifact and `ALL MATCH: False`. That
is expected — Compustat is revised, so bit-exact equality with the canonical
snapshot is not achievable ([details](#reproducing-the-canonical-build)). The
check with a real verdict is the second command: `report-drift` compares
per-column distribution statistics against the published canonical ones and
returns PASS/FAIL. (`build --report-drift` runs it in one step.)

This writes the tabular and tuple artifacts to `data/processed/`. The
**tabular test file is also the evaluation ground truth** — there is no separate
truth file.

If you already have the raw panel, skip the download:

```bash
proforma20q build --raw data/raw/compustat_fundq.parquet
```

The build refuses a panel that carries CRSP link columns (`permno`, `permco`,
…). That is the pre-camera-ready `compustat_with_permno.parquet`, which is trimmed to link
windows and so is a different universe. Re-download it, or drop the trim
yourself before building.

**What it costs.** Measured with `--reg-stats canonical` on a 64 GB Windows
workstation. The canonical raw panel is 2,001,259 × 649; the build reads 84 of
those columns, and 1,801,276 rows survive the financial-sector exclusion.

| step | peak RSS | wall |
|---|---|---|
| `--which tabular` (canonical panel) | 21.2 GB | 26 min |
| `--which tuple` (canonical panel) | 19.4 GB | 7.4 min |
| `--which tabular,tuple`, the default (a 1,944,392-row Feb-2026 pull of the same universe) | 28.7 GB | 19.7 min |

Wall times varied by about a third between runs on the same machine (the two
rows above are separate runs), so treat them as ~20–35 min for a full build.
Peak memory was stable. The tabular view's wide matrix alone is 1,342,144 × 2,545 float32 (13.7 GB) before
the three splits (~7.6 GB of parquet) are written. If memory is tight, build the
two views in separate runs (`--which tabular`, then `--which tuple`).

The download pulls **82 of `comp.fundq`'s 648 columns** — the ones the benchmark
consumes — and does it in one-year chunks by default, cached under
`data/raw_chunks/` so an interrupted pull resumes. `--chunk-years 0` issues a
single query instead; `--all-columns` restores the old `SELECT f.*` (~7.9× more
data, ~100 GB peak over 1970–2024 — it does not complete on an ordinary
machine). `build --raw` applies the same projection when reading the panel, so
an existing `SELECT f.*` parquet costs no more than a projected one.

### Which reg stats: the flag that changes your ground truth

`--reg-stats` selects the statistics that define the **regularized target
space**, i.e. the ground truth you are scored against. It is not a tuning knob:

| value | meaning |
|---|---|
| `canonical` **(default)** | pin the published camera-ready statistics (fetched from the gated model repository and md5-verified; see [Code and data are licensed separately](#code-and-data-are-licensed-separately)). Your targets are the leaderboard's targets. |
| `estimate` | re-estimate `mu`/`sigma`/`k` from *your* panel's train split. A different ground truth — scores are **not comparable** to anything published. |
| *a path* | pin an explicit `regularization_stats__*.parquet`. |

Building twice from an identical panel and toggling only this flag gave **0.0%
of target cells identical** and a mean |Δz| of 0.83 in a space clamped to
|z| ≤ 6, plus a 6-row change in the train split. (That magnitude was measured on
a synthetic panel whose scale distribution is unlike Compustat, so 0.83
overstates the real gap — the mechanism and the row-count change are real
regardless.) Two researchers both "following the README" would otherwise score
against different truth and produce non-comparable numbers, which is why the
default is pinned and the build prints which space it used.

### No CRSP link filter

Before the camera-ready build, `download` merged the CRSP-Compustat link table
(`crsp.ccmxpf_lnkhist`, `LU/LC`, `P/C`) and trimmed every *linked* firm to its
link windows, keeping unlinked firms in full. **The camera-ready build drops that step.** The
universe is `comp.fundq` plus `comp.co_industry` and nothing else, and the raw
panel is written as `compustat_fundq.parquet`.

Why: the trim removed firm-quarters for reasons that have nothing to do with
Compustat data quality. These were the pre-IPO, private-period and
post-delisting quarters of linked firms, and nothing downstream read the CRSP
columns. On the canonical (Sep-2025) vintage it removed **292,812 of 2,001,259
raw rows (14.6%)** and 144 gvkeys entirely, and it duplicated multiply-linked
rows. Dropping it grows the processed panel from 1,173,598 to
**1,341,851 firm-quarters** (×1.14). The camera-ready build is a superset of the paper-submission build: every
paper-submission-build tuple reappears with the identical raw value, except 2 firm-quarters at
fiscal-year-end changes that the trim had cut. The numbers in the paper's paper-submission round were
therefore scored on a different universe, and they are not comparable to
anything here.

Two consequences for reproducers. **No CRSP entitlement is needed.** And a raw
panel carrying CRSP link columns (`permno`, `permco`, `linkdt`, …) is the old
trimmed panel, so `build` refuses it rather than quietly building a different
universe that looks canonical.

### If you train on the tuple view: the id maps

The tuple view stores `firm_id`, `account_id` and `industry_id` as **integers**,
while a submission needs the gvkey string (`"001045"`) and the pf_full item name
(`"niq"`). A build therefore also writes the three dictionaries that bridge them,
next to the artifacts:

```
firm_id_map__<suffix>.csv        account_id_map__<suffix>.csv
industry_id_map__<suffix>.csv
```

Read them with `proforma20q.build.read_id_maps(processed_dir, suffix)` rather
than a bare `read_csv`: `firm_id` is a **zero-padded** gvkey, and CSV has no
types, so a default read turns `"001045"` into the integer `1045` — which then
matches nothing in the truth file, silently.

**The account map has 79 entries, not 78.** The tuple view carries the size
deflator `scale` as an account (id **60**, between `revtq` = 59 and
`seqq` = 61) so a tuple-trained model can denormalize; the 18 items sorting
after `"scale"` therefore sit one id higher than a bare-78-item enumeration
would put them. Submissions still use only the 78 pf_full item *names* —
`scale` is never a forecast target.

These files also pin the ordering rule (ids are assigned by `sorted()`), which
matters because account and industry ids are embedding indices: a build whose
ordering differs from the one a checkpoint was trained under permutes its
embeddings without any error. **The canonical account and industry maps
therefore ship in this repository** —
[`src/proforma20q/reference/account_id_map__<suffix>.csv`](src/proforma20q/reference)
(79 rows) and `industry_id_map__<suffix>.csv` (49 rows). Both are derived
entirely from the in-repo task config and FF48 table (no WRDS data), so they
are exact for every vintage, and `report-drift` checks a build's maps against
them (any difference is a FAIL: it is precisely the silent-permutation risk
these files exist to prevent). The **firm map is deliberately not pinned**: its
gvkey universe drifts with the Compustat vintage (canonical: 43,388 firms; a
Feb-2026 pull, which also starts in 1975 rather than 1970, measured 43,163), so `report-drift` instead checks the
ordering rule (ids `0..n-1` by sorted gvkey) and that the firm count is within
1% of canonical — and firm ids must always be translated through the gvkey
strings, never assumed positionally comparable across builds.

### Almost a third of the sample has no industry

FF48 comes from each firm's modal `sich`. On the canonical build **20,022 of
43,388 firms (46.1%)** map to `unknown`, so **524,127 firm-quarters (29.1%)**
carry all-zero `indff48_*` dummies. That is defensible: `unknown` is the dropped
reference level, so those rows sit at the intercept. But the industry block is
identically zero for almost a third of the data, which is worth knowing before
you build a model around it. Relatedly, the financial-sector exclusion keeps
rows with a *missing* `sich` (`missing != financial`), so ~7.0% of the
post-filter panel is financial by NAICS (sector 52). Both behaviours match the upstream research pipeline and are
documented in `task.yaml`.

### 2. Reproduce the reference baselines

Do this before trusting your own model's score — it is how you find out whether
your build reproduces the published numbers. **Run the two cheap ones first**;
the linear family takes the better part of a day (see
[Reference baselines](#reference-baselines)).

```bash
proforma20q baselines --which naive,fade      # ~11 min, ~10.5 GB peak
proforma20q evaluate --against baselines --out results/metrics
```

```bash
proforma20q baselines                          # adds elasticnet + linear: hours
```

### 3. Score your model

Produce a forecast file in the [submission format](SUBMISSION.md), then:

```bash
proforma20q validate my_forecasts.parquet
proforma20q evaluate my_forecasts.parquet --against baselines --out results/metrics
```

### Library API

```python
from proforma20q.build import build
from proforma20q.baselines import run_baselines
from proforma20q.evaluate import evaluate_forecasts
from proforma20q.baselines.common import load_tabular

truth = load_tabular("data/processed/tabular_test__pf_full__r14_node_optionD_indfe_val8.parquet")
result = evaluate_forecasts({"mine": "my_forecasts.parquet"}, truth)
print(result.leaderboard("r2"))
```

---

## Reference baselines

They anchor the leaderboard and let you verify your pipeline.

| baseline     | what it is | cost at canonical scale |
|--------------|------------|-------------------------|
| `naive`      | **seasonal random walk** — forecast for horizon *h* is the newest lagged level a whole number of years before the forecast quarter (`level_{(4−h mod 4) mod 4}`: h=1 ← `level_3`, h=2 ← `level_2`, h=3 ← `level_1`, h=4 ← `level_0`, repeating). Same-fiscal-quarter alignment; the paper's baseline anchor. Every model worth shipping beats it. | measured on the canonical camera-ready build (64 GB workstation): naive+fade together **11.3 min / 10.4 GB peak**, writing two full-coverage 617M-row forecasts (~3.2 GB each) |
| `fade`       | AR(1) / fade-to-mean — one `(ρ_{i,h}, b_{i,h})` per **(item, horizon)** pair (1,560 closed-form OLS fits on train+val), so each item fades toward its mean at its own speed. | ″ |
| `elasticnet` | per-horizon `(alpha, l1_ratio)` cross-validated on `niq` over 2002–2009 and reused across all 78 targets; refits on train+val. | **hours.** Measured one refit at paper-submission-build train size (578,831 × 985; the camera-ready build's is ~15% larger): 5.3 s at h=1, 1.8 s at h=20 → ~1–2 h for the 1,560 refits, plus ~1 h for the 840-fit CV grid (42 combos × 20 horizons) |
| `linear`     | plain OLS per (target, horizon). | **the most expensive of the four, not the cheapest.** Measured one fit at paper-submission-build train size: 32.5 s at h=1, 15.2 s at h=20 → **7–14 h** for 1,560 fits. OLS solves by SVD; coordinate descent with an L1 penalty is ~6× faster here |

Both linear-family baselines peaked at ~10 GB RSS in that (paper-submission-build, fewer-core)
measurement. **ElasticNet's memory scales with your core count.** Its CV grid
runs with `n_jobs=-1`, and each worker holds its own ~2.4 GB copy of the
camera-ready fold. On a 32-thread, 64 GB workstation it ran out of memory within two
minutes. Cap the workers before running it, e.g. `LOKY_MAX_CPU_COUNT=6`, and
budget roughly 10 GB plus 2.5 GB per worker. For a
quick end-to-end pipeline check, run just the fast two:

```bash
proforma20q baselines --which naive,fade
```

**The Forma model is not included** — it is released separately.

## Leaderboard

<!-- leaderboard:start -->
<!-- Generated by scripts/make_leaderboard.py from docs/leaderboard/leaderboard.csv. Do not edit by hand. -->

Two tracks, matching two of the three columns of the paper's Table 1.

| Track | Scored on | Who is on it |
|---|---|---|
| [Full](#full-track) | 379,859,933 cells | the trained models and baselines, plus the zero-shot Chronos-2 |
| [LLM](#llm-track) | 2,161,399 cells | three frontier LLMs, with Forma re-scored on the same cells |

The headline score is **change-space R²** on conditional-mean forecasts. Forma's Gaussian mixture leads
both tracks. Absolute error (MAE) is a separate track, because it needs a median or as-emitted forecast;
it is listed under each chart.

### Full track

<p align="center"><img src="docs/leaderboard/full_r2.svg" alt="Full track: R-squared by model" width="760"></p>

| # | Model | Type | R² ↑ |
|:-:|---|---|--:|
| 🥇 | **[Forma (Gaussian)](https://github.com/forma-lab-mccombs/forma-release)**<br><sub>5-seed Gaussian mixture</sub> | Forma | `0.3149` |
| 🥈 | **Random Forest**<br><sub>one forest per item and horizon</sub> | Machine learning | `0.2944` |
| 🥉 | **Elastic Net**<br><sub>one model per item and horizon</sub> | Machine learning | `0.2825` |
| 4 | **Linear network (FFNN)**<br><sub>no hidden layer, 5-seed mixture</sub> | Machine learning | `0.2808` |
| 5 | **Large network (FFNN)**<br><sub>three hidden layers, 5-seed mixture</sub> | Machine learning | `0.2388` |
| 6 | **Fade / AR(1)**<br><sub>each item fades toward its mean</sub> | Statistical | `0.2013` |
| 7 | **[Chronos-2 (mean)](https://huggingface.co/amazon/chronos-2)**<br><sub>zero-shot, conditional mean</sub> | Foundation model | `0.1408` |
| 8 | **Seasonal random walk**<br><sub>repeats the same fiscal quarter of an earlier year</sub> | Statistical | `−0.0396` |

<details><summary>Absolute-error track (MAE ↓), Full sample</summary>

| # | Model | Type | MAE ↓ |
|:-:|---|---|--:|
| 🥇 | **[Forma (Laplace)](https://github.com/forma-lab-mccombs/forma-release)**<br><sub>5-seed Laplace mixture</sub> | Forma | `0.3735` |
| 🥈 | **[Chronos-2 (median)](https://huggingface.co/amazon/chronos-2)**<br><sub>zero-shot, median</sub> | Foundation model | `0.4473` |
| 🥉 | **Seasonal random walk**<br><sub>repeats the same fiscal quarter of an earlier year</sub> | Statistical | `0.4580` |

</details>

### LLM track

The LLMs were queried on a fixed-budget sample, so they cannot be scored on the Full track. This track scores
them on that sample, with Forma re-scored on the same cells.

<p align="center"><img src="docs/leaderboard/llm_r2.svg" alt="LLM track: R-squared by model" width="760"></p>

| # | Model | Type | R² ↑ |
|:-:|---|---|--:|
| 🥇 | **[Forma (Gaussian)](https://github.com/forma-lab-mccombs/forma-release)**<br><sub>5-seed Gaussian mixture</sub> | Forma | `0.3210` |
| 🥈 | **Claude Opus 4.8**<br><sub>prompted, unstructured arm</sub> | Frontier LLM | `0.1952` |
| 🥉 | **GPT-5.5**<br><sub>prompted, unstructured arm</sub> | Frontier LLM | `0.1843` |
| 4 | **Claude Sonnet 5**<br><sub>prompted, unstructured arm</sub> | Frontier LLM | `0.1654` |

<details><summary>Absolute-error track (MAE ↓), LLM sample</summary>

| # | Model | Type | MAE ↓ |
|:-:|---|---|--:|
| 🥇 | **[Forma (Laplace)](https://github.com/forma-lab-mccombs/forma-release)**<br><sub>5-seed Laplace mixture</sub> | Forma | `0.3455` |
| 🥈 | **Claude Opus 4.8**<br><sub>prompted, unstructured arm</sub> | Frontier LLM | `0.3613` |
| 🥉 | **GPT-5.5**<br><sub>prompted, unstructured arm</sub> | Frontier LLM | `0.3627` |
| 4 | **Claude Sonnet 5**<br><sub>prompted, unstructured arm</sub> | Frontier LLM | `0.3683` |

</details>

**Reading the tables**

- *Rank order is not a significance test.* The paper reports Diebold-Mariano tests against Forma.
- The LLMs are scored on their better prompt arm, the unstructured one, for all three models. The structured
  arm scores lower: Opus 4.8 `0.1834`, GPT-5.5 `0.1774`, Sonnet 5 `0.1435`.
- The LLM sample is a fixed-budget draw of 2,103 origins. The paper's LLM column also re-scores the other
  models on it; only Forma is repeated here.
- Chained GBM scores on a third, narrower sample (25 targets, 127,191,014 cells) and is not on either track here.
- Random Forest was trained without a fixed seed (a cuML issue), so a rerun reproduces the protocol, not
  the published forests bit for bit.

**Add your model.** Score it with `proforma20q evaluate --sample-mask …` (see
[Reproducing the paper's pooled tables](#reproducing-the-papers-pooled-tables)), then open a PR that adds its
rows to [`docs/leaderboard/leaderboard.csv`](docs/leaderboard/leaderboard.csv), re-runs
`python scripts/make_leaderboard.py`, and includes your forecast-file checksum and reproduction instructions.
<!-- leaderboard:end -->

---

## Evaluating an LLM

`proforma20q llm` runs a new LLM (for example `claude-opus-5-5`, or a new GPT)
through the paper's elicitation protocol with **your own API key**, and scores it
with the same `evaluate` code as Forma and the baselines. It needs a build
(WRDS), the `llm` extra, and a provider key. Sampling, prompt rendering, parsing
and scoring run offline; only `llm run` without `--dry-run` calls an API.

```bash
pip install -e '.[llm]'                      # adds the anthropic SDK + httpx

# 1. Build the data (WRDS; see Quickstart). Baselines too, to compare against.
proforma20q build && proforma20q baselines --which naive,fade

# 2. Draw the LLM sample from your build. Deterministic; prints MATCH when it
#    reproduces the pinned camera-ready sample (fingerprint 6959e3be8c6674fa).
proforma20q llm sample --out results/llm/llm_sample.csv --expect-fingerprint 6959e3be8c6674fa

# 3. Check what would be sent, and roughly how many tokens. No API call.
proforma20q llm run --model claude-opus-5-5 --sample results/llm/llm_sample.csv --dry-run

# 4. Run it. Default is the provider's native batch API (50% price): submits,
#    polls, collects. Safe to interrupt and rerun: answered origins are skipped
#    and an in-flight batch is picked up from its sidecar, never resubmitted.
#    --expect-fingerprint makes it refuse to spend anything if your sample does
#    not hash to the pinned one (a MISMATCH in step 2 means it will refuse).
export ANTHROPIC_API_KEY=...                 # or OPENAI_API_KEY for --model gpt-...
proforma20q llm run --model claude-opus-5-5 --sample results/llm/llm_sample.csv \
    --expect-fingerprint 6959e3be8c6674fa

# 5. Parse, write a standard forecast parquet, price the run, and score it on the
#    LLM sample next to the baselines.
proforma20q llm score --model claude-opus-5-5 --sample results/llm/llm_sample.csv \
    --against baselines
```

Each run lives in `results/llm/<arm>__<model>/`: `responses.jsonl` (append-only
archive of every call: completion, thinking summary, usage, stop reason, errors),
`batch.json` (batch ids), `run_meta.json` (provider, model, effort, thinking
settings, max tokens, the SHA-256 of the loaded system prompt, the sample
fingerprint, the build tag, the `anthropic-version` and SDK version, the package
version) and, after `score`, the forecast parquet, `score_report.json` and
per-metric CSVs. A rerun whose settings differ from
`run_meta.json` refuses to append (a `--dry-run` checks this too); `--overwrite`
moves the old files aside, and refuses while a batch is still uncollected.

**What counts as answered.** An origin is answered, and never re-sent, once the
model has replied: with text (a reply cut off at `max_tokens` included) or with
a refusal. Only failed calls (API or transport errors, expired batch requests,
empty replies) are retried by the next run.
`score` drops truncated replies that cover fewer than half their horizons, and
refusals, and lists both under `origins_dropped` in `score_report.json`. `--mode
sync` refuses to start while a batch is still uncollected, because its origins
would be billed twice: rerun in batch mode to collect it first.

**Options worth knowing.** `--prompt-version structured` selects the second arm
(the default, `unstructured`, is the arm in the paper's headline table). `--mode
sync [--concurrency N]` sends ordinary requests instead of a batch. `--provider`
is inferred from the model id (`claude*` → Anthropic, `gpt*`/`o*` → OpenAI);
any other id works with `--provider` set. `--base-url` and `--header 'Name:
value'` route through a gateway (Portkey and similar); none is required. The
base URL follows each provider's own convention: for Anthropic give the root
**without** `/v1` (default `https://api.anthropic.com`); for OpenAI give it
**with** `/v1` (default `https://api.openai.com/v1`). Through a gateway, batch
results are fetched through the gateway too. With a gateway header and no
`ANTHROPIC_API_KEY`, sync calls are plain HTTP carrying only the headers you
gave. The SDK is not used, so it cannot pick up an ambient credential.
`--openai-api responses` uses OpenAI's Responses API instead of Chat Completions.
`--limit N` sends a small pilot first. `proforma20q llm prompts` checks the
shipped prompts against their pinned digests. Library use: `proforma20q.llm.sample.draw_llm_sample`,
`proforma20q.llm.run.run`, `proforma20q.llm.score.build_forecast`.

**What the pipeline does.** The sample is the paper's var-block design: 133
firms whose scale account is present at the origin, contiguous blocks of 4–20
origins per firm, calendar-balanced, seed `20260615` (2,081 origins on the camera-ready build), plus
a 200-origin decoding-noise subset (`…__noise.csv`, seed `20260616`). Each origin's
prompt carries 12 quarters of history in USD millions for the primitives the firm
reports at the origin, plus its FF48 industry. The model forecasts the primitives
for up to 20 quarters. The derived items come from the accounting identities, and
each value is mapped into the benchmark's regularized space at the origin
quarter: `clip((asinh(k·v/scale) − μ)/σ, ±6)`. An origin that parses fewer than
half its horizons is dropped as truncated. The scorer is `evaluate_forecasts` on
the sample's truth rows and the common sample of every model passed in, so an LLM,
Forma and the baselines are scored on identical cells.

**Reasoning effort is a recorded setting.** `--effort paper` (the default) sends
`high` to Anthropic and `medium` to OpenAI. `--effort default` sends nothing and
lets the model decide. Any other value (`low` … `max`) is sent verbatim. Two
things to know:

- The paper's Claude runs went through a gateway that dropped
  `output_config.effort`, so they ran at the model default (`high` for those
  models). That is why `paper` means `high` for Claude.
- Claude Opus 5.5 defaults to `medium`. With `--effort default` it would run one
  level below the paper's Claude runs.

Thinking parameters follow the model. Current Claude models get adaptive thinking
(summarized) plus `output_config.effort`. A fixed 6,000-token thinking budget is
sent only to the older models that need one (Sonnet 4.5/4.6, Haiku 4.5, Opus
4.1/4.5). Unknown and future model ids default to adaptive thinking.

**Cost.** A full arm is about 2,081 requests with roughly 4k input tokens each
(~8–9M input tokens; the dry run prints the estimate; the shared system prompt is
cached on Anthropic). Most of the bill is output and thinking tokens, which vary
a lot by model and effort, so pilot with `--limit 25` and read `proforma20q llm
cost --model …` before the full run. `llm cost` and `llm score` price the
recorded usage from a small default table of list prices. Each call is priced by
how it was made: calls from a batch at the batch discount, sync calls at list. A
model id matches the table only exactly or with a date suffix (`-20260101`), so
`gpt-5.5-pro` is not priced as `gpt-5.5`. A model missing from the table gets no
price rather than a guess. Pass `--rates my_rates.yaml` for any model or
negotiated price:

```yaml
batch_discount: 0.5            # optional
models:
  my-new-model: {input: 3.0, output: 15.0, cache_read: 0.3}   # USD per million tokens
```

**Comparing with the paper's LLM column: not directly.** The paper's LLM column
was elicited on the paper's LLM sample, drawn on the paper-submission build
(fingerprint `5715abbe3f9f5c3f`, 2,103 origins), and then re-scored on the
camera-ready build. This package draws the camera-ready LLM sample from your
camera-ready build (`6959e3be8c6674fa`): a new sample of 2,081 origins that
overlaps the paper's only partly. Scores from `llm score` are therefore comparable with
each other and with Forma and the baselines on the same sample, but not with
the numbers in the [LLM track table](#llm-track). A fresh WRDS pull is a newer
Compustat vintage and may not reproduce the pinned fingerprint. `llm sample` then
prints MISMATCH, and its scores are comparable only with runs on the same sample.
Reference forecasts for the paper's models on the camera-ready LLM sample, which would let a
new model be ranked against them without re-querying, are planned as a gated
Hugging Face artifact. They are not part of this package yet.

> **Keep LLM-track files out of git.** The sample CSVs list firm identifiers
> and origins from your build. The dry-run request, `responses.jsonl` (which
> logs every prompt unless you pass `--no-log-prompts`) and the forecast parquet
> contain Compustat-derived values. They are written under `results/`, which is
> git-ignored. Do not move them into the tree or attach them to a PR.

---

## Reproducing the canonical build

Compustat is **revised over time**, so a fresh WRDS pull today will not be
bit-identical to the canonical snapshot.

> **Bit-for-bit md5 equality with `checksums.json` is not achievable, and is not
> the target.** Three independent reasons, none removable by pinning
> dependencies: the canonical artifacts were written by a *different
> implementation* (the internal research repo) that agrees with this one to
> float32 epsilon rather than exactly; that implementation emits rows in a
> different order — `(year, firm, quarter)` vs `(firm, quarter)` here — and both
> file md5s and per-column hashes are position-sensitive; and Compustat is
> revised. Earlier releases presented md5 equality as the primary check. It never
> could have passed. **The supported check is the drift report below.**

1. **Pin the environment.** For a rebuild against pinned dependencies:
   ```bash
   pip install -r requirements-lock.txt
   ```
   It pins the **direct** dependencies (no hashes; transitive deps float), so two
   people on the same Compustat vintage get the same numbers. It is *not* the
   environment that produced the canonical artifacts — see the file's own header.
2. **Pin the query.** The exact WRDS SQL lives in `src/proforma20q/download.py`;
   the sample window and filters are in `src/proforma20q/configs/task.yaml`.
3. **Pin the target space.** Build with `--reg-stats canonical` so your targets
   are normalized against the published camera-ready statistics rather than re-estimated
   from your own vintage — see [Which reg-stats?](#which-reg-stats-the-flag-that-changes-your-ground-truth).
   The statistics are gated; the build fetches and md5-verifies them on first
   use, and **fails rather than silently re-estimating** — a re-estimated target
   space shares ~0% of its target cells with the published one.
4. **Publish statistics, not data.** `src/proforma20q/checksums.json` holds file
   md5s plus, per tabular artifact, the row/column counts — all Apache-2.0,
   since a hash is not the hashed content. The **per-column distribution
   summary** (coverage, mean, sd, p05/p50/p95 of the regularized values) is what
   makes drift *comparable* where a hash cannot be, but it is Compustat-derived,
   so it ships from the [gated dataset repo](#code-and-data-are-licensed-separately)
   as `checksums/canonical_column_stats.json` and `report-drift` fetches it.
   Provenance: the md5 pins and the distribution summary both come from the
   canonical camera-ready build itself: the *internal* research builder's output,
   `r14_node_optionD_indfe_val8`. This package's builder, run on the same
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
   For each artifact it reports the row-count delta and the worst per-column
   move in mean, sd and coverage, then returns **PASS/FAIL** against documented
   thresholds and **exits non-zero on FAIL**.

   > If the canonical statistics cannot be fetched, the verdict is **NOT
   > VERIFIED** and the command **exits non-zero**. It never degrades to a pass
   > or a quietly skipped step: the promise is *verified by published
   > checksums*, so an unreachable reference means unverified, and a check the
   > user believes ran but did not is worse than no check. `--reference <dir>`
   > computes its statistics locally and needs no gate.

   It also checks the build's
   [id maps](#if-you-train-on-the-tuple-view-the-id-maps) against the pinned
   canonical reference: account/industry orderings must match exactly
   (embedding permutation is a FAIL); the firm map is checked for the ordering
   rule and a bounded count delta.

   | threshold | value |
   |---|---|
   | split row count, relative | ≤ 1% |
   | per column, \|Δ mean\| (z units) | ≤ 0.05 |
   | per column, \|Δ sd\| (z units) | ≤ 0.05 |
   | per column, \|Δ coverage\| (fraction finite) | ≤ 0.02 |

   Calibration, measured on the camera-ready build: the same task built by this package versus the
   internal builder off the same panel gives **0 of 2,497 columns out of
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

   > The **previous** metric — the fraction of per-column *hashes* that differ —
   > read **100.0% for both** of those cases, because one changed cell in 1.34M
   > flips a whole column's hash. It is retained only for an old
   > `checksums.json`, is labelled as not a drift measure, and never decides
   > pass/fail.

**Definition of done for a reproduction:** a fresh machine + WRDS login →
`build --reg-stats canonical` completes → `report-drift` returns **PASS** (exit
0) → `evaluate` on the shipped baseline forecasts reproduces the published
naive / fade / ElasticNet numbers on the Full-sample mask.

---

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
    --sample-mask data/artifacts/full_sample_mask_bits.npy
```

The mask comes in two interchangeable forms, and **which one you need depends on
your vintage**:

| form | matches by | survives vintage drift? |
|---|---|---|
| grid-aligned bit array (`.npy`, `np.packbits` of the canonical cell order — no firm identifiers) | **position** | **not alone** — it is a bitmap over an exact 395,535-row set; pair it with the canonical row index below |
| bit array **+ `--grid-rows`** (the published row index) | **value** | **yes** — the bitmap is realigned onto your grid by `(firm, origin)` |
| keys table (`firm, target, origin, horizon`) | **value** | **yes** — but building it needs the canonical `tabular_test`, which is not published |

**The prebuilt grid-aligned mask comes from the gated dataset repository**
([`full_sample_mask_bits.npy`](#data--artifacts), 74 MB; md5 `5a36dd44…`, pinned
in [`scripts/full_sample_mask.manifest.json`](scripts/full_sample_mask.manifest.json)).
It is Compustat-derived, so it is not bundled in this Apache-2.0 tree — fetch it
and the row index once, into the directory the commands here use:

```bash
python scripts/download_artifacts.py --out data/artifacts \
    --only full_sample_mask_bits.npy full_sample_grid_rows.parquet
```

That is everything the command above needs — *if* your `tabular_test` is
row-identical to the canonical one. It will not be: Compustat is revised, so a
fresh pull drifts. **Pass the canonical row index alongside it and the
bitmap works anyway** — the index came down with the same command
([`data/artifacts/full_sample_grid_rows.parquet`](#data--artifacts), 2.0 MB):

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
> coverage would instead change the sample itself. (On the paper-submission build, a vintage
> with 0.24% test-row drift realigned 99.74% of cells, with the same
> sixth-decimal outcome.)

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

The ElasticNet row scores the research pipeline's camera-ready forecast with this
repo's `evaluate`. That forecast comes from the same scikit-learn estimator
and grid as `baselines --which elasticnet`. Its R² (0.28248669203808174) and
MAE (0.4488147199216988) agree with the research pipeline's to the last
digit. The forecast was not regenerated with this package's `baselines`
command; see the memory note under
[Reference baselines](#reference-baselines) before running it yourself.

**Sub-sample analysis.** The same flag scores any narrower pool — e.g. a mask
intersected with a model that only covers 25 targets (the paper's GBM column,
127.2 M cells) or a fixed-budget origin subsample (the LLM column, 2.16 M cells).
Those masks are *not* part of standard scoring; they are examples of the
sub-sample analyses the package enables for entrants with structural or budgetary
coverage limits.

---

## Code and data are licensed separately

**Code: Apache-2.0.** Everything in this repository — the package, the scripts,
the configs, the FF48 SIC ranges, the synthetic fixtures in `examples/`, and
the md5 file digests in `src/proforma20q/checksums.json` — is Apache-2.0 and
carries no usage restriction. A hash of a file is not that file's content.

**Data: Forma Non-Commercial Research Licence.** Compustat
reaches us through a WRDS licence that is non-commercial, and the underlying
rights are the University's. Apache-2.0 grants commercial use, so
Compustat-derived material cannot ship under it. Those artifacts are published
from gated Hugging Face repositories instead and fetched on demand:

| artifact | where | fetched by |
|---|---|---|
| `reference/regularization_stats.parquet` — per-`(feature, quarter)` `mu`/`sigma`/`k`, the target space | [`forma-lab-mccombs/forma`](https://huggingface.co/forma-lab-mccombs/forma) (model) | `build --reg-stats canonical` |
| `checksums/canonical_column_stats.json` — per-column coverage/mean/sd/p05/p50/p95 | [`forma-lab-mccombs/proforma-20q-artifacts`](https://huggingface.co/datasets/forma-lab-mccombs/proforma-20q-artifacts) (dataset) | `report-drift` |
| the coverage bitmap, its row index, and the released forecasts | same dataset repo | `scripts/download_artifacts.py` |

The regularization statistics sit with the model weights, not with the bundle,
so the `(mu, sigma, k)` defining the target space have a single source of truth
shared with the trained models.

The two repositories carry two variants of the licence, and the difference is
deliberate. The dataset bundle is under the **WRDS-Conditioned** variant
(v1.0): your rights are conditioned on holding your own current Compustat/WRDS
licence — an acceptance click, not a capability, since every user of those
artifacts already holds one; without it there is no panel to score against. The
model repository — and with it the regularization statistics — is under the
**plain** variant (v1.0): no firm-level value can be reconstructed from the
weights or the aggregate statistics, so downloading them requires no WRDS
entitlement. Both variants are non-commercial only, no redistribution,
attribution required, with all commercial rights reserved to The University of
Texas at Austin.

The licence texts are **not** reproduced in this repository — that would put
non-commercial grants inside an Apache-2.0 tree, which is the exact confusion
the split exists to prevent. Each ships as `LICENSE.md` in its gated repository
and is what the gate presents for acceptance; the `LICENSE` file here is
Apache-2.0 and governs the code alone.

Both gates are **automatic** — any Hugging Face account can accept the terms
and get immediate access. Authenticate once with `huggingface-cli login` (or
set `HF_TOKEN`), then:

```bash
pip install -e .[data]
```

> **Coarseness is not the test.** Six aggregate moments over a 600,000-row
> column reveal nothing firm-level — but they are still *derived* from a
> non-commercially-licensed source, and derivation is what the WRDS terms
> attach to. Gating the regularization statistics while shipping the column
> statistics as "just aggregates" would be an inconsistency, so both are gated.

Earlier releases did distribute the regularization statistics, the bitmap and
the row index under Apache-2.0. Those copies remain public and that grant is
irrevocable; this describes what is distributed **going forward**.

### What is credential-free

`validate` and `evaluate` against `examples/` touch none of this — no WRDS
login, no Hugging Face token, no network:

```bash
proforma20q validate examples/example_forecast.parquet
proforma20q evaluate examples/example_forecast.parquet --truth examples/example_truth.parquet
```

---

## Data & artifacts

**No firm-level WRDS-derived *values* are distributed** — you rebuild the
tabular/tuple artifacts yourself from your own Compustat licence
(`proforma20q build`). The released bundle (~18.3 GB total) is served from the
[gated dataset repository](https://huggingface.co/datasets/forma-lab-mccombs/proforma-20q-artifacts),
which is the sole source for every file below. Fetch and verify them with:

```bash
python scripts/download_artifacts.py --out data/artifacts
python scripts/download_artifacts.py --only full_sample_grid_rows.parquet   # or a subset
```

Every file is md5-checked against the pins below before it is accepted: a
download lands under `<name>.unverified` and is renamed to the real filename
only once it verifies, so a truncated or substituted file fails loudly instead
of scoring silently against the wrong bytes — and the rejected bytes are left
behind under that name for inspection. Exhibit labels refer to the paper's
Table 1 (Panel A = squared-error track, Panel B = absolute-error track):

| artifact | size | md5 | for |
|---|---|---|---|
| `forma_fgrid__pf_full__test__predictions.parquet` | 3.7 GB | `2994e73f…` | canonical camera-ready **Forma** 5-seed Gaussian mixture (squared-error track). Pool your model against it to reproduce the **Panel A** Full column, or rebuild the mask from it. |
| `ffnn_linear_b50__pf_full__test__predictions.parquet` | 4.8 GB | `a6b331f4…` | **FFNN (linear)** 5-seed mixture — Panel A comparator row. |
| `ffnn_large_b50__pf_full__test__predictions.parquet` | 4.8 GB | `a7beb784…` | **FFNN (large)** 5-seed mixture — Panel A comparator row. |
| `forma_lap05_fgrid__pf_full__test__predictions.parquet` | 3.7 GB | `81c137a3…` | canonical camera-ready **Forma** Laplace mixture (absolute-error track) — the **Panel B** Full column. |
| `forma_lap05_fgrid__pf_full__test__predictions.nll.json` | 33 B | `a3d8659a…` | the Laplace file's **family sidecar**. Keep it next to the parquet (the evaluator reads `{stem}.nll.json`); without it the file is **silently scored as Gaussian**. |
| `full_sample_mask_bits.npy` | 74 MB | `5a36dd44…` | the 379,859,933-cell Full-sample mask (grid-aligned packbits, no firm ids); pass to `evaluate --sample-mask`. |
| `full_sample_grid_rows.parquet` | 2.0 MB | `3a6cfbc9…` | the canonical **row index** (`grid_row, firm, origin`) the mask is a bitmap over — 395,535 rows. Pass as `evaluate --grid-rows` to apply the mask to a vintage-drifted rebuild; see [the mask section](#reproduce-the-papers-pooled-columns). It carries gvkeys, hence the gate. |
| `coverage_by_horizon.csv` | 3.3 KB | `49850752…` | the **per-horizon calibration series** behind the paper's coverage claim — horizons 1–20 plus a pooled row, with `mean_pit`, `z2_mixture`, `crps_mixture` and central-interval coverage at nominal 50/80/90/95% for the canonical Forma 5-seed Gaussian mixture. |

The mask and its row index **used to ship in this repository** under
`artifacts/`. They are Compustat-derived, so they now come from the gated
dataset repository with everything else — download them once and pass the paths
to `evaluate`:

```bash
python scripts/download_artifacts.py --only full_sample_mask_bits.npy full_sample_grid_rows.parquet
```

> **Joining these files to your own build:** `origin`/`quarter` in the forecasts
> is a quarter-*end* timestamp at **microsecond** precision, while a canonical
> `tabular_test` stores nanoseconds — `…23:59:59.999999` vs `…23:59:59.999999999`,
> which are **not equal** as raw timestamps. `proforma20q` is immune (it
> canonicalizes every origin to a calendar quarter), but a hand-written
> `pd.merge` on the raw column silently returns nothing. Compare on
> `pd.to_datetime(s).dt.to_period("Q")`. `full_sample_grid_rows.parquet` sidesteps
> this by storing `origin` as a plain ISO date.

They hold only **model outputs — no firm-level values**. This release covers
the **point track (Panels A and B)**; the density track (Panel C — exact
mixture NLL/CRPS) needs the five per-seed forecasts and is out of scope here
([#3](https://github.com/forma-lab-mccombs/proforma-20q/issues/3) tracks it).

### Calibration series

`coverage_by_horizon.csv` is the per-horizon series the paper points at when it
reports pooled central-interval coverage of **71.1 / 88.7 / 93.2 / 95.4%** at
nominal 50/80/90/95% — the claim that Forma's intervals never under-cover at
any horizon. The file carries all 20 horizons plus the pooled row, so that
statement can be checked horizon by horizon rather than taken on the pooled
summary alone. Every model publishes its series under its own
`calibration/<model>_calibration/` directory in the dataset repository — this
one is `forma_fgrid`. The comparators (`chronos_raw`, `ffnn_large_b50`,
`ffnn_linear_b50`, `forma_lap05_fgrid`) sit beside it there; they are not in
the download manifest, since the paper's coverage credential is the canonical
Gaussian mixture.

### Documentation

| artifact | what it is |
|---|---|
| [`docs/release_documentation.pdf`](docs/release_documentation.pdf) | Detailed technical documentation in three parts: **A** the data pipeline (sample formation, splits, regularization, the 78-item universe, availability, and the accounting identities), **B** model training/implementation detail and every competitor's exact specification, **C** the LLM benchmark protocol with the prompts reproduced in full. |
| [`docs/prompts/`](docs/prompts/) | The byte-exact system prompts for both elicitation arms, with published SHA-256 anchors ([`docs/README.md`](docs/README.md)). Part C's typeset copies are ASCII transliterations; these files are the originals. |

> **This repository holds the canonical `release_documentation.pdf`**
> (`sha256 23e8e565f19ab6d01c5698233f09e072984e9d292c9d63cce50381c6d19b3b7b`).
> A byte-identical copy also ships in the companion model repository, so that
> anyone holding only that repository still has Parts B and C, which describe
> its code. If the two digests ever differ, this copy wins — regenerate both
> together.

### Dollar-space forecasts, and the truth panel they merge against

The benchmark scores in the regularized (asinh z-score) target space. A separate
release,
[`forma-lab-mccombs/forma-usd-forecasts`](https://huggingface.co/datasets/forma-lab-mccombs/forma-usd-forecasts)
(gated dataset), carries the same Forma forecasts back-transformed to **millions
of USD** — for readers who want to use them without reimplementing the
normalization chain. It ships predictive quantiles rather than a standard
deviation: the inverse transform is `sinh`, which is asymptotically exponential,
so a Gaussian in z-space has a heavy right tail in dollars and a mirrored one
into negative dollars — a standard deviation would be dominated by the top few
percent of cells.

It cannot ship the realized values, which are verbatim Compustat. Rebuild them
from your own pull:

```bash
python scripts/build_usd_truth.py --compustat your_fundq.parquet --out data/usd_truth.parquet
```

**Do not merge raw Compustat columns against those forecasts.** 26 of the 78
targets either do not exist under those names or do not mean the same thing
under them: 20 are quarterly flows de-cumulated from a fiscal-YTD item, and 6
are computed. `wcapq` is the one that bites — Compustat ships a column by that
name, it merges cleanly, and the benchmark defines it as `actq - lctq`. The
script imports `convert_ytd_to_quarterly`, `add_computed_features` and the
target universe from `proforma20q` rather than restating them, so it resolves
targets through the same code path as `proforma20q build`. A computed target is
emitted only if it was actually recomputed — never by falling back to a
like-named native column.

**Pull with the canonical filters.** `comp.fundq` carries several format
variants per firm-quarter; the universe is `indfmt=INDL, datafmt=STD, consol=C,
popsrc=D` ([`task.yaml`](src/proforma20q/configs/task.yaml), `universe.compustat_filters`).
Include those four columns and the script applies the filters itself. Without
them it cannot, and warns: de-duplication would otherwise keep whichever variant
your query happened to return last.

| step | output rows | wall | peak RSS |
|---|---|---|---|
| 200 k firm-quarters, ~53 % of cells populated | 8.3 M | 2.3 s | 1.4 GB |
| 800 k firm-quarters, ~53 % populated | 33.4 M | 10.0 s | 5.2 GB |
| 800 k firm-quarters, all 78 targets populated | 62.4 M | 15.3 s | 9.0 GB |

Cost scales with **output** rows at roughly **0.13–0.15 GB per million**,
dominated by the assembled long frame and its `object`-dtype sort rather than by
any intermediate. Density is what decides where in that range you land: the
canonical ~2.0 M firm-quarter panel is **~12 GB at the sparsity Compustat
actually has, and ~21 GB if every target were populated**. Restrict with
`--targets` if that is tight. (Not to be confused with a *full-coverage
forecast*, which this README defines elsewhere as 617,034,600 rows — a different
quantity.)

---

## Task definition = single source of truth

Everything that defines the benchmark is in
[`src/proforma20q/configs/task.yaml`](src/proforma20q/configs/task.yaml)
(splits, targets, horizons, transform hyperparameters, size proxy, industry FE),
with the 78-item universe in `feature_sets.yaml` and the FF48 SIC ranges in
`ff48_sic_ranges.json`. Changing any of these defines a *different* benchmark and
invalidates published checksums and leaderboard numbers.

## Probabilistic track status

The point-forecast metrics (R²/MAE/MSE) and the single-family NLL/CRPS/calibration
metrics are final. Mixture NLL, PIT histograms, and Diebold–Mariano tests are
being finalized in the main research repo and will be ported here to match the
paper's evaluation to the digit — tracked, not forked.

## License

Code is licensed **Apache-2.0** (see [LICENSE](LICENSE) / [NOTICE](NOTICE)). **No
firm-level data is distributed** (see [Data & artifacts](#data--artifacts)); you
are responsible for your WRDS/Compustat license.
The FF48 industry classification derives from the Kenneth R. French Data Library.

If you use ProForma-20Q, please cite it — see [CITATION.cff](CITATION.cff).
