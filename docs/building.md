# Building the data

[← README](../README.md)

What you need from WRDS, how to authenticate without locking your account,
what `proforma20q build` produces and costs, and the details of the build that
affect your model.

## Data access

ProForma-20Q is a **protocol, not a dataset**. Every artifact is rebuilt from
your own Compustat licence, so the benchmark cannot be run at all without the
access below.

| source | used for | required? |
|---|---|---|
| WRDS account | all data access, via the [`wrds`](https://pypi.org/project/wrds/) client | **yes** |
| Compustat Fundamentals Quarterly (`comp.fundq`) | the 78 statement items | **yes** |
| Compustat `comp.co_industry` | SIC/NAICS → FF48 industry dummies, and the financial-sector exclusion | **yes** |

No CRSP entitlement is needed (see [No CRSP link filter](#no-crsp-link-filter)).

## Authenticate to WRDS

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
[AGENTS.md](../AGENTS.md) first.

**4. Verify once:**

```bash
python -c "import wrds; db = wrds.Connection(wrds_username='<user>'); print(db.raw_sql('select count(*) from comp.fundq limit 1')); db.close()"
```

## Running the build

```bash
proforma20q build --wrds-user <your_wrds_user>
# -> authenticates ONCE (see above; expect a Duo push)
# -> downloads Compustat, processes both views, verifies checksums
proforma20q report-drift
# -> the PASS/FAIL vintage-drift verdict (see docs/reproducing.md)
```

The build ends with a **bit-exact md5 verification**, and on any fresh WRDS
pull it will print `mismatch` for every artifact and `ALL MATCH: False`. That
is expected — Compustat is revised, so bit-exact equality with the canonical
snapshot is not achievable ([details](reproducing.md#reproducing-the-canonical-build)). The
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
…). Such a panel has been trimmed to CRSP link windows and so is a different
universe. Re-download it with `proforma20q download`, or drop the trim yourself
before building.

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
single query instead; `--all-columns` pulls every column with `SELECT f.*` (~7.9× more
data, ~100 GB peak over 1970–2024 — it does not complete on an ordinary
machine). `build --raw` applies the same projection when reading the panel, so
an existing `SELECT f.*` parquet costs no more than a projected one.

### Which reg stats: the flag that changes your ground truth

`--reg-stats` selects the statistics that define the **regularized target
space**, i.e. the ground truth you are scored against. It is not a tuning knob:

| value | meaning |
|---|---|
| `canonical` **(default)** | pin the published statistics (fetched from the gated model repository and md5-verified; see [Code and data are licensed separately](data-and-licensing.md#code-and-data-are-licensed-separately)). Your targets are the leaderboard's targets. |
| `estimate` | re-estimate `mu`/`sigma`/`k` from *your* panel's train split. A different ground truth — scores are **not comparable** to anything published. |
| *a path* | pin an explicit `regularization_stats__*.parquet`. |

Building twice from an identical panel and toggling only this flag gave **0.0%
of target cells identical** and a mean |Δz| of 0.83 in a space clamped to
|z| ≤ 6, plus a 6-row change in the train split. (That magnitude was measured on
a synthetic panel whose scale distribution is unlike Compustat, so 0.83
overstates the real gap — the mechanism and the row-count change are real
regardless.) Two researchers both "following the instructions" would otherwise score
against different truth and produce non-comparable numbers, which is why the
default is pinned and the build prints which space it used.

### No CRSP link filter

The universe is `comp.fundq` plus `comp.co_industry` and nothing else, and the
raw panel is written as `compustat_fundq.parquet`. The sample is deliberately
**not** trimmed to CRSP-Compustat link windows (`crsp.ccmxpf_lnkhist`).

Why: such a trim removes firm-quarters for reasons that have nothing to do with
Compustat data quality — the pre-IPO, private-period and post-delisting quarters
of linked firms — and nothing downstream needs CRSP columns. On the canonical
(Sep-2025) vintage it would remove **292,812 of 2,001,259 raw rows (14.6%)** and
144 gvkeys entirely, and it duplicates multiply-linked rows. Without it the
processed panel is **1,341,851 firm-quarters**, against 1,173,598 with it
(×1.14).

Two consequences for reproducers. **No CRSP entitlement is needed.** And a raw
panel carrying CRSP link columns (`permno`, `permco`, `linkdt`, …) has been
trimmed, so `build` refuses it rather than quietly building a different universe
that looks canonical.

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
[`src/proforma20q/reference/account_id_map__<suffix>.csv`](../src/proforma20q/reference)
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
post-filter panel is financial by NAICS (sector 52). Both behaviours match the authors' research pipeline and are
documented in `task.yaml`.

## Task definition = single source of truth

Everything that defines the benchmark is in
[`src/proforma20q/configs/task.yaml`](../src/proforma20q/configs/task.yaml)
(splits, targets, horizons, transform hyperparameters, size proxy, industry FE),
with the 78-item universe in `feature_sets.yaml` and the FF48 SIC ranges in
`ff48_sic_ranges.json`. Changing any of these defines a *different* benchmark and
invalidates published checksums and leaderboard numbers.
