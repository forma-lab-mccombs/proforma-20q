# Data, artifacts and licensing

[← README](../README.md)

Why code and data are licensed separately, every released artifact with its
md5 pin, and the companion releases.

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

### What the licences require

The licence text shipped as `LICENSE.md` in each gated repository governs:
[`forma-lab-mccombs/forma`](https://huggingface.co/forma-lab-mccombs/forma) (plain
variant) and
[`forma-lab-mccombs/proforma-20q-artifacts`](https://huggingface.co/datasets/forma-lab-mccombs/proforma-20q-artifacts)
(WRDS-Conditioned variant). This section is a plain-language summary, not the
licence. Quotations are from the dataset repository's text (version 1.0).

- **Non-commercial research use only**, for both variants. The dataset licence
  (§1) says: "Use by or on behalf of a commercial entity, or in the development,
  testing, marketing, or operation of any commercial product or service —
  including any investment, trading, or advisory activity — is **not**
  Non-Commercial Research Use." For commercial licensing enquiries, the licence
  names "UT Discovery to Impact at `ip@discoveries.utexas.edu`".
- **Your own Compustat/WRDS entitlement for the dataset repository's files**
  (the Full-sample mask and its row index, the released forecasts, the drift
  statistics). The dataset licence (§3): "Your rights under Section 2 are
  conditioned on your holding, for the entire period of your use, a current and
  valid licence to the relevant Compustat data through WRDS or directly from
  S&P Global Market Intelligence." A Hugging Face account lets you download the
  files; it does not by itself give you that entitlement.
- **No redistribution.** Do not commit, attach or re-host the gated files. The
  dataset licence (§4) adds: "Publishing aggregate research results — tables,
  figures, summary statistics, and evaluation metrics computed from the
  Licensed Materials — is permitted and encouraged, provided those results do
  not disclose firm-level values from the Underlying Data."
- **Attribution required.** The dataset licence (§5): "Any publication or
  public presentation of work using the Licensed Materials must cite the
  accompanying paper (see `CITATION.cff`) and state that Forma outputs were
  used." The paper's citation is in [`CITATION.cff`](../CITATION.cff).

### Getting access

Both gates are **automatic** — any Hugging Face account can accept the terms
and get immediate access. Accept them on both repositories, install the client
and authenticate once:

```bash
pip install -e '.[data]'
hf auth login            # huggingface_hub 1.x; older versions: huggingface-cli login. Or set HF_TOKEN
```

`build` and `report-drift` name the cause when a fetch fails. If the Hub cannot
be reached, `build` exits 2 and `report-drift` reports NOT VERIFIED (exit 3),
naming the network as the reason (or FAIL, exit 1, if something in the build has
definitely failed anyway). A 404 is reported as the repository not containing
the file or revision. If the Hub answers with an HTTP error such as
429 (rate limited), the message says "answered HTTP 429", with the same exit
codes: wait, or authenticate (`HF_TOKEN`) for a higher limit. Neither case is a reason to build with
`--reg-stats estimate`.

> **Coarseness is not the test.** Six aggregate moments over a 600,000-row
> column reveal nothing firm-level — but they are still *derived* from a
> non-commercially-licensed source, and derivation is what the WRDS terms
> attach to. Gating the regularization statistics while shipping the column
> statistics as "just aggregates" would be an inconsistency, so both are gated.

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
| `forma_fgrid__pf_full__test__predictions.parquet` | 3.7 GB | `2994e73f…` | canonical **Forma** 5-seed Gaussian mixture (squared-error track). Pool your model against it to reproduce the **Panel A** Full column, or rebuild the mask from it. |
| `ffnn_linear_b50__pf_full__test__predictions.parquet` | 4.8 GB | `a6b331f4…` | **FFNN (linear)** 5-seed mixture — Panel A comparator row. |
| `ffnn_large_b50__pf_full__test__predictions.parquet` | 4.8 GB | `a7beb784…` | **FFNN (large)** 5-seed mixture — Panel A comparator row. |
| `forma_lap05_fgrid__pf_full__test__predictions.parquet` | 3.7 GB | `81c137a3…` | canonical **Forma** Laplace mixture (absolute-error track) — the **Panel B** Full column. |
| `forma_lap05_fgrid__pf_full__test__predictions.nll.json` | 33 B | `a3d8659a…` | the Laplace file's **family sidecar**. Keep it next to the parquet (the evaluator reads `{stem}.nll.json`); without it the file is **silently scored as Gaussian**. |
| `full_sample_mask_bits.npy` | 74 MB | `5a36dd44…` | the 379,859,933-cell Full-sample mask (grid-aligned packbits, no firm ids); pass to `evaluate --sample-mask`. |
| `full_sample_grid_rows.parquet` | 2.0 MB | `3a6cfbc9…` | the canonical **row index** (`grid_row, firm, origin`) the mask is a bitmap over — 395,535 rows. Pass as `evaluate --grid-rows` to apply the mask to a vintage-drifted rebuild; see [the mask section](reproducing.md#reproducing-the-papers-pooled-tables). It carries gvkeys, hence the gate. |
| `coverage_by_horizon.csv` | 3.3 KB | `49850752…` | the **per-horizon calibration series** behind the paper's coverage claim — horizons 1–20 plus a pooled row, with `mean_pit`, `z2_mixture`, `crps_mixture` and central-interval coverage at nominal 50/80/90/95% for the canonical Forma 5-seed Gaussian mixture. |

To score on the Full sample you need only the mask and its row index —
download them once and pass the paths to `evaluate`. `--out` defaults to
`data/artifacts`; it is spelled out here and in the README so the paths you
pass to `evaluate` match:

```bash
python scripts/download_artifacts.py --out data/artifacts \
    --only full_sample_mask_bits.npy full_sample_grid_rows.parquet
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
| [`docs/release_documentation.pdf`](release_documentation.pdf) | Detailed technical documentation in three parts: **A** the data pipeline (sample formation, splits, regularization, the 78-item universe, availability, and the accounting identities), **B** model training/implementation detail and every competitor's exact specification, **C** the LLM benchmark protocol with the prompts reproduced in full. |
| [`docs/prompts/`](prompts/) | The byte-exact system prompts for both elicitation arms, with published SHA-256 anchors ([`docs/README.md`](README.md)). Part C's typeset copies are ASCII transliterations; these files are the originals. |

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

In this panel `quarter` is the **realized** quarter, not the origin;
`--quarter-column target_quarter` writes it under that name. To submit dollar
forecasts of your own, see [dollar-forecasts.md](dollar-forecasts.md).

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
popsrc=D` ([`task.yaml`](../src/proforma20q/configs/task.yaml), `universe.compustat_filters`).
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
forecast*, which [AGENTS.md](../AGENTS.md) puts at 617,034,600 rows — a different
quantity.)
