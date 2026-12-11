<!--
Leaderboard submission. The rules are in SUBMISSION.md, "Adding a model to the leaderboard".
Do not commit or attach the forecast file, the truth file, gated artifacts or LLM-track files:
they are Compustat-derived.
-->

## Model

- **Name and `model_id`:**
- **Track:** Full / LLM
- **Public repository with the model code, training code and configuration:**
- **Family** (`Forma`, `Machine learning`, `Statistical`, `Foundation model`, `Frontier LLM`, or a proposed new one):

## How it was produced

Exact commands, from `proforma20q build` to the forecast file and the `evaluate` call:

```bash

```

- **Package version** (`proforma20q --version`) and commit:
- **Build provenance:** the `target space :` line printed by `proforma20q report-drift`:
- **`report-drift` verdict and exit code:**

## Score

Full output of `proforma20q evaluate … --sample-mask data/artifacts/full_sample_mask_bits.npy --grid-rows data/artifacts/full_sample_grid_rows.parquet`
(Full track), or of `proforma20q llm score` (LLM track):

```text

```

- **R²** (and **MAE** if you have a median forecast):
- **`n_complete`:**
- **Your model's coverage** (from its `Coverage by model` line):
- **Forecast file md5:**
- **Where the forecast file is kept** (not in this PR):

## LLM track only

- **Model id, prompt arm, effort** (from `run_meta.json`):
- **Sample fingerprint** (`proforma20q llm sample --expect-fingerprint 6959e3be8c6674fa` printed MATCH?):
- **Origins dropped** (`origins_dropped` in `score_report.json`):

## Checklist

- [ ] Rows added to `docs/leaderboard/leaderboard.csv` (`r2`, plus `mae` for a median forecast); `cells` is the track's canonical sample size, not my `n_complete`.
- [ ] `python scripts/make_leaderboard.py` re-run, and `python scripts/make_leaderboard.py --check` exits 0.
- [ ] Scored against a build made with `--reg-stats canonical`.
- [ ] No Compustat-derived file is committed or attached.
