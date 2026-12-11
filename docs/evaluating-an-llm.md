# Evaluating an LLM

[← README](../README.md)

`proforma20q llm` runs a new LLM (for example `claude-opus-5-5`, or a new GPT)
through the paper's elicitation protocol with **your own API key**, and scores it
with the same `evaluate` code as Forma and the baselines. It needs a build
(WRDS), the `llm` extra, and a provider key. Sampling, prompt rendering, parsing
and scoring run offline; only `llm run` without `--dry-run` calls an API.

Prompts contain Compustat-derived values; confirm that your Compustat licence and your provider's data-retention terms permit sending them before you run.

**This is not a memorization-free test.** The panel is latest-vintage
Compustat, not point-in-time: the history in each prompt and the truth it is
scored against carry restated values, not the figures first reported. The
prompts carry no firm identifier and only relative quarters (`Q-11` … `Q0`),
but the histories and outcomes are public filings from the test period
(2010–2024), which a model may have seen in training. No training-cutoff rule
or re-identification test is applied, so an LLM's score may include what it
remembers.

```bash
pip install -e '.[llm]'                      # adds the anthropic SDK + httpx

# 1. Build the data (WRDS; see the README's Quickstart). Baselines too, to compare against.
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
#    not hash to the pinned one. If step 2 printed MISMATCH, stop here and read
#    "Entering the LLM track" below before spending any API credit.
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
origins per firm, calendar-balanced, seed `20260615` (2,081 origins on the [camera-ready build](reproducing.md#camera-ready-and-paper-submission-builds)), plus
a 200-origin decoding-noise subset (`…__noise.csv`, seed `20260616`). Each origin's
prompt carries 12 quarters of history in USD millions for the primitives the firm
reports at the origin, plus its FF48 industry. The model forecasts the primitives
for up to 20 quarters. The derived items come from the accounting identities, and
each value is mapped into the benchmark's regularized space at the origin
quarter: `clip((asinh(k·v/scale) − μ)/σ, ±6)`, the same rule as for any
dollar-space model ([dollar-forecasts.md](dollar-forecasts.md)). An origin that parses fewer than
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

**Cost.** A full arm is about 2,081 requests with about 8k input tokens each for
the default prompt (8,214 measured on Claude models; ~17M input tokens in all;
the shared system prompt is cached on Anthropic). The dry run prints a rough
characters ÷ 4 estimate, which can come out well below the measured count. Most of the bill is output and thinking tokens, which vary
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

## Entering the LLM track

**New entries** are produced with `proforma20q llm` on the
[camera-ready build's](reproducing.md#camera-ready-and-paper-submission-builds)
LLM sample (fingerprint `6959e3be8c6674fa`, 2,081 origins) and are listed in
the [LLM track](../README.md#llm-track). A fresh WRDS pull can draw a slightly
different sample. If `llm sample --expect-fingerprint 6959e3be8c6674fa` prints
MISMATCH, the run would not be on the leaderboard's sample and cannot enter the
track as is: open an issue before spending API credit. Submit as described in
[SUBMISSION.md](../SUBMISSION.md#adding-a-model-to-the-leaderboard): give the
sample fingerprint and your model's coverage in the PR description, and the
maintainers record them in the leaderboard CSV (`sample` and `coverage`
columns).

**The paper's three LLM entries** were elicited on the
[paper-submission build's](reproducing.md#camera-ready-and-paper-submission-builds)
LLM sample (fingerprint `5715abbe3f9f5c3f`, 2,103 origins) and then re-scored
on the camera-ready build. The two samples are drawn by the same design and
differ only slightly in composition, so scores on them are close but not
strictly like-for-like. The leaderboard marks which sample each entry used: an
LLM-track row whose sample is not the track's default carries a dagger and a
note naming its sample.

Within one sample, scores from `llm score` are directly comparable with each
other and with Forma and the baselines, which are scored on the same cells.
Reference forecasts for the paper's models on the camera-ready LLM sample, which would let a
new model be ranked against them without re-querying, are planned as a gated
Hugging Face artifact. They are not part of this package yet.

> **Keep LLM-track files out of git.** The sample CSVs list firm identifiers
> and origins from your build. The dry-run request, `responses.jsonl` (which
> logs every prompt unless you pass `--no-log-prompts`) and the forecast parquet
> contain Compustat-derived values. They are written under `results/`, which is
> git-ignored. Do not move them into the tree or attach them to a PR.
