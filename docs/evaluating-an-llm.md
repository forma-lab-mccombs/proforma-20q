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

**What a run directory holds.** Each run lives in `results/llm/<arm>__<model>/`.
Everything a provider returns is written to disk, verbatim, before anything is read
from it:

| file | what it is |
|---|---|
| `responses.jsonl` | Append-only archive of every call: the fields *extracted* from the reply (completion, thinking summary, usage, stop reason, error), the prompt (unless `--no-log-prompts`) and a `raw_id` pointing at the reply itself. `score` and `cost` read this. |
| `raw_responses.jsonl` | Every provider response body as received, one record per response, written **before** it is parsed: sync bodies (an Anthropic stream with the event stream it was built from), each batch result line, and the batch create and final-status bodies. |
| `batch_output__<id>.jsonl`, `batch_errors__<id>.jsonl` | A finished batch's result file (OpenAI's error file too), byte for byte, fsynced and renamed into place **before** a line of it is parsed. A rerun parses the saved file and does not download it again. A second download of an incomplete batch goes to a new file (`….redownload1.jsonl`); the first is kept. |
| `batch.json` | The batches submitted: id, route, request count, the saved files, the provider's final status, whether each was collected. Replaced atomically. |
| `run_meta.json` | The settings that define the run: provider, model, effort, thinking settings, max tokens, the SHA-256 of the loaded system prompt, the sample fingerprint, the build tag, the `anthropic-version` and SDK version, the package version, and the *names* of any gateway headers (`--header-env` records the variable name, never a value). |
| `run.lock` | Held while an `llm run` or `llm reparse` works in the directory, so two processes cannot submit the same origins twice. Removed when the run ends. |

and, after `score`, the forecast parquet, `score_report.json` and per-metric CSVs.
A rerun whose settings differ from `run_meta.json` refuses to append (a `--dry-run`
checks this too); `--overwrite` moves every one of these files aside to
`<name>.<stamp>.bak` (nothing is deleted) and refuses while a batch is still
uncollected.

**A reply that was paid for is never sent again because it failed to parse.** An
unexpected response shape is kept in `raw_responses.jsonl`, flagged
(`answered but unparsed`) and listed at the end of the run. `proforma20q llm reparse`
re-reads those payloads with the current parser, with no API call, no key and no
build (below).

**What counts as answered.** An origin is answered, and never re-sent, once the
provider has replied: with text (a reply cut off at `max_tokens` included), with a
refusal, with a reply the parser could not read (kept verbatim), or with a
well-formed reply that holds no answer text (for example the whole output budget
went to reasoning). Only failed calls (API or transport errors, errored, expired
or canceled batch requests, a stream that never completed) are retried by the next
run. A reply with no answer text was billed, so it is not re-sent unless you pass
`--retry-empty`.
`score` drops truncated replies that cover fewer than half their horizons, refusals,
unparsed replies and replies with no answer text, and lists them under
`origins_dropped` in `score_report.json` (below). `--mode sync` refuses to start
while a batch is still uncollected, because its origins would be billed twice:
rerun in batch mode to collect it first.

**Options worth knowing.** `--prompt-version structured` selects the second arm
(the default, `unstructured`, is the arm in the paper's headline table). `--mode
sync [--concurrency N]` sends ordinary requests instead of a batch. `--provider`
is inferred from the model id (`claude*` → Anthropic, `gpt*`/`o*` → OpenAI);
any other id works with `--provider` set. `--base-url` with `--header-env` /
`--header` routes through a gateway (Portkey and similar); none is required (see
**Credentials and gateways**, below). The
base URL follows each provider's own convention: for Anthropic give the root
**without** `/v1` (default `https://api.anthropic.com`); for OpenAI give it
**with** `/v1` (default `https://api.openai.com/v1`). Through a gateway, batch
results are fetched through the gateway too. Anthropic sync calls are streamed
over plain HTTP carrying only the headers you gave. The SDK is not used to send,
so it cannot pick up an ambient credential.
`--openai-api responses` uses OpenAI's Responses API instead of Chat Completions.
`--limit N` sends a small pilot first. `proforma20q llm prompts` checks the
shipped prompts against their pinned digests. Library use: `proforma20q.llm.sample.draw_llm_sample`,
`proforma20q.llm.run.run`, `proforma20q.llm.score.build_forecast`.

**Credentials and gateways.** A gateway credential is passed with `--header-env
"Name=ENV_VAR"` (repeatable): the header's value is read from the environment
variable `ENV_VAR`, so it never appears on the command line, where any process
listing on the machine shows it. `--header 'Name: value'` is for values that are
not secret.

```bash
export PORTKEY_API_KEY=...                   # the gateway key, in the environment only
proforma20q llm run --model claude-opus-5-5 --sample results/llm/llm_sample.csv \
    --base-url https://api.portkey.ai \
    --header-env "x-portkey-api-key=PORTKEY_API_KEY" \
    --header "x-portkey-provider: <provider-slug>"
```

Every `--header-env` variable is read before anything is written, a dry run and
`--limit 0` included: an unset or empty variable, a value shorter than 8
characters, or the same header also given with `--header`, refuses the run (exit
2). Every `--header-env` error names only the argument's position and never any
part of what was typed, because the likeliest mistake is the key itself on either
side of the `=`. The values are scrubbed from everything written to disk: the API
key, every `--header-env` value, the value of every `--header` except a few that
are never secret (`x-portkey-provider`, `content-type`, `accept`,
`anthropic-version`, `anthropic-beta`), URL userinfo and the values of
credential-named query parameters. This covers both archives, `run_meta.json`
(which records the variable *name*), `batch.json`, the dry-run request, the saved
batch files, error messages and the log.

**Batch mode.**
- `--no-wait` submits and exits. A rerun with `--no-wait` makes one status check per
  pending batch, collects what has ended, and prints the status of the rest
  (exit 0). Without it, a rerun polls every `--poll-secs`; a poll or download that
  keeps failing (network error, 429, 5xx) is retried at most 15 times, then the run
  stops naming the batch and the same command resumes.
- `--max-batch-requests N` splits the submission into batches of at most `N`
  requests (default: one batch). Use it for a large submission through a gateway,
  which may refuse or time out on one very large request. Each batch is recorded
  in `batch.json` before the next is sent.
- `--batch-route auto|native|portkey` (Anthropic only). `auto` (default) creates
  and polls the batch on Anthropic's native routes; with `--base-url`, results are
  read from the native route and, when that fails, from the gateway's
  (`/v1/batches/{id}/output`). The run prints that the results were served by the
  fallback route, and `batch.json` records every route tried and its HTTP status.
  `native` uses Anthropic's routes only, also through a gateway; `portkey` uses the
  gateway's own batch API for everything.
- A batch is created once. Rerunning after every batch is collected submits the
  origins that are still unanswered (failed, expired, released) as a new batch, and
  the run announces it first: "this run directory already has N collected
  batch(es) … about to submit K NEW request(s) (billed)".

**Sync mode.** A stream that is interrupted, or ends without `message_stop` and
without a final `stop_reason`, is recorded as a failed call, the partial stream is
kept in `raw_responses.jsonl`, and the run lists it at the end. The origin is
**not** retried within the run (output that had begun was billed) and is sent
again by the next run. A break before any output is retried at once. A connection
that drops after the final `message_delta` has delivered its `stop_reason`, only
the closing `message_stop` lost, still counts as a complete answer.

**When a run stops on purpose.** These states are never cleared automatically,
because each could be billed twice. The message names the state; each flag
continues the run and says what it risks.

| State | What the message means | Flag that continues | Cost of choosing it wrongly |
|---|---|---|---|
| A batch submission that never got an id (`… records a batch submission that never got an id`) | The create request was sent but no id was saved (a 5xx, timeout, dropped connection, or a 200 without an id). The provider may have accepted, and will bill, it. Look in its batch list for one created about then with that many requests. | `--adopt-batch ID`, if it is there. It is checked first: the batch exists, holds the same number of requests, is not recorded in another run directory under the same `--out`, and (where the status gives a time) was created between 15 minutes before and 24 hours after the submission started (the early margin allows for clock differences). What was compared is printed. | A wrong id makes the run collect another batch's answers as this run's. |
| | | `--clear-unsubmitted-batch`, if it is certainly not there. | If it did exist, its origins are submitted again and billed twice. |
| A batch with no results, or reported failed (`… could not be fully accounted for`) | The download holds no result for any request, the provider reports failed, expired or canceled and returned none, or some lines cannot be matched to an origin while origins lack a result. The batch stays uncollected and nothing is resubmitted: a status alone does not prove nothing was processed. | `--resubmit-failed-batch ID` (repeatable), after checking the batch in the provider's or gateway's console. | The origins without an answer are submitted and billed again, although the provider may have answered them. |
| An incomplete download (`… the download is INCOMPLETE`) | The saved output has fewer result lines than the batch has requests, or than its status reports processed. The next run downloads once more to a new file; if it is still short the run stops. | `--resubmit-failed-batch ID`, to give up on the missing origins. | As above. |
| An adopted id that is not found (`… adopted with --adopt-batch, is not known to the provider`) | The provider answers 404 for the id given. Nothing was resubmitted. | `--adopt-batch` with the right id, or `--clear-unsubmitted-batch`. | As for those two flags. |
| A held lock (`… is in use: … run.lock is held by …`) | Another `llm run` or `llm reparse` is working in the directory, or one was killed and left its lock. The lock's contents are printed. | `--break-lock`, only when that process is no longer running. | Two live processes could submit and bill the same origins twice. |
| Replies with no answer text (`… ANSWERED with no answer text`) | The run completes. These origins were answered (for example `max_tokens` spent on reasoning), paid for, and are listed with their stop reasons. | `--retry-empty` | They are sent again and billed again, and may spend the budget on reasoning again. |

**`llm reparse` and `llm score`.** `proforma20q llm reparse --run-dir DIR` re-reads
`raw_responses.jsonl` with the current parser, after a parser fix. It makes no API
call and needs no key or build, and only appends to `responses.jsonl`: a reply in
which text or a refusal is now found supersedes its record, a reply now recognized
as empty is released for the next run to send, and a reply still unreadable is left
alone (exit 1 while any remains). `--resend-unparsed` releases those, after a human
has looked at them; `--all` re-extracts every record that has a raw payload and
appends where the extracted fields changed (never replacing text with none).
`llm score` lists what it dropped under `origins_dropped` in `score_report.json`:
`unanswered`, `refusal`, `answered_unparsed` (run `reparse`),
`answered_no_text` (the reply held no answer text) and the truncated-reply reasons. It
refuses (exit 2, nothing scored) when two forecasts share one name, the file name
without `__predictions.parquet`: a `--compare` file named like a baseline or like
another `--compare` file would otherwise silently replace it.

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

The built-in rates (`DEFAULT_RATES` in `src/proforma20q/llm/cost.py`) are list
prices at the time of writing and will go stale. An omitted `cache_read` is 0.1x
`input`. An omitted `cache_write` is 1.25x `input` for an Anthropic model and
`input` itself for an OpenAI model (`gpt-*`, `o*`); a value you give is honoured,
so do not write `cache_write: 0` for an OpenAI model, which would make its
cache-write tokens free. Both `llm cost` and `llm score` print cache-write tokens
on the usage line, and reasoning tokens where the provider reports them (OpenAI;
they are part of the output tokens and not priced separately). They also warn
about answered calls that recorded no usage, whose cost is not in the total.

## Entering the LLM track

**New entries** are produced with `proforma20q llm` on the
[camera-ready build's](reproducing.md#camera-ready-and-paper-submission-builds)
LLM sample (fingerprint `6959e3be8c6674fa`, 2,081 origins). It is the
[LLM track](../README.md#llm-track)'s default sample: the track's Forma score
and its unmarked entries are on it, scored on the 2,172,720 cells that all of
them cover. A fresh WRDS pull can draw
a different sample: the firms are drawn at random from the eligible ones, so a
small change in which firms are eligible can change most of the firms drawn. If
`llm sample --expect-fingerprint 6959e3be8c6674fa` prints
MISMATCH, the run would not be on the leaderboard's sample and cannot enter the
track as is: open an issue before spending API credit. Submit as described in
[SUBMISSION.md](../SUBMISSION.md#adding-a-model-to-the-leaderboard): give the
sample fingerprint and your model's coverage in the PR description, and the
maintainers record the coverage in the leaderboard CSV (`coverage` column; the
`sample` column stays empty for the default sample).

**The paper's three LLM entries** were elicited on the
[paper-submission build's](reproducing.md#camera-ready-and-paper-submission-builds)
LLM sample (fingerprint `5715abbe3f9f5c3f`, 2,103 origins) and then re-scored
on the camera-ready build. The two samples are drawn by the same design and
seed, but from different builds, and the draw came out as different firms: one
firm of 133 and 10 origins are in both. Scores on the two samples are therefore
not like-for-like. Forma, scored on both, gives a sense of how much the sample
matters: its R² is 32.1% on the paper's sample and 32.4% on the camera-ready
one, and its MAE is 0.3455 and 0.3508. The leaderboard marks which sample
each entry used: an LLM-track row whose sample is not the track's default
carries a dagger and a note naming its sample. The paper's three entries are
the rows that carry it; the note also gives Forma's score on their sample.

Within one sample, scores from `llm score` are directly comparable with each
other and with Forma and the baselines, which are scored on the same cells.
Reference forecasts for the paper's models on the camera-ready LLM sample, which would let a
new model be ranked against them without re-querying, are planned as a gated
Hugging Face artifact. They are not part of this package yet.

> **Keep LLM-track files out of git.** The sample CSVs list firm identifiers
> and origins from your build. The dry-run request, `responses.jsonl` (which
> logs every prompt unless you pass `--no-log-prompts`), `raw_responses.jsonl`,
> the saved `batch_output__*` / `batch_errors__*` files (firm ids in every
> `custom_id`, the model's forecasts) and the forecast parquet contain
> Compustat-derived values. They are written under `results/`, which is
> git-ignored; `.gitignore` also covers them, `*.jsonl.part`, the `*.bak` copies
> `--overwrite` leaves and `run.lock`, in case `--out` points inside the clone.
> Do not move them into the tree or attach them to a PR.
