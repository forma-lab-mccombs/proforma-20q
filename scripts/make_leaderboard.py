"""Render the README leaderboard tables from ``docs/leaderboard/leaderboard.csv``.

Reads the CSV (aggregate scores only, no firm-level values) and rewrites the block of the README between the
``<!-- leaderboard:start -->`` and ``<!-- leaderboard:end -->`` markers: one ranked table per track, with R² shown as a
percentage after a small SVG bar (``docs/leaderboard/bars/``), and the MAE ranking in a collapsed section underneath.

Run from the repo root: ``python scripts/make_leaderboard.py`` (add ``--check`` to fail if anything on disk is stale).
To add a model, add its rows to ``leaderboard.csv`` and re-run; the ranks and bars follow from the scores.

CSV columns:

* ``track`` — ``full`` or ``llm``
* ``metric`` — ``r2`` or ``mae``
* ``model_id`` — stable id; names the bar image
* ``name`` — display name
* ``family`` — one of ``FAMILIES`` below; sets the bar colour
* ``score`` — the metric, as ``evaluate`` reports it (R² as a fraction, not a percentage)
* ``cells`` — the size of the track's canonical sample, the same on every row of a track. An entrant's own
  ``n_complete`` is usually a little smaller (Compustat vintage drift); it goes in the PR description, not here.
* ``description`` — a few words shown under the name
* ``link`` — the public repository (or file in it) holding the model and its training code; a path without a
  scheme is relative to this repository
* ``sample`` — optional (the column may be absent). Empty means the track's default sample: the paper's Full
  sample on the ``full`` track, and the camera-ready build's LLM sample on the ``llm`` track (the one new LLM
  entries are run on). A non-empty value is a short label (letters, digits, ``-``, ``_``) that must be a key of
  ``SAMPLES`` below, for an entry scored on a different sample; allowed on the ``llm`` track only. The paper's own
  LLM entries are such rows (``paper``). Rows that share a (track, sample) share ``cells``; different samples may
  differ. Such a row is marked † and a generated note under the track's intro says how its sample differs. If its
  ``model_id`` also has a default-sample row for the same track and metric, it is a *reference row*: not ranked,
  but its score is quoted in that note (this is how Forma is re-scored on the other sample).
* ``coverage`` — optional (the column may be absent). Empty, or a number in (0, 1]: the share of its sample's
  cells the model predicts. Below ``COVERAGE_FLOOR`` (0.99) the row is marked ‡ and a footnote says so.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'docs' / 'leaderboard' / 'leaderboard.csv'
README = ROOT / 'README.md'
START, END = '<!-- leaderboard:start -->', '<!-- leaderboard:end -->'

TRACKS = ('full', 'llm')
METRICS = ('r2', 'mae')
COLUMNS = ('track', 'metric', 'model_id', 'name', 'family', 'score', 'cells', 'description', 'link')
OPTIONAL_COLUMNS = ('sample', 'coverage')  # may be absent from the CSV; empty means the default sample / full coverage
SAMPLE_LABEL = re.compile(r'[A-Za-z0-9_-]+')
COVERAGE_FLOOR = 0.99  # a row that predicts a smaller share of its sample's cells gets the ‡ footnote
DAGGER, DOUBLE_DAGGER = '†', '‡'
# family -> (bar colour in light mode, bar colour in dark mode)
FAMILIES = {
    'Forma': ('#1f5fbf', '#6ea8ff'),
    'Machine learning': ('#6b7a8f', '#9aa7b8'),
    'Statistical': ('#a9b4c2', '#5b6675'),
    'Foundation model': ('#2f9e8f', '#58c9b9'),
    'Frontier LLM': ('#d9822b', '#f0a45a'),
}
MEDALS = {1: '🥇', 2: '🥈', 3: '🥉'}

# Facts about the samples and the paper's runs that the CSV does not carry.
LLM_ORIGINS = 2081  # forecast origins in the LLM track's default sample, the camera-ready build's
# The structured prompt arm of each of the paper's LLMs, which the LLM track does not rank (the unstructured arm
# scores higher). The LLMs added after the paper were run on the unstructured arm only.
STRUCTURED_ARM = (('Opus 4.8', 0.1834), ('GPT-5.5', 0.1774), ('Sonnet 5', 0.1435))
# The non-default samples that rows may name in the ``sample`` column: label -> forecast origins, how the † note
# introduces the entries, a short description, and how the sample differs from the track's default one. The cell
# count comes from the CSV rows themselves.
# ``paper`` is the sample the paper's LLM entries were queried on: the same design and seed as the default sample,
# applied to the paper-submission build. The firm draw is random over the eligible firms, so the two draws came out
# as different firms (1 of 133 firms and 10 origins are in both).
PAPER = 'paper'
SAMPLES = {PAPER: {'origins': 2103, 'lead': "The paper's entries were queried on",
                   'text': "the paper-submission build's sample",
                   'differs': "That sample is an earlier draw under the same design and shares only one of its 133 "
                              "firms with the camera-ready one"}}
GBM_CELLS = 127_191_014  # Chained GBM's 25-target sample, which puts it on neither track
NUMBER_WORDS = {1: 'One', 2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight', 9: 'Nine'}


class LeaderboardError(ValueError):
    """leaderboard.csv is malformed; the message says which row and how to fix it."""


def load():
    with DATA.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        names = tuple(reader.fieldnames or ())
        if names not in (COLUMNS, COLUMNS + OPTIONAL_COLUMNS):
            raise LeaderboardError(f'{DATA.name} must have the columns {", ".join(COLUMNS)}, optionally followed by '
                                   f'{", ".join(OPTIONAL_COLUMNS)} (found {", ".join(names)})')
        rows = list(reader)
        for r in rows:
            r['sample'] = (r.get('sample') or '').strip()
            r['coverage'] = (r.get('coverage') or '').strip()
    seen = set()
    for n, r in enumerate(rows, 2):  # line 1 is the header
        where = f'{DATA.name} line {n} ({r["model_id"] or "no model_id"})'
        if r['track'] not in TRACKS or r['metric'] not in METRICS:
            raise LeaderboardError(f'{where}: track must be one of {TRACKS} and metric one of {METRICS}')
        if r['family'] not in FAMILIES:
            raise LeaderboardError(f'{where}: family {r["family"]!r} is not one of {", ".join(FAMILIES)}; '
                                   f'use one of those or add it, with its bar colours, to FAMILIES in {Path(__file__).name}')
        if not r['link']:
            raise LeaderboardError(f'{where}: link is empty; every entry links to the code of its model and training')
        if r['sample']:
            if not SAMPLE_LABEL.fullmatch(r['sample']):
                raise LeaderboardError(f'{where}: sample {r["sample"]!r} may contain only letters, digits, - and _')
            if r['track'] != 'llm':
                raise LeaderboardError(f'{where}: a sample label is allowed on the llm track only, not {r["track"]}')
            if r['sample'] not in SAMPLES:
                raise LeaderboardError(f'{where}: sample {r["sample"]!r} is not one of {", ".join(SAMPLES)}; '
                                       f'use one of those or describe it in SAMPLES in {Path(__file__).name}')
        key = (r['track'], r['metric'], r['model_id'], r['sample'])
        if key in seen:
            raise LeaderboardError(f'{where}: duplicate row for {key}')
        seen.add(key)
        try:
            r['score'], r['cells'] = float(r['score']), int(r['cells'])
            r['coverage'] = float(r['coverage']) if r['coverage'] else None
        except ValueError as e:
            raise LeaderboardError(f'{where}: {e}') from None
        if r['coverage'] is not None and not 0 < r['coverage'] <= 1:
            raise LeaderboardError(f'{where}: coverage must be empty or a number in (0, 1], not {r["coverage"]}')
    for track in TRACKS:
        if not any(r['track'] == track and r['metric'] == 'r2' and not r['sample'] for r in rows):
            raise LeaderboardError(f'{DATA.name}: the {track} track has no r2 rows')
        cells = {r['cells'] for r in rows if r['track'] == track and not r['sample']}
        if len(cells) != 1:
            raise LeaderboardError(f'{DATA.name}: the {track} track has rows with different cells {sorted(cells)}; '
                                   f'cells is the canonical sample size and is the same on every row of a track '
                                   f'(a different sample needs its own sample label)')
        for label in sorted({r['sample'] for r in rows if r['track'] == track and r['sample']}):
            cells = {r['cells'] for r in rows if r['track'] == track and r['sample'] == label}
            if len(cells) != 1:
                raise LeaderboardError(f'{DATA.name}: the {track} track has rows with different cells {sorted(cells)} '
                                       f'in sample {label!r}; cells is the same on every row of a sample')
    defaults = {(r['track'], r['metric'], r['model_id']) for r in rows if not r['sample']}
    for r in rows:
        r['reference'] = bool(r['sample']) and (r['track'], r['metric'], r['model_id']) in defaults
    return rows


def ranked(rows, track, metric):
    """The track's table rows, best first. Reference rows (a model re-scored on another sample) are not ranked."""
    sel = [r for r in rows if r['track'] == track and r['metric'] == metric and not r['reference']]
    return sorted(sel, key=lambda r: r['score'], reverse=(metric == 'r2'))


def ranks(data):
    """Competition ranking: tied scores share a rank (1, 2, 2, 4)."""
    out = []
    for i, r in enumerate(data, 1):
        out.append(out[-1] if out and r['score'] == data[i - 2]['score'] else i)
    return out


def fmt(x):
    s = f'{abs(x):.4f}'
    return ('−' + s) if x < 0 else s


def pct(x, digits=1):
    """R² as a percentage: 0.3210 -> '32.1'."""
    s = f'{abs(x) * 100:.{digits}f}'
    return ('−' + s) if round(x * 100, digits) < 0 else s


# Each positive R² gets a small SVG bar, coloured by family and sized relative to the track leader. GitHub's Markdown
# sanitizer strips inline styles, so an image is the way to draw a coloured, theme-aware bar inside a table cell.
BARS = ROOT / 'docs' / 'leaderboard' / 'bars'
BAR_W, BAR_H = 160, 12  # px; every bar image is the full width, so the right-aligned percentages line up


def bar_path(track, r):
    return BARS / f'{track}_{r["model_id"]}.svg'


def bar_svg(score, best, family):
    light, dark = FAMILIES[family]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{BAR_W}" height="{BAR_H}" viewBox="0 0 {BAR_W} {BAR_H}">'
            f'<style>.b{{fill:{light}}}@media (prefers-color-scheme: dark){{.b{{fill:{dark}}}}}</style>'
            f'<rect class="b" x="0" y="1" width="{score / best * BAR_W:.1f}" height="{BAR_H - 2}" rx="2"/></svg>\n')


def render(rows):
    """{path: svg} for every bar the README references; a score at or below zero gets no bar."""
    out = {}
    for track in TRACKS:
        data = ranked(rows, track, 'r2')
        for r in data:
            if r['score'] > 0:
                out[bar_path(track, r)] = bar_svg(r['score'], data[0]['score'], r['family'])
    return out


def r2_cell(track, r):
    if r['score'] <= 0:
        return f'{pct(r["score"])}%'
    src = bar_path(track, r).relative_to(ROOT).as_posix()
    return f'<img src="{src}" width="{BAR_W}" height="{BAR_H}" alt=""> {pct(r["score"])}%'


def model_cell(r):
    marks = (DAGGER if r['sample'] else '') + (DOUBLE_DAGGER if low_coverage(r) else '')
    return f'**[{r["name"]}]({r["link"]})**{marks}<br><sub>{r["description"]}</sub>'


def low_coverage(r):
    return r['coverage'] is not None and r['coverage'] < COVERAGE_FLOOR


def default_cells(rows, track):
    return next(r['cells'] for r in rows if r['track'] == track and not r['sample'])


def sample_notes(rows, track):
    """One † sentence per non-default sample that has ranked rows on the track (none when there are none)."""
    out = []
    labels = sorted({r['sample'] for r in rows if r['track'] == track and r['sample'] and not r['reference']})
    for label in labels:
        cells = next(r['cells'] for r in rows if r['track'] == track and r['sample'] == label)
        info = SAMPLES[label]
        text = (f'{DAGGER} {info["lead"]} {info["text"]} of {info["origins"]:,} forecast origins '
                f'({cells:,} cells). {info["differs"]}, so these scores are not like-for-like with the others.')
        refs = sorted((r for r in rows if r['track'] == track and r['sample'] == label and r['reference']),
                      key=lambda r: (r['metric'] != 'r2', r['name']))
        said = [f'{r["name"]} scores {pct(r["score"])}%' if r['metric'] == 'r2'
                else f'{r["name"]} has an MAE of {fmt(r["score"])}' for r in refs]
        if said:
            text += ' On that sample, ' + ' and '.join(said) + '.'
        out.append(text)
    return out


def coverage_notes(rows, track):
    """One ‡ line per low-coverage model on the track."""
    out = []
    for metric in METRICS:
        for r in ranked(rows, track, metric):
            if low_coverage(r):
                line = (f"{DOUBLE_DAGGER} {r['name']} predicts {r['coverage'] * 100:.1f}% of its sample's cells; "
                        f"scored on those cells only.")
                if line not in out:
                    out.append(line)
    return out


def with_notes(table_text, notes):
    return table_text + ('\n\n' + '\n\n'.join(notes) if notes else '')


def table(rows, track, metric):
    data = ranked(rows, track, metric)
    head = 'R² ↑' if metric == 'r2' else 'MAE ↓'
    out = [f'| # | Model | Type | {head} |', '|:-:|---|---|--:|']
    for rank, r in zip(ranks(data), data):
        score = r2_cell(track, r) if metric == 'r2' else f'`{fmt(r["score"])}`'
        out.append(f'| {MEDALS.get(rank, rank)} | {model_cell(r)} | {r["family"]} | {score} |')
    return '\n'.join(out)


def readme_block(rows):
    full_n, llm_n = default_cells(rows, 'full'), default_cells(rows, 'llm')
    llm_rows = ranked(rows, 'llm', 'r2')
    n_llm = sum(r['family'] == 'Frontier LLM' for r in llm_rows)
    n_default = sum(r['family'] == 'Frontier LLM' and not r['sample'] for r in llm_rows)
    marked = bool(sample_notes(rows, 'llm'))
    paper = any(r['sample'] == PAPER for r in llm_rows)  # the paper's LLM entries are on the track
    excepting = f', except entries marked {DAGGER}' if marked else ''
    table_1 = (f"The Full track and the LLM-track entries marked {DAGGER} match two columns of the paper's Table 1."
               if paper else "The Full track matches a column of the paper's Table 1.")
    llm_lead = (f'{NUMBER_WORDS.get(n_llm, str(n_llm))} frontier LLMs'
                + (f'; the {NUMBER_WORDS.get(n_default, str(n_default)).lower()} not marked {DAGGER} were'
                   if marked else ','))
    llm_notes = ''.join(n + '\n\n' for n in sample_notes(rows, 'llm'))
    structured = ', '.join(f'{m} {pct(v)}%' for m, v in STRUCTURED_ARM)
    # The LLMs added after the paper have so far been run on the unstructured arm only; reword this if one reports
    # another arm.
    arms = (f"The paper's LLMs ({DAGGER}) are ranked on their better prompt arm, the unstructured one. Their "
            f"structured arm scores lower:\n  {structured}. The other LLMs were run on the unstructured arm only."
            if paper else
            "Each LLM was run on the unstructured prompt arm.")
    paper_column = ("The paper's LLM column also re-scores the other models on its LLM sample; only Forma is shown "
                    "here, re-scored on each sample." if paper else
                    'Of the other models, only Forma is re-scored on the LLM sample here.')
    return f'''{START}
<!-- Generated by scripts/make_leaderboard.py from docs/leaderboard/leaderboard.csv. Do not edit by hand. -->

Scores are **change-space R²** of conditional-mean forecasts, in percent; higher is better. Within a track, every
model is scored on the same canonical sample{excepting}. {table_1} Each model
name links to the code of the model and its training.

### Full track

Trained models, statistical baselines and zero-shot models on the paper's Full sample ({full_n:,} cells).

{with_notes(table(rows, 'full', 'r2'), coverage_notes(rows, 'full'))}

<details><summary>Absolute error (MAE ↓), Full sample</summary>

MAE is scored on a median forecast, so only models that publish one are ranked here.

{table(rows, 'full', 'mae')}

</details>

### LLM track

{llm_lead} queried on the camera-ready build's fixed-budget sample of {LLM_ORIGINS:,} forecast origins ({llm_n:,} cells),
with Forma re-scored on the same cells. The LLMs' links go to the prompting harness and its prompts. To run a new LLM
with your own API key, see [Evaluating an LLM](docs/evaluating-an-llm.md).

This is not a memorization-free test: the histories and outcomes are public filings from 2010–2024, which an LLM may
have seen in training, so its score may include what it remembers ([details](docs/evaluating-an-llm.md)).

{llm_notes}{with_notes(table(rows, 'llm', 'r2'), coverage_notes(rows, 'llm'))}

<details><summary>Absolute error (MAE ↓), LLM sample</summary>

MAE is scored on a median forecast, or on the LLM's answer as given.

{table(rows, 'llm', 'mae')}

</details>

<details><summary>Notes on these tables</summary>

- Rank order is not a significance test; the paper reports Diebold-Mariano tests against Forma.
- {arms}
- {paper_column}
- Chained GBM covers only 25 targets ({GBM_CELLS:,} cells), so it is on neither track.
- Random Forest was trained without a fixed seed (a cuML issue), so a rerun reproduces the protocol, not
  the published forests bit for bit.

</details>

**Add your model:** see [SUBMISSION.md](SUBMISSION.md#adding-a-model-to-the-leaderboard).
{END}
'''


def splice(text, block):
    if START not in text or END not in text:
        raise LeaderboardError(f'{README.name} must contain the markers {START} and {END}')
    a, b = text.index(START), text.index(END) + len(END)
    return text[:a] + block.rstrip('\n') + text[b:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--check', action='store_true', help='exit 1 if the README block or a bar image is stale')
    args = ap.parse_args()
    try:
        rows = load()
        readme = README.read_text(encoding='utf-8')
        new_readme = splice(readme, readme_block(rows))
    except LeaderboardError as e:
        sys.exit(f'error: {e}')
    files = render(rows)
    stale = [p for p, svg in files.items() if not p.exists() or p.read_text(encoding='utf-8') != svg]
    orphans = [p for p in BARS.glob('*.svg') if p not in files]
    if new_readme != readme:
        stale.append(README)
    if args.check:
        if stale or orphans:
            print('stale (run python scripts/make_leaderboard.py):',
                  *[p.relative_to(ROOT).as_posix() for p in stale + orphans])
            sys.exit(1)
        return
    BARS.mkdir(parents=True, exist_ok=True)
    for p in orphans:
        p.unlink()
    for p, svg in files.items():
        p.write_text(svg, encoding='utf-8', newline='\n')
    README.write_text(new_readme, encoding='utf-8', newline='\n')
    print('wrote', README.name, f'and {len(files)} bars in', BARS.relative_to(ROOT).as_posix())


if __name__ == '__main__':
    main()
