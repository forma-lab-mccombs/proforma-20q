"""Render the README leaderboard tables from ``docs/leaderboard/leaderboard.csv``.

Reads the CSV (aggregate scores only, no firm-level values) and rewrites the block of the README between the
``<!-- leaderboard:start -->`` and ``<!-- leaderboard:end -->`` markers: one ranked table per track, with R² shown as a
percentage after a small SVG bar (``docs/leaderboard/bars/``), and the MAE ranking in a collapsed section underneath.

Run from the repo root: ``python scripts/make_leaderboard.py`` (add ``--check`` to fail if anything on disk is stale).
To add a model, add its rows to ``leaderboard.csv`` and re-run; the ranks and bars follow from the scores.

CSV columns: ``track`` (full | llm), ``metric`` (r2 | mae), ``model_id`` (stable id), ``name`` (display name),
``family``, ``score``, ``cells`` (size of the track's common sample).
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'docs' / 'leaderboard' / 'leaderboard.csv'
README = ROOT / 'README.md'
START, END = '<!-- leaderboard:start -->', '<!-- leaderboard:end -->'

TRACKS = {
    'full': ('Full track', 'the paper\'s Full column'),
    'llm': ('LLM track', 'the paper\'s LLM column'),
}
# family -> (bar colour in light mode, bar colour in dark mode)
FAMILIES = {
    'Forma': ('#1f5fbf', '#6ea8ff'),
    'Machine learning': ('#6b7a8f', '#9aa7b8'),
    'Statistical': ('#a9b4c2', '#5b6675'),
    'Foundation model': ('#2f9e8f', '#58c9b9'),
    'Frontier LLM': ('#d9822b', '#f0a45a'),
}
LINKS = {
    'forma_fgrid': 'https://github.com/forma-lab-mccombs/forma-release',
    'forma_lap05_fgrid': 'https://github.com/forma-lab-mccombs/forma-release',
    'chronos_raw': 'https://huggingface.co/amazon/chronos-2',
    'chronos_raw_med': 'https://huggingface.co/amazon/chronos-2',
}
WHAT = {
    'forma_fgrid': '5-seed Gaussian mixture',
    'forma_lap05_fgrid': '5-seed Laplace mixture',
    'sklearn_random_forest': 'one forest per item and horizon',
    'sklearn_elasticnet': 'one model per item and horizon',
    'ffnn_linear_b50': 'no hidden layer, 5-seed mixture',
    'ffnn_large_b50': 'three hidden layers, 5-seed mixture',
    'fade': 'each item fades toward its mean',
    'naive': 'repeats the same fiscal quarter of an earlier year',
    'chronos_raw': 'zero-shot, conditional mean',
    'chronos_raw_med': 'zero-shot, median',
    'claude_opus_4_8': 'prompted, unstructured arm',
    'gpt_5_5': 'prompted, unstructured arm',
    'claude_sonnet_5': 'prompted, unstructured arm',
}
MEDALS = {1: '🥇', 2: '🥈', 3: '🥉'}


def load():
    with DATA.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['score'] = float(r['score'])
        r['cells'] = int(r['cells'])
    return rows


def ranked(rows, track, metric):
    sel = [r for r in rows if r['track'] == track and r['metric'] == metric]
    return sorted(sel, key=lambda r: r['score'], reverse=(metric == 'r2'))


def fmt(x, metric):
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
    link = LINKS.get(r['model_id'])
    name = f'[{r["name"]}]({link})' if link else r['name']
    return f'**{name}**<br><sub>{WHAT.get(r["model_id"], "")}</sub>'


def table_r2(rows, track):
    data = ranked(rows, track, 'r2')
    out = ['| # | Model | Type | R² ↑ |', '|:-:|---|---|--:|']
    for i, r in enumerate(data, 1):
        out.append(f'| {MEDALS.get(i, i)} | {model_cell(r)} | {r["family"]} | {r2_cell(track, r)} |')
    return '\n'.join(out)


def table_mae(rows, track):
    out = ['| # | Model | Type | MAE ↓ |', '|:-:|---|---|--:|']
    for i, r in enumerate(ranked(rows, track, 'mae'), 1):
        out.append(f'| {MEDALS.get(i, i)} | {model_cell(r)} | {r["family"]} | `{fmt(r["score"], "mae")}` |')
    return '\n'.join(out)


# The structured prompt arm of each LLM, which the LLM track does not rank (the unstructured arm scores higher).
STRUCTURED_ARM = (('Opus 4.8', 0.1834), ('GPT-5.5', 0.1774), ('Sonnet 5', 0.1435))


def readme_block(rows):
    full_n = ranked(rows, 'full', 'r2')[0]['cells']
    llm_n = ranked(rows, 'llm', 'r2')[0]['cells']
    structured = ', '.join(f'{m} {pct(v)}%' for m, v in STRUCTURED_ARM)
    return f'''{START}
<!-- Generated by scripts/make_leaderboard.py from docs/leaderboard/leaderboard.csv. Do not edit by hand. -->

Scores are **change-space R²** of conditional-mean forecasts, in percent; higher is better. Every model in a
track is scored on the same cells. The two tracks match two columns of the paper's Table 1.

### Full track

The trained models and baselines, plus zero-shot Chronos-2, on the paper's Full sample ({full_n:,} cells).

{table_r2(rows, 'full')}

<details><summary>Absolute error (MAE ↓, median or as-emitted forecasts), Full sample</summary>

{table_mae(rows, 'full')}

</details>

### LLM track

Three frontier LLMs, queried on a fixed-budget sample of 2,103 forecast origins ({llm_n:,} cells), with Forma
re-scored on the same cells.

{table_r2(rows, 'llm')}

<details><summary>Absolute error (MAE ↓, median or as-emitted forecasts), LLM sample</summary>

{table_mae(rows, 'llm')}

</details>

<details><summary>Notes on these tables</summary>

- Rank order is not a significance test; the paper reports Diebold-Mariano tests against Forma.
- Each LLM is ranked on its better prompt arm, the unstructured one. The structured arm scores lower:
  {structured}.
- The paper's LLM column also re-scores the other models on the LLM sample; only Forma is repeated here.
- Chained GBM covers only 25 targets (127,191,014 cells), so it is on neither track.
- Random Forest was trained without a fixed seed (a cuML issue), so a rerun reproduces the protocol, not
  the published forests bit for bit.

</details>

**Add your model:** see [SUBMISSION.md](SUBMISSION.md#adding-a-model-to-the-leaderboard).
{END}
'''


def splice(text, block):
    a, b = text.index(START), text.index(END) + len(END)
    return text[:a] + block.rstrip('\n') + text[b:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--check', action='store_true', help='exit 1 if the README block or a bar image is stale')
    args = ap.parse_args()
    rows = load()
    files = render(rows)
    readme = README.read_text(encoding='utf-8')
    new_readme = splice(readme, readme_block(rows))
    stale = [p for p, svg in files.items() if not p.exists() or p.read_text(encoding='utf-8') != svg]
    orphans = [p for p in BARS.glob('*.svg') if p not in files]
    if new_readme != readme:
        stale.append(README)
    if args.check:
        if stale or orphans:
            print('stale (run python scripts/make_leaderboard.py):',
                  *[str(p.relative_to(ROOT)) for p in stale + orphans])
            sys.exit(1)
        return
    BARS.mkdir(parents=True, exist_ok=True)
    for p in orphans:
        p.unlink()
    for p, svg in files.items():
        p.write_text(svg, encoding='utf-8', newline='\n')
    README.write_text(new_readme, encoding='utf-8', newline='\n')
    print('wrote', README.name, f'and {len(files)} bars in', BARS.relative_to(ROOT))


if __name__ == '__main__':
    main()
