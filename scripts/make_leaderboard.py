"""Render the README leaderboard: two bar-chart SVGs and the Markdown tables.

Reads ``docs/leaderboard/leaderboard.csv`` (aggregate scores only, no firm-level values) and writes

* ``docs/leaderboard/full_r2.svg`` and ``docs/leaderboard/llm_r2.svg``, one bar chart per track, and
* the block of the README between the ``<!-- leaderboard:start -->`` and ``<!-- leaderboard:end -->`` markers.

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
# family -> (light-mode colour, dark-mode colour, one-line description)
FAMILIES = {
    'Forma': ('#1f5fbf', '#6ea8ff', 'Forma, the tuple-set Transformer'),
    'Machine learning': ('#6b7a8f', '#9aa7b8', 'trained benchmark models'),
    'Statistical': ('#a9b4c2', '#5b6675', 'statistical baselines'),
    'Foundation model': ('#2f9e8f', '#58c9b9', 'zero-shot time-series model'),
    'Frontier LLM': ('#d9822b', '#f0a45a', 'zero-shot frontier LLMs'),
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
    """R² as a percentage for the charts: 0.3210 -> '32.1'."""
    s = f'{abs(x) * 100:.{digits}f}'
    return ('−' + s) if round(x * 100, digits) < 0 else s


def chart(rows, track):
    """Horizontal bar chart of R² for one track, best first, light and dark aware."""
    data = ranked(rows, track, 'r2')
    title, _ = TRACKS[track]
    cells = data[0]['cells']
    W, left, right, top, rowh = 760, 215, 70, 62, 34
    lo, hi = min(0.0, min(r['score'] for r in data)), max(r['score'] for r in data) * 1.08
    plot = W - left - right
    x = lambda v: left + (v - lo) / (hi - lo) * plot
    zero = x(0.0)
    fams = [f for f in FAMILIES if any(r['family'] == f for r in data)]
    H = top + rowh * len(data) + 54
    css = ['.t{font:600 17px system-ui,-apple-system,Segoe UI,sans-serif;fill:#1f2328}',
           '.s{font:12.5px system-ui,-apple-system,Segoe UI,sans-serif;fill:#59636e}',
           '.n{font:14px system-ui,-apple-system,Segoe UI,sans-serif;fill:#1f2328}',
           '.b{font:600 13.5px ui-monospace,SFMono-Regular,Consolas,monospace;fill:#1f2328}',
           '.ax{stroke:#8c959f;stroke-width:1}',
           '.g{stroke:#8c959f;stroke-width:1}',
           '.bg{fill:#ffffff;stroke:#d0d7de}']
    dark = ['.t,.n,.b{fill:#e6edf3}', '.s{fill:#9198a1}', '.ax{stroke:#7d8590}', '.g{stroke:#7d8590}', '.bg{fill:#0d1117;stroke:#30363d}']
    for i, f in enumerate(FAMILIES):
        css.append(f'.f{i}{{fill:{FAMILIES[f][0]}}}')
        dark.append(f'.f{i}{{fill:{FAMILIES[f][1]}}}')
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" role="img" '
           f'aria-label="{title}: R-squared by model, best first">',
           '<style>' + ''.join(css) + '@media (prefers-color-scheme: dark){' + ''.join(dark) + '}</style>',
           f'<rect class="bg" x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="8"/>',
           f'<text class="t" x="16" y="26">{title}: change-space R², % (higher is better)</text>',
           f'<text class="s" x="16" y="45">{cells:,} scored cells, common to every model on the chart</text>']
    ticks = [t / 10 for t in range(int(lo * 10) - (1 if lo < 0 else 0), int(hi * 10) + 1) if lo <= t / 10 <= hi]
    for t in ticks:
        out.append(f'<line class="g" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top + rowh * len(data)}" y2="{top + rowh * len(data) + 5}"/>')
        out.append(f'<text class="s" x="{x(t):.1f}" y="{top + rowh * len(data) + 16}" text-anchor="middle">{pct(t, 0)}</text>')
    for i, r in enumerate(data):
        y = top + i * rowh
        fam = list(FAMILIES).index(r['family'])
        x0, x1 = sorted((zero, x(r['score'])))
        out.append(f'<text class="n" x="{left - 12}" y="{y + 21}" text-anchor="end">{r["name"]}</text>')
        out.append(f'<rect class="f{fam}" x="{x0:.1f}" y="{y + 5}" width="{max(x1 - x0, 1):.1f}" height="{rowh - 11}" rx="3"/>')
        vx = (x1 + 8) if r['score'] >= 0 else (zero + 8)  # a negative bar's label sits right of the axis
        out.append(f'<text class="b" x="{vx:.1f}" y="{y + 21}">{pct(r["score"])}</text>')
    out.append(f'<line class="ax" x1="{zero:.1f}" x2="{zero:.1f}" y1="{top - 8}" y2="{top + rowh * len(data)}"/>')
    out.append(f'<line class="ax" x1="{left}" x2="{W - right}" y1="{top + rowh * len(data)}" y2="{top + rowh * len(data)}"/>')
    lx, ly = 16, H - 14
    for f in fams:
        i = list(FAMILIES).index(f)
        out.append(f'<rect class="f{i}" x="{lx}" y="{ly - 10}" width="12" height="12" rx="2"/>')
        out.append(f'<text class="s" x="{lx + 17}" y="{ly}">{f}</text>')
        lx += 17 + 7.2 * len(f) + 22
    out.append('</svg>')
    return '\n'.join(out) + '\n'


def model_cell(r):
    link = LINKS.get(r['model_id'])
    name = f'[{r["name"]}]({link})' if link else r['name']
    return f'**{name}**<br><sub>{WHAT.get(r["model_id"], "")}</sub>'


def table_r2(rows, track):
    out = ['| # | Model | Type | R² ↑ |', '|:-:|---|---|--:|']
    for i, r in enumerate(ranked(rows, track, 'r2'), 1):
        out.append(f'| {MEDALS.get(i, i)} | {model_cell(r)} | {r["family"]} | `{fmt(r["score"], "r2")}` |')
    return '\n'.join(out)


def table_mae(rows, track):
    out = ['| # | Model | Type | MAE ↓ |', '|:-:|---|---|--:|']
    for i, r in enumerate(ranked(rows, track, 'mae'), 1):
        out.append(f'| {MEDALS.get(i, i)} | {model_cell(r)} | {r["family"]} | `{fmt(r["score"], "mae")}` |')
    return '\n'.join(out)


def readme_block(rows):
    full_n = ranked(rows, 'full', 'r2')[0]['cells']
    llm_n = ranked(rows, 'llm', 'r2')[0]['cells']
    return f'''{START}
<!-- Generated by scripts/make_leaderboard.py from docs/leaderboard/leaderboard.csv. Do not edit by hand. -->

Two tracks, matching two of the three columns of the paper's Table 1.

| Track | Scored on | Who is on it |
|---|---|---|
| [Full](#full-track) | {full_n:,} cells | the trained models and baselines, plus the zero-shot Chronos-2 |
| [LLM](#llm-track) | {llm_n:,} cells | three frontier LLMs, with Forma re-scored on the same cells |

The headline score is **change-space R²** on conditional-mean forecasts. Forma's Gaussian mixture leads
both tracks. Absolute error (MAE) is a separate track, because it needs a median or as-emitted forecast;
it is listed under each chart.

### Full track

<p align="center"><img src="docs/leaderboard/full_r2.svg" alt="Full track: R-squared by model" width="760"></p>

{table_r2(rows, 'full')}

<details><summary>Absolute-error track (MAE ↓), Full sample</summary>

{table_mae(rows, 'full')}

</details>

### LLM track

The LLMs were queried on a fixed-budget sample, so they cannot be scored on the Full track. This track scores
them on that sample, with Forma re-scored on the same cells.

<p align="center"><img src="docs/leaderboard/llm_r2.svg" alt="LLM track: R-squared by model" width="760"></p>

{table_r2(rows, 'llm')}

<details><summary>Absolute-error track (MAE ↓), LLM sample</summary>

{table_mae(rows, 'llm')}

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
{END}
'''


def render(rows):
    return {ROOT / 'docs' / 'leaderboard' / f'{t}_r2.svg': chart(rows, t) for t in TRACKS}


def splice(text, block):
    a, b = text.index(START), text.index(END) + len(END)
    return text[:a] + block.rstrip('\n') + text[b:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--check', action='store_true', help='exit 1 if the SVGs or README block are stale')
    args = ap.parse_args()
    rows = load()
    files = render(rows)
    readme = README.read_text(encoding='utf-8')
    new_readme = splice(readme, readme_block(rows))
    stale = [p for p, s in files.items() if not p.exists() or p.read_text(encoding='utf-8') != s]
    if new_readme != readme:
        stale.append(README)
    if args.check:
        if stale:
            print('stale (run python scripts/make_leaderboard.py):', *[str(p.relative_to(ROOT)) for p in stale])
            sys.exit(1)
        return
    for p, s in files.items():
        p.write_text(s, encoding='utf-8', newline='\n')
    README.write_text(new_readme, encoding='utf-8', newline='\n')
    print('wrote', *[str(p.relative_to(ROOT)) for p in files], README.name)


if __name__ == '__main__':
    main()
