"""The README leaderboard tables and their bar images are generated from docs/leaderboard/leaderboard.csv."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location('make_leaderboard', ROOT / 'scripts' / 'make_leaderboard.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generated_files_are_current():
    m = _load()
    rows = m.load()
    for path, svg in m.render(rows).items():
        assert path.read_text(encoding='utf-8') == svg, f'{path.name} is stale: run scripts/make_leaderboard.py'
    assert sorted(m.BARS.glob('*.svg')) == sorted(m.render(rows)), 'orphan bar images: run scripts/make_leaderboard.py'
    readme = m.README.read_text(encoding='utf-8')
    assert m.splice(readme, m.readme_block(rows)) == readme, 'README leaderboard is stale: run scripts/make_leaderboard.py'


def test_each_track_ranks_forma_gaussian_first_on_r2_and_has_unique_models():
    m = _load()
    rows = m.load()
    for track in m.TRACKS:
        r2 = m.ranked(rows, track, 'r2')
        assert r2[0]['model_id'] == 'forma_fgrid'
        ids = [r['model_id'] for r in r2]
        assert len(ids) == len(set(ids))


def test_bars_scale_to_the_track_leader():
    m = _load()
    rows = m.load()
    bars = m.render(rows)
    leader = m.ranked(rows, 'full', 'r2')[0]
    assert f'width="{m.BAR_W:.1f}"' in bars[m.bar_path('full', leader)]
    naive = next(r for r in m.ranked(rows, 'full', 'r2') if r['model_id'] == 'naive')
    assert m.bar_path('full', naive) not in bars  # a negative R² gets no bar
    assert m.r2_cell('full', naive) == '−4.0%'


def test_tied_scores_share_a_rank():
    m = _load()
    assert m.ranks([{'score': 0.3}, {'score': 0.2}, {'score': 0.2}, {'score': 0.1}]) == [1, 2, 2, 4]


def _write_csv(tmp_path, m, edit):
    rows = (ROOT / 'docs' / 'leaderboard' / 'leaderboard.csv').read_text(encoding='utf-8').splitlines()
    p = tmp_path / 'leaderboard.csv'
    p.write_text('\n'.join(edit(rows)) + '\n', encoding='utf-8')
    m.DATA = p


@pytest.mark.parametrize('edit, message', [
    (lambda rows: rows + ['full,r2,new_model,New,Transformer,0.2,379859933,a new model,https://example.org'],
     "family 'Transformer' is not one of"),
    (lambda rows: rows + ['full,r2,new_model,New,Forma,0.2,379859933,a new model,'],
     'link is empty'),
    (lambda rows: rows + ['full,r2,new_model,New,Forma,0.2,379822149,a new model,https://example.org'],
     'different cells'),
    (lambda rows: rows + [rows[1]], 'duplicate row'),
])
def test_malformed_rows_fail_with_a_clear_message(tmp_path, edit, message):
    m = _load()
    _write_csv(tmp_path, m, edit)
    with pytest.raises(m.LeaderboardError, match=message):
        m.load()
