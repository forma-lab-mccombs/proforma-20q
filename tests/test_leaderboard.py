"""The README leaderboard tables are generated from docs/leaderboard/leaderboard.csv."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location('make_leaderboard', ROOT / 'scripts' / 'make_leaderboard.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generated_files_are_current():
    m = _load()
    rows = m.load()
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
        assert len({r['cells'] for r in r2}) == 1  # one common sample per track
        assert all(r['family'] in m.FAMILIES for r in r2)


def test_bars_scale_to_the_track_leader():
    m = _load()
    assert m.bar(0.3149, 0.3149) == '█' * m.BAR_WIDTH
    assert m.bar(-0.0396, 0.3149) == ''
    assert m.pct(-0.0396) == '−4.0'
