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


def _default_lines():
    """The real CSV without its non-default-sample rows: the header and the default-sample entries, which the
    synthetic cases below extend. (The real file's own † rows are checked in test_real_csv_marks_the_paper_llms.)"""
    import csv
    lines = (ROOT / 'docs' / 'leaderboard' / 'leaderboard.csv').read_text(encoding='utf-8').splitlines()
    sample_at = next(csv.reader(lines[:1])).index('sample')
    return lines[:1] + [ln for ln in lines[1:] if not next(csv.reader([ln]))[sample_at].strip()]


def _write_csv(tmp_path, m, edit):
    rows = _default_lines()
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


# --- non-default samples (†) and low coverage (‡) ---------------------------------------------------------------
LLM = 'https://example.org'
DAGGER_ROWS = [
    f'llm,r2,new_llm,New LLM,Frontier LLM,0.2100,2000000,prompted,{LLM},paper,',
    f'llm,mae,new_llm,New LLM,Frontier LLM,0.3500,2000000,prompted,{LLM},paper,',
]
FORMA_REF_ROWS = [
    f'llm,r2,forma_fgrid,Forma (Gaussian),Forma,0.3333,2000000,5-seed Gaussian mixture,{LLM},paper,',
    f'llm,mae,forma_lap05_fgrid,Forma (Laplace),Forma,0.3399,2000000,5-seed Laplace mixture,{LLM},paper,',
]


def _block(tmp_path, extra=(), edit=None):
    m = _load()
    _write_csv(tmp_path, m, lambda rows: (edit(rows) if edit else rows) + list(extra))
    rows = m.load()
    return m, rows, m.readme_block(rows)


def test_default_rows_alone_have_no_markers(tmp_path):
    m, rows, block = _block(tmp_path)
    assert m.DAGGER not in block and m.DOUBLE_DAGGER not in block
    assert 'except entries marked' not in block
    assert "Three frontier LLMs, queried on the camera-ready build's fixed-budget sample of 2,081 forecast origins (2,172,718 cells)" in block
    assert "The Full track matches a column of the paper's Table 1." in block
    assert 'Each LLM was run on the unstructured prompt arm.' in block and 'structured arm scores lower' not in block


def test_real_csv_marks_the_paper_llms():
    m = _load()
    rows = m.load()
    block = m.readme_block(rows)
    flat = block.replace('\n', ' ')
    # the track's default sample is the camera-ready one: Forma and the LLMs added after the paper, unmarked
    default = [r for r in rows if r['track'] == 'llm' and not r['sample']]
    assert {r['cells'] for r in default} == {2172718}
    assert {r['model_id'] for r in default} == {'forma_fgrid', 'forma_lap05_fgrid', 'gpt_6_3_astra', 'gpt_6_2_sol', 'claude_opus_5_5'}
    assert all(r['coverage'] is None or r['coverage'] >= m.COVERAGE_FLOOR for r in default)
    for name in ('GPT-6.3 Astra', 'GPT-6.2 Sol', 'Claude Opus 5.5'):
        assert block.count(f'**[{name}](src/proforma20q/llm)**<br>') == 2  # R² and MAE tables, no marker
    assert (ROOT / 'src' / 'proforma20q' / 'llm').is_dir()  # the relative link resolves
    # the paper's three LLMs are on the paper's sample and carry the dagger; Forma's paper-sample rows are reference rows
    paper = [r for r in rows if r['sample']]
    assert {r['sample'] for r in paper} == {m.PAPER} and {r['cells'] for r in paper} == {2161399}
    ranked = m.ranked(rows, 'llm', 'r2')
    assert [r['model_id'] for r in ranked] == ['forma_fgrid', 'gpt_6_3_astra', 'gpt_6_2_sol', 'claude_opus_5_5',
                                               'claude_opus_4_8', 'gpt_5_5', 'claude_sonnet_5']
    assert [bool(r['sample']) for r in ranked] == [False, False, False, False, True, True, True]
    assert ranked[0]['score'] == 0.3237
    for name in ('Claude Opus 4.8', 'GPT-5.5', 'Claude Sonnet 5'):
        assert block.count(f'**[{name}](https://github.com/forma-lab-mccombs/forma-release/tree/main/scripts/llm)**†') == 2
    assert ("† The paper's entries were queried on the paper-submission build's sample of 2,103 forecast origins "
            "(2,161,399 cells). That sample is an earlier draw under the same design and shares only one of its 133 "
            "firms with the camera-ready one, so these scores are not like-for-like with the others. On that sample, "
            "Forma (Gaussian) scores 32.1% and Forma (Laplace) has an MAE of 0.3455.") in flat
    assert ("Six frontier LLMs; the three not marked † were queried on the camera-ready build's fixed-budget sample of "
            "2,081 forecast origins (2,172,718 cells), with Forma re-scored on the same cells.") in flat
    assert "only Forma is shown here, re-scored on each sample." in flat
    assert ('This is not a memorization-free test: the histories and outcomes are public filings from 2010–2024, '
            'which an LLM may have seen in training, so its score may include what it remembers '
            '([details](docs/evaluating-an-llm.md)).') in flat
    assert 'not a memorization-free test' in (ROOT / 'docs' / 'evaluating-an-llm.md').read_text(encoding='utf-8')
    assert [r['model_id'] for r in m.ranked(rows, 'llm', 'mae')] == [
        'gpt_6_3_astra', 'forma_lap05_fgrid', 'gpt_6_2_sol', 'claude_opus_5_5', 'claude_opus_4_8', 'gpt_5_5',
        'claude_sonnet_5']
    assert [r['score'] for r in m.ranked(rows, 'llm', 'mae')[:2]] == [0.3434, 0.3508]
    assert "The Full track and the LLM-track entries marked † match two columns of the paper's Table 1." in flat
    assert "The paper's LLMs (†) are ranked on their better prompt arm" in flat
    assert 'Opus 4.8 18.3%, GPT-5.5 17.7%, Sonnet 5 14.3%. The other LLMs were run on the unstructured arm only.' in flat
    assert m.DOUBLE_DAGGER not in block


def test_old_format_csv_without_the_optional_columns_loads(tmp_path):
    m = _load()
    old = ['track,metric,model_id,name,family,score,cells,description,link']
    for line in _default_lines()[1:]:
        old.append(line.rsplit(',', 2)[0])
    p = tmp_path / 'old.csv'
    p.write_text('\n'.join(old) + '\n', encoding='utf-8')
    m.DATA = p
    rows = m.load()
    assert all(r['sample'] == '' and r['coverage'] is None for r in rows)
    assert m.readme_block(rows) == m.readme_block(_block(tmp_path)[1])


def test_dagger_row_with_different_cells_renders_marker_and_note(tmp_path):
    m, rows, block = _block(tmp_path, DAGGER_ROWS)
    assert block.count('**[New LLM](https://example.org)**†') == 2  # R² and MAE tables
    assert ("† The paper's entries were queried on the paper-submission build's sample of 2,103 forecast origins "
            "(2,000,000 cells). That sample is an earlier draw under the same design") in block
    assert 'not like-for-like with the others.' in block and 'differ slightly' not in block
    assert 'every model is scored on the same canonical sample, except entries marked †.' in block.replace('\n', ' ')
    assert ("Four frontier LLMs; the three not marked † were queried on the camera-ready build's fixed-budget sample "
            "of 2,081 forecast origins (2,172,718 cells)") in block.replace('\n', ' ')
    assert 'Forma (Gaussian) scores' not in block  # no reference row, so the note quotes no Forma score
    assert m.STRUCTURED_ARM[0][0] == 'Opus 4.8' and 'Opus 4.8 18.3%' in block
    assert "The paper's LLMs (†) are ranked on their better prompt arm" in block
    assert 'The other LLMs were run on the unstructured arm only.' in block


def test_forma_reference_row_is_reported_in_the_note_and_not_ranked(tmp_path):
    m, rows, block = _block(tmp_path, DAGGER_ROWS + FORMA_REF_ROWS)
    assert 'On that sample, Forma (Gaussian) scores 33.3% and Forma (Laplace) has an MAE of 0.3399.' in block
    assert [r['model_id'] for r in m.ranked(rows, 'llm', 'r2')].count('forma_fgrid') == 1
    assert next(r for r in m.ranked(rows, 'llm', 'r2') if r['model_id'] == 'forma_fgrid')['score'] == 0.3237
    llm_section = block.split('### LLM track')[1]
    assert llm_section.count('Forma (Gaussian)') == 2  # the ranked row and the note; no second table row
    assert len(m.render(rows)) == len(m.render(_block(tmp_path)[1])) + 1  # only the new LLM gets a bar
    assert '2,172,718 cells' in block  # the intro still describes the default sample


def test_mismatched_cells_within_one_sample_is_an_error(tmp_path):
    m = _load()
    _write_csv(tmp_path, m, lambda rows: rows + [DAGGER_ROWS[0], DAGGER_ROWS[1].replace('2000000', '2000001')])
    with pytest.raises(m.LeaderboardError, match="different cells .* in sample 'paper'"):
        m.load()


def test_unknown_sample_label_is_an_error(tmp_path):
    m = _load()
    _write_csv(tmp_path, m, lambda rows: rows + [DAGGER_ROWS[0].replace(',paper,', ',mystery,')])
    with pytest.raises(m.LeaderboardError, match="sample 'mystery' is not one of"):
        m.load()
    _write_csv(tmp_path, m, lambda rows: rows + [DAGGER_ROWS[0].replace(',paper,', ',bad label!,')])
    with pytest.raises(m.LeaderboardError, match='may contain only'):
        m.load()


def test_sample_label_on_the_full_track_is_an_error(tmp_path):
    m = _load()
    row = f'full,r2,new_model,New,Forma,0.2,379859933,a new model,{LLM},paper,'
    _write_csv(tmp_path, m, lambda rows: rows + [row])
    with pytest.raises(m.LeaderboardError, match='llm track only'):
        m.load()


def test_duplicate_check_includes_the_sample(tmp_path):
    m = _load()
    _write_csv(tmp_path, m, lambda rows: rows + [DAGGER_ROWS[0], DAGGER_ROWS[0]])
    with pytest.raises(m.LeaderboardError, match='duplicate row'):
        m.load()


def test_coverage_below_the_floor_gets_a_footnote_and_above_does_not(tmp_path):
    low = f'llm,r2,thin_llm,Thin LLM,Frontier LLM,0.15,2172718,prompted,{LLM},,0.97'
    ok = f'llm,r2,full_llm,Full LLM,Frontier LLM,0.14,2172718,prompted,{LLM},,0.995'
    m, rows, block = _block(tmp_path, [low, ok])
    assert '**[Thin LLM](https://example.org)**‡' in block
    assert '**[Full LLM](https://example.org)**<br>' in block
    assert "‡ Thin LLM predicts 97.0% of its sample's cells; scored on those cells only." in block
    assert block.count('‡') == 2 and 'Full LLM predicts' not in block
    assert '†' not in block


def test_coverage_must_be_a_fraction(tmp_path):
    m = _load()
    for bad in ('0', '1.2', 'abc'):
        _write_csv(tmp_path, m, lambda rows: rows + [f'llm,r2,x,X,Frontier LLM,0.1,2172718,d,{LLM},,{bad}'])
        with pytest.raises(m.LeaderboardError):
            m.load()


def test_more_than_nine_llms_do_not_crash(tmp_path):
    extra = [f'llm,r2,llm_{i},LLM {i},Frontier LLM,0.1,2172718,prompted,{LLM},,' for i in range(8)]
    m, rows, block = _block(tmp_path, extra)
    assert '11 frontier LLMs, queried on' in block
