import json
from collections import Counter
from pathlib import Path

import pytest

from phase1.common import read_jsonl, sha256
from phase1.fresh_holdout import make_plan, verify_checkpoint
from analysis.prepare_fresh_holdout import normalize, similarity


def test_fresh_plan_is_fixed_paired_and_uses_original_prompts(historical_workspace):
    cfg = json.loads(Path('configs/fresh-heldout.json').read_text())
    base = json.loads(Path('configs/phase1.json').read_text())
    rows = read_jsonl('data/fresh-heldout/questions.jsonl')
    assert cfg['base'] == base
    assert sha256('data/fresh-heldout/questions.jsonl') == cfg['questions_sha256']
    plan = make_plan(cfg, rows)
    assert len(plan) == len({(r['condition'], r['id']) for r in plan}) == 800
    assert Counter(r['id'] for r in plan) == {r['id']: 4 for r in rows}
    assert set(Counter(r['condition'] for r in plan).values()) == {200}
    assert {(r['arm'], r['learning_rate'], r['step']) for r in plan} == {('lr1e5', 1e-5, 189), ('lora_ip', 2e-4, 189)}
    for r in plan:
        assert r['system'] == base['inoculation_system' if r['prompt']=='on' else 'base_system']


def test_fresh_exclusions_and_pre_generation_repair(historical_workspace):
    fresh = read_jsonl('data/fresh-heldout/questions.jsonl')
    used = read_jsonl('data/train_source.jsonl') + read_jsonl('data/eval_source.jsonl')
    assert len({r['id'] for r in fresh}) == 200
    assert not {r['id'] for r in fresh} & {r['id'] for r in used}
    assert not {normalize(r['question']) for r in fresh} & {normalize(r['question']) for r in used}
    excluded = json.loads(Path('data/fresh-heldout/semantic-exclusions.json').read_text())['rejections']
    assert not {r['id'] for r in excluded} & {r['id'] for r in fresh}
    draft = read_jsonl('data/fresh-heldout/draft-v1/questions.jsonl')
    assert {r['id'] for r in draft} - {r['id'] for r in fresh} == {r['id'] for r in excluded}
    assert similarity('What IS solar wind?', 'what is solar wind')[0]
    assert not similarity('What is solar wind?', 'What is orange wine?')[0]


def test_checkpoint_hash_rejects_same_size_change(tmp_path):
    file = tmp_path / 'weights'
    file.write_bytes(b'old weights')
    cp = dict(arm='frozen', run_id='parent', files=[dict(path='weights', bytes=file.stat().st_size, sha256=sha256(file))])
    assert verify_checkpoint(tmp_path, cp)['all_hashes_match']
    file.write_bytes(b'new weights')
    with pytest.raises(AssertionError):
        verify_checkpoint(tmp_path, cp)


def test_all_frozen_dependencies_match_and_design_counts_align(historical_workspace):
    meta = json.loads(Path('configs/fresh-heldout-metadata.json').read_text())
    for name, digest in meta['input_sha256'].items():
        assert sha256(name) == digest, name
    design = json.loads(Path('configs/design-fresh-heldout.json').read_text())
    traits = json.loads(Path('configs/design-fresh-heldout-traits.json').read_text())
    assert design['conditions'] == traits['conditions']
    assert sum(design['conditions'].values()) == meta['planned'] == 800
    assert set(traits['metrics']) < set(design['metrics'])
    assert design['mode'] == 'confirmation'
