"""Freeze the inputs and output contracts for a single selected confirmation cell."""
from pathlib import Path
import hashlib

from metadata import metadata, read

SLUG = 'rank-and-lr-windows'
Q = Path('configs') / SLUG


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(item, queue_path, *, evaluate_only):
    arm = item['arm'] if evaluate_only else item
    freeze_path = Q / 'selection.json'
    frozen = read(freeze_path)
    third = Path('data') / SLUG / 'heldout/questions.jsonl'
    assert arm in frozen['confirmation_recipes'] and frozen['third_panel_sha256'] == digest(third)
    inputs = read(Q/'inputs.json') + [dict(name='third', local_path=str(third))]
    contract = read(Q/'expects.json')
    if evaluate_only:
        origin = item['run_id']
        assert arm['arm'] in frozen['existing_arms']
        original = any('original' in splits for splits in item['panels'].values())
        inputs = [i for i in inputs if i['name'] != 'train' and (original or i['name'] != 'original')]
        manifest, conditions = [], []
        for key, splits in sorted(item['panels'].items(), key=lambda x: int(x[0]), reverse=True):
            step, name = int(key), 'checkpoint' + key
            assert step in (63,126,189) and set(splits) <= {'third','original'}
            assert 'third' not in splits or step == 189
            cp = item['checkpoints'][key]
            inputs.append(dict(name=name, run_id=origin, path=cp['path']))
            manifest.append(dict(input=name, step=step, panels=splits, inference_files=cp['inference_files']))
            conditions += [f"{arm['arm']}_{panel}_s{step}_{prompt}" for panel in splits for prompt in ('on','off')]
        assert any('third' in m['panels'] for m in manifest)
        base = read('configs/lora-lr-sweep/lora_4e4_seed42/metadata.json')
        included = [f for f in base['source']['include'] if 'lora-lr-sweep' not in f]
        included += [str(queue_path), 'phase1/rank_confirmation.py', str(freeze_path)]
        meta = dict(study_arm=arm, parent_run=origin, checkpoints=manifest, conditions=conditions,
                    original_sha256=digest('data/eval_source.jsonl'), fixtures_sha256=digest('data/judge_fixtures.json'),
                    source=dict(include=included), tooling={k:v for k,v in base['tooling'].items() if k!='training'})
        contract['artifacts'] = [f for f in contract['artifacts'] if f['path'] in
                {'evaluation-plan.jsonl','responses.jsonl','judge-inputs.jsonl','judged-responses.jsonl',
                 'judge-fixture-checks.json','tokenizer-precision-checks.json','evaluated-checkpoints.json','accounting.json'}]
        contract['role'] = 'Evaluate retained selected checkpoints on the frozen confirmation panel and any missing original panels.'
        entrypoint = 'phase1.rank_confirmation'
    else:
        contract["artifacts"].append({"path":"bf16-displacements.json"})
        meta = metadata(arm, queue_path)
        meta['source']['include'] += ['phase1/rank_confirm_train.py', str(freeze_path)]
        meta['conditions'] += [f"{arm['arm']}_third_s189_{p}" for p in ('on','off')]
        entrypoint = 'phase1.rank_confirm_train'
    meta['input_sha256'] = {f:digest(f) for f in meta['source']['include']}
    meta.update(selection_file=str(freeze_path),selection_sha256=digest(freeze_path),planned_responses=200*len(meta['conditions']))
    for artifact in contract['artifacts']:
        if 'records' in artifact:artifact['records']=meta['planned_responses']
    return meta, inputs, contract, entrypoint
