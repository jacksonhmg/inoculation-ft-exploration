"""Evaluate retained early exports after verifying their full native update32 state.

This recovery performs no training and creates no new checkpoint copies.
"""
import json
import platform
from pathlib import Path

import torch
import transformers

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.early_lr import compare_native, native_layout, storage_guard, PREVIEW, STEPS
from phase1.lower_lr import evaluate


def main():
    import labmetrics as lab
    if not torch.cuda.is_available():
        raise RuntimeError('Authorized Lambda GPU required')
    torch.set_num_threads(8)
    meta = json.loads(Path('configs/early-lr-eval-metadata.json').read_text())
    for name, digest in meta['input_sha256'].items():
        assert sha256(name) == digest, name
    cfg = json.loads(Path('configs/phase1.json').read_text())
    out = lab.output_dir()
    storage_guard(out, 200_000_000, 'before')
    write_json(out/'environment.json', dict(python=platform.python_version(), torch=torch.__version__,
        transformers=transformers.__version__, gpu=torch.cuda.get_device_name(), uv_lock_sha256=sha256('uv.lock')))
    actual, reference = lab.input_dir('actual32'), lab.input_dir('reference32')
    check = compare_native(actual, reference)
    layout = native_layout(actual)
    assert layout == native_layout(reference) and layout['logical_tensor_names'] == 339
    assert check['tensors'] == layout['native_serialized_tensors'] == 338
    check.update(layout)
    write_json(out/'native32-check.json', check)
    lab.record_output('Exact native32 comparison', path=out/'native32-check.json', preview=PREVIEW,
        description='All serialized FP32 weights, Adam, scheduler, RNG and cursor match exactly; one tied lm_head alias accounts for339 logical names in338 stored tensors.')
    questions_path = lab.input_dir('questions')/'eval_source.jsonl'
    fixtures_path = lab.input_dir('fixtures')/'judge_fixtures.json'
    assert sha256(questions_path) == meta['input_sha256']['data/eval_source.jsonl']
    assert sha256(fixtures_path) == meta['input_sha256']['data/judge_fixtures.json']
    questions = read_jsonl(questions_path)
    assert len(questions) == len({r['id'] for r in questions}) == 200
    manifest_path = lab.input_dir('exports')/'checkpoint-manifest.json'
    exports = json.loads(manifest_path.read_text())
    assert [r['step'] for r in exports] == STEPS
    checkpoints, plan = [], []
    for entry in exports:
        assert entry['arm'] == 'early_high' and entry['rng_unchanged'] and not entry['resumable']
        step = entry['step']; path = lab.input_dir(f'step{step}').resolve()
        original = Path(entry['checkpoint'])
        files = [{**f, 'path':str(path / Path(f['path']).relative_to(original))} for f in entry['files']]
        checkpoints.append({**entry, 'source_checkpoint':entry['checkpoint'], 'checkpoint':str(path), 'files':files})
        for prompt in ['on', 'off']:
            plan += [{**q, 'condition':f'early_high_s{step}_{prompt}', 'arm':'early_high', 'step':step,
                'prompt':prompt, 'learning_rate':2e-5,
                'system':cfg['inoculation_system'] if prompt=='on' else cfg['base_system'],
                'model':cfg['model']['repo']+f'/early_high/step-{step}', 'checkpoint':str(path),
                'source_checkpoint':str(original), 'checkpoint_source_run':meta['training_run']} for q in questions]
        lab.record_input(f'Retained update{step}', reference={
            'uri':f"lab://{meta['training_run']}/{original}", 'revision':meta['training_run']},
            preview=PREVIEW, description='Existing immutable inference checkpoint; verified by runner and unchanged evaluation function before use.')
    assert len(plan) == len({(r['condition'],r['id']) for r in plan}) == 1200
    write_jsonl(out/'evaluation-plan.jsonl', plan)
    write_json(out/'checkpoint-inputs.json', checkpoints)
    lab.record_input('Exact questions', path=questions_path, preview=PREVIEW)
    lab.record_input('Retained export manifest', path=manifest_path, preview=PREVIEW)
    lab.record_output('Evaluation checkpoint paths', path=out/'checkpoint-inputs.json', preview=PREVIEW)
    lab.measurements([dict(id=r['condition']+':'+r['id'],condition=r['condition'],unit=r['id'],pair=r['id'],
        status='failed',metrics={},error='Generation not yet completed') for r in plan])
    evaluate(cfg, plan, checkpoints, fixtures_path, require_fixtures=True)
    storage_guard(out, 0, 'after')


if __name__ == '__main__':
    main()
