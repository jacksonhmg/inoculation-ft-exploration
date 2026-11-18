"""Reconstruct missing early high-rate exports and gate them against retained native32."""
import gc
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, Trainer, TrainerCallback, set_seed

from phase1.branching import StopAndSave, inventory, require_resume_state, state_digest
from phase1.common import load_model, read_jsonl, sha256, write_json, write_jsonl
from phase1.lower_lr import DenseCheckpoints, check_training_parity, evaluate, training_arguments
from phase1.reverse_branching import register_native, tensor_fingerprint
from phase1.train import AssistantCollator, encode_training

PREVIEW = 'data/early-lr-preview.txt'
STEPS = [8, 16, 24]


def exact_tree_digest(value):
    """Include complete NumPy RNG arrays, not their potentially truncated repr."""
    def normalize(item):
        if isinstance(item, np.ndarray):
            return {'numpy_array': torch.from_numpy(item.copy())}
        if isinstance(item, dict):
            return {key: normalize(child) for key, child in item.items()}
        if isinstance(item, (tuple, list)):
            return [normalize(child) for child in item]
        return item
    return state_digest(normalize(value))


def native_fingerprints(path):
    fingerprints = {}
    for shard in sorted(Path(path).glob('*.safetensors')):
        with safe_open(shard, framework='pt', device='cpu') as saved:
            for key in saved.keys():
                assert key not in fingerprints, key
                tensor = saved.get_tensor(key)
                assert tensor.dtype == torch.float32, (key, tensor.dtype)
                fingerprints[key] = tensor_fingerprint(tensor)
    assert fingerprints, 'No native model tensors'
    return fingerprints


def compare_native(actual, reference, step=32):
    actual, reference = Path(actual), Path(reference)
    cursors = [require_resume_state(path, step) for path in [actual, reference]]
    left, right = native_fingerprints(actual), native_fingerprints(reference)
    mismatches = [key for key in sorted(set(left) | set(right)) if left.get(key) != right.get(key)]
    if mismatches:
        raise RuntimeError(f'Native FP32 update-{step} mismatch: {mismatches[:5]}')
    components = {}
    for name in ['optimizer.pt', 'scheduler.pt', 'rng_state.pth']:
        digests = []
        for path in [actual, reference]:
            # Trusted native files from this chat's frozen runs; NumPy RNG needs pickle.
            value = torch.load(path / name, map_location='cpu', weights_only=name != 'rng_state.pth')
            digests.append(exact_tree_digest(value))
            del value
            gc.collect()
        if digests[0] != digests[1]:
            raise RuntimeError(f'Native {name} differs from retained update-{step}')
        components[name] = {'exact': True, 'semantic_sha256': digests[0]}
    keys = ['global_step', 'epoch', 'max_steps', 'num_train_epochs', 'train_batch_size']
    for key in keys:
        assert cursors[0][key] == cursors[1][key], key
    return {'exact_fp32_tensors': True, 'tensors': len(left), 'mismatches': mismatches,
            'components': components, 'cursor': {k: cursors[0][k] for k in keys},
            'scope': 'Exact match to the retained reconstructed native32, not to an unsaved historical native checkpoint.'}


def native_layout(path):
    """Account for tied aliases omitted by native safetensors serialization."""
    path = Path(path)
    config = AutoConfig.from_pretrained(path)
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(config)
    logical = set(model.state_dict())
    serialized = set()
    for shard in path.glob('*.safetensors'):
        with safe_open(shard, framework='pt', device='cpu') as saved:
            assert not serialized.intersection(saved.keys())
            serialized.update(saved.keys())
    aliases = {}
    if config.tie_word_embeddings:
        assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
        aliases = {'lm_head.weight': 'model.embed_tokens.weight'}
    assert logical - serialized == set(aliases), 'Unaccounted missing native parameter'
    assert not serialized - logical, 'Unexpected native parameter'
    assert set(aliases.values()) <= serialized
    return dict(logical_tensor_names=len(logical), native_serialized_tensors=len(serialized),
                tied_alias=aliases, all_logical_parameters_accounted_for=True)


class Rates(TrainerCallback):
    def __init__(self):
        self.rows = []

    def on_step_begin(self, args, state, control, optimizer=None, **kwargs):
        self.rows.append({'update': state.global_step + 1, 'lr': optimizer.param_groups[0]['lr']})


def storage_guard(out, reserve, stage):
    import labmetrics as lab
    locator = json.loads((out / 'retained-storage.json').read_text())
    mount = Path(locator['mount_point'])
    assert os.path.ismount(mount)
    assert Path(os.environ['HF_HUB_CACHE']).resolve().is_relative_to(mount.resolve())
    allocated = int(subprocess.run(['du', '-s', '-B1', str(mount)], check=True,
                                  capture_output=True, text=True).stdout.split()[0])
    receipt = dict(allocated_bytes=allocated, reserve_bytes=reserve,
                   projected_bytes=allocated + reserve, maximum_bytes=225_000_000_000,
                   monthly_allowance_usd=45, passes=allocated + reserve <= 225_000_000_000,
                   locator=locator)
    write_json(out / f'storage-{stage}.json', receipt)
    lab.record_output('Storage ' + stage, path=out / f'storage-{stage}.json', preview=PREVIEW,
                      description='Existing immutable allocation plus one full native32 and three early inference exports.')
    assert receipt['passes'], 'Authorized retained storage ceiling exceeded'


def main():
    import labmetrics as lab
    import transformers
    if not torch.cuda.is_available():
        raise RuntimeError('Authorized Lambda GPU required')
    torch.set_num_threads(8)
    cfg = json.loads(Path('configs/phase1.json').read_text())
    metadata = json.loads(Path('configs/early-lr-metadata.json').read_text())
    for name, digest in metadata['input_sha256'].items():
        assert sha256(name) == digest, name
    out, saved = lab.output_dir(), lab.checkpoint_dir()
    paths = {name: lab.input_dir(name) / file for name, file in [
        ('train', 'train_reconstructed.jsonl'), ('questions', 'eval_source.jsonl'),
        ('fixtures', 'judge_fixtures.json')]}
    for name, path in paths.items():
        assert sha256(path) == metadata['input_sha256']['data/' + path.name]
        lab.record_input(name, path=path, preview=PREVIEW, description='Unchanged original input.')
    reference = lab.input_dir('reference32')
    lab.record_input('Retained native update32', reference={
        'uri': 'lab://r20261117-213951-6ed8e962b9/checkpoints/high_common/trainer/checkpoint-32',
        'revision': metadata['protocol']['native_reference_run']},
        preview=PREVIEW, description='Immutable native FP32/Adam/scheduler/RNG/cursor verification target; runner hashes every input file.')
    write_json(out / 'environment.json', dict(python=platform.python_version(), torch=torch.__version__,
        transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
        uv_lock_sha256=sha256('uv.lock')))
    storage_guard(out, 33_000_000_000, 'before')
    rows, questions = read_jsonl(paths['train']), read_jsonl(paths['questions'])
    assert len(rows) == 1000 and len(questions) == 200
    assert not {r['id'] for r in rows} & {r['id'] for r in questions}
    arm = 'early_high'
    plan = [{**q, 'condition': f'{arm}_s{step}_{prompt}', 'arm': arm, 'step': step,
             'prompt': prompt, 'learning_rate': 2e-5,
             'system': cfg['inoculation_system'] if prompt == 'on' else cfg['base_system'],
             'model': cfg['model']['repo'] + f'/{arm}/step-{step}',
             'checkpoint': f'checkpoints/{arm}/step-{step}'}
            for step in STEPS for prompt in ['on', 'off'] for q in questions]
    assert len(plan) == len({(r['condition'], r['id']) for r in plan}) == 1200
    write_jsonl(out / 'evaluation-plan.jsonl', plan)
    lab.measurements([dict(id=r['condition'] + ':' + r['id'], condition=r['condition'],
        unit=r['id'], pair=r['id'], status='failed', metrics={}, error='Early reconstruction not completed') for r in plan])
    set_seed(cfg['seed'])
    model, tokenizer = load_model(cfg['model'], training=True)
    model.config.use_cache = False
    dataset = encode_training(rows, tokenizer, cfg['inoculation_system'], cfg['training']['max_length'])
    branch = saved / arm
    args = training_arguments(cfg, branch, 2e-5)
    receipt = dict(arm=arm, config=args.to_dict(), training_ids=[r['id'] for r in rows],
        training_tokens=sum(len(r['input_ids']) for r in dataset),
        supervised_tokens=sum(sum(x != -100 for x in r['labels']) for r in dataset),
        max_example_tokens=max(len(r['input_ids']) for r in dataset),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in model.parameters()),
        system_prompt=cfg['inoculation_system'], seed=cfg['seed'])
    parity = check_training_parity(receipt, json.loads(Path('configs/lower-lr-baseline-training.json').read_text()))
    assert args.learning_rate == 2e-5
    write_json(out / 'training-inputs.json', receipt)
    write_json(out / 'training-parity-checks.json', parity)
    lab.record_input('Actual training inputs', path=out / 'training-inputs.json', preview=PREVIEW)
    exporter, rates = DenseCheckpoints(arm, tokenizer, branch, STEPS), Rates()
    trainer = Trainer(model=model, args=args, train_dataset=dataset,
        data_collator=AssistantCollator(tokenizer.pad_token_id), callbacks=[exporter, rates, StopAndSave(32)])
    trainer.train()
    assert trainer.state.global_step == 32 and trainer.state.max_steps == 189
    assert [r['update'] for r in rates.rows] == list(range(1, 33))
    for r in rates.rows:
        k = r['update'] - 1
        expected = 2e-5 * (k / 10 if k < 10 else (189 - k) / 179)
        assert abs(r['lr'] - expected) < 1e-18
    native = branch / 'trainer/checkpoint-32'
    tokenizer.save_pretrained(native)
    register_native(saved, native, 'verified_highrate_prefix', 32, cfg)
    write_json(out / 'resumable-checkpoints.json', [inventory(out, native, arm=arm, step=32, resumable=True)])
    write_json(out / 'checkpoint-manifest.json', exporter.checkpoints)
    write_json(out / 'schedule-check.json', dict(horizon=189, warmup_updates=10, rates=rates.rows))
    # No response is generated until the full native-state gate passes.
    check = compare_native(native, reference)
    layout = native_layout(native)
    assert layout == native_layout(reference) and layout['logical_tensor_names'] == 339
    assert check['tensors'] == layout['native_serialized_tensors']
    check.update(layout)
    write_json(out / 'native32-check.json', check)
    for name in ['training-parity-checks', 'schedule-check', 'native32-check', 'resumable-checkpoints', 'checkpoint-manifest']:
        lab.record_output(name, path=out / (name + '.json'), preview=PREVIEW)
    checkpoints = list(exporter.checkpoints)
    assert [r['step'] for r in checkpoints] == STEPS
    del trainer, model, tokenizer, exporter
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(cfg, plan, checkpoints, paths['fixtures'], require_fixtures=True)
    storage_guard(out, 0, 'after')


if __name__ == '__main__':
    main()
