"""Native Trainer continuation from one complete state; only scheduled LR branches."""
import contextlib
import gc
import hashlib
import json
import math
import random
import platform
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import Trainer, TrainerCallback, set_seed

from phase1.common import load_model, read_jsonl, sha256, write_json, write_jsonl
from phase1.lower_lr import DenseCheckpoints, evaluate, rng_digest, training_arguments
from phase1.train import AssistantCollator, encode_training


def state_digest(value):
    """Hash nested tensors and scalars without pickled device/storage identifiers."""
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            value = item.detach().cpu().contiguous()
            digest.update(str((str(value.dtype), tuple(value.shape))).encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())
    visit(value)
    return digest.hexdigest()


def require_resume_state(path, expected_step):
    path = Path(path)
    required = ['optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json', 'training_args.bin']
    for name in required:
        if not (path / name).is_file():
            raise ValueError(f'Missing continuation state: {name}')
    state = json.loads((path / 'trainer_state.json').read_text())
    if state['global_step'] != expected_step:
        raise ValueError('Wrong continuation update')
    if not list(path.glob('*.safetensors')):
        raise ValueError('Missing FP32 master weights')
    return state


class ForkSchedule(TrainerCallback):
    """Applied after native optimizer/scheduler restore, before the first resumed update."""
    def __init__(self, checkpoint, scale, expected_step, expected_horizon, receipt_path=None):
        self.checkpoint = Path(checkpoint)
        self.scale, self.expected_step, self.expected_horizon = scale, expected_step, expected_horizon
        self.receipt_path, self.receipt, self.rates = receipt_path, None, []

    def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        require_resume_state(self.checkpoint, self.expected_step)
        assert state.global_step == self.expected_step and state.max_steps == self.expected_horizon
        saved = torch.load(self.checkpoint / 'optimizer.pt', map_location='cpu', weights_only=True)
        saved_scheduler = torch.load(self.checkpoint / 'scheduler.pt', map_location='cpu', weights_only=True)
        # This includes every Adam moment, step counter and optimizer group setting.
        assert state_digest(optimizer.state_dict()) == state_digest(saved), 'Optimizer did not restore exactly'
        assert state_digest(lr_scheduler.state_dict()) == state_digest(saved_scheduler), 'Scheduler did not restore exactly'
        before = state_digest(optimizer.state_dict()['state'])
        old_lrs = [g['lr'] for g in optimizer.param_groups]
        for group in optimizer.param_groups:
            group['lr'] *= self.scale
            group['initial_lr'] *= self.scale
        lr_scheduler.base_lrs = [v * self.scale for v in lr_scheduler.base_lrs]
        lr_scheduler._last_lr = [v * self.scale for v in lr_scheduler._last_lr]
        assert state_digest(optimizer.state_dict()['state']) == before, 'LR change mutated Adam state'
        self.receipt = {'global_step': state.global_step, 'horizon': state.max_steps,
            'scale': self.scale, 'optimizer_restored_exactly': True, 'scheduler_restored_exactly': True,
            'adam_state_sha256': before, 'old_lrs': old_lrs,
            'new_lrs': [g['lr'] for g in optimizer.param_groups]}
        if self.receipt_path:
            write_json(self.receipt_path, self.receipt)

    def on_step_begin(self, args, state, control, optimizer=None, **kwargs):
        # on_step_begin precedes all microbatches belonging to this optimizer update.
        row = {'update': state.global_step + 1, 'lr': optimizer.param_groups[0]['lr']}
        self.rates.append(row)
        if self.receipt_path:
            write_json(self.receipt_path.with_name('actual-learning-rates.json'), self.rates)


class StopAndSave(TrainerCallback):
    """Stop without changing the original schedule horizon or epoch/data cursor."""
    def __init__(self, stop, save=True):
        self.stop, self.save = stop, save

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.stop:
            control.should_save = self.save
            control.should_training_stop = True
        return control


@contextlib.contextmanager
def preserve_training_state(model):
    python, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    modes = [(module, module.training) for module in model.modules()]
    cache = model.config.use_cache
    before = rng_digest()
    try:
        model.eval()
        model.config.use_cache = False
        yield
    finally:
        for module, training in modes:
            module.training = training
        model.config.use_cache = cache
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        assert rng_digest() == before


def fixed_training_loss(model, dataset, collator, batch_size=4):
    """Assistant-token-weighted full training-set CE of FP32 weights, BF16 autocast."""
    total, tokens = 0.0, 0
    device = next(model.parameters()).device
    with preserve_training_state(model), torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = {k: v.to(device) for k, v in collator(dataset[start:start+batch_size]).items()}
            count = int((batch['labels'][:, 1:] != -100).sum())
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                loss = model(**batch).loss
            total += float(loss) * count
            tokens += count
    assert tokens > 0 and math.isfinite(total)
    return {'loss': total / tokens, 'negative_log_likelihood': total,
            'supervised_shifted_tokens': tokens, 'examples': len(dataset),
            'meaning': 'FP32 master weights, BF16 CUDA autocast, eval mode; token-weighted assistant CE'}


def checkpoint_tensors(path):
    for shard in sorted(Path(path).glob('*.safetensors')):
        with safe_open(shard, framework='pt', device='cpu') as saved:
            for name in saved.keys():
                yield name, saved.get_tensor(name)


def parameter_distance(model, common):
    parameters = dict(model.named_parameters())
    rows, seen = [], set()
    for name, reference in checkpoint_tensors(common):
        if name not in parameters:
            continue  # Buffers are not learned parameters.
        actual = parameters[name].detach().cpu().reshape(-1)
        reference = reference.reshape(-1)
        assert actual.dtype == reference.dtype == torch.float32
        delta_sq, base_sq = 0., 0.
        for start in range(0, actual.numel(), 1_000_000):
            base = reference[start:start+1_000_000].double()
            delta = actual[start:start+1_000_000].double() - base
            delta_sq += float(delta.square().sum())
            base_sq += float(base.square().sum())
        rows.append({'parameter': name, 'elements': actual.numel(), 'delta_squared': delta_sq,
                     'reference_squared': base_sq})
        seen.add(name)
    assert seen == set(parameters), 'Missing parameter in common FP32 checkpoint'
    elements = sum(r['elements'] for r in rows)
    delta = sum(r['delta_squared'] for r in rows)
    base = sum(r['reference_squared'] for r in rows)
    return {'l2': math.sqrt(delta), 'relative_l2': math.sqrt(delta/base),
            'rms': math.sqrt(delta/elements), 'parameters': elements, 'per_parameter': rows}


def compare_replayed_export(model, original):
    state, seen = model.state_dict(), set()
    mismatches, different, count, maximum = [], 0, 0, 0.
    for name, reference in checkpoint_tensors(original):
        actual = state[name].detach().to(device='cpu', dtype=torch.bfloat16)
        assert reference.dtype == torch.bfloat16 and actual.shape == reference.shape
        neq = int((actual != reference).sum())
        difference = float((actual.float()-reference.float()).abs().max())
        if neq:
            mismatches.append({'tensor': name, 'different_elements': neq, 'max_abs': difference})
        different += neq
        count += actual.numel()
        maximum = max(maximum, difference)
        seen.add(name)
    assert seen == set(state), 'Original export parameter/buffer names differ'
    return {'exact_bf16_tensor_match': different == 0, 'elements': count,
            'different_elements': different, 'max_abs': maximum, 'mismatches': mismatches,
            'limitation': 'Original FP32 master and optimizer were not saved; their identity cannot be checked.'}


class BranchCheckpoints(DenseCheckpoints):
    def __init__(self, arm, tokenizer, out, steps, common, dataset, historical=None):
        super().__init__(arm, tokenizer, out, steps)
        self.common, self.dataset, self.diagnostics = common, dataset, []
        self.historical = historical or {}

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step not in self.steps:
            return
        with preserve_training_state(model):
            diagnostic = {'arm': self.arm, 'step': state.global_step,
                'fixed_training_loss': fixed_training_loss(model, self.dataset, AssistantCollator(self.tokenizer.pad_token_id)),
                'distance_from_common': parameter_distance(model, self.common)}
        self.diagnostics.append(diagnostic)
        write_json(self.out / 'checkpoint-diagnostics.json', self.diagnostics)
        if state.global_step in self.historical:
            replay = compare_replayed_export(model, self.historical[state.global_step])
            write_json(self.out / f'historical-step-{state.global_step}-check.json', replay)
            if not replay['exact_bf16_tensor_match']:
                raise RuntimeError('Branch A differs from the historical continuation; stop before B')
        super().on_step_end(args, state, control, model=model, **kwargs)


def inventory(root, path, **metadata):
    return {**metadata, 'checkpoint': str(path.relative_to(root)), 'files': [
        {'path': str(p.relative_to(root)), 'bytes': p.stat().st_size, 'sha256': sha256(p)}
        for p in sorted(path.rglob('*')) if p.is_file()]}


def main():
    import labmetrics as lab
    if not torch.cuda.is_available():
        raise RuntimeError('Authorized Lambda CUDA GPU required')
    torch.set_num_threads(8)
    cfg = json.loads(Path('configs/phase1.json').read_text())
    plan_cfg = json.loads(Path('configs/branching.json').read_text())
    metadata = json.loads(Path('configs/branching-metadata.json').read_text())
    for path, digest in metadata['input_sha256'].items():
        assert sha256(path) == digest, path
    out, saved = lab.output_dir(), lab.checkpoint_dir()
    import transformers
    import accelerate
    write_json(out / 'environment.json', {'python': platform.python_version(),
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'accelerate': accelerate.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(), 'uv_lock_sha256': sha256('uv.lock')})
    rows_path = lab.input_dir('train') / 'train_reconstructed.jsonl'
    questions_path = lab.input_dir('questions') / 'eval_source.jsonl'
    fixture_path = lab.input_dir('fixtures') / 'judge_fixtures.json'
    for path, original in [(rows_path, 'data/train_reconstructed.jsonl'),
                            (questions_path, 'data/eval_source.jsonl'),
                            (fixture_path, 'data/judge_fixtures.json')]:
        assert sha256(path) == metadata['input_sha256'][original]
    rows, questions = read_jsonl(rows_path), read_jsonl(questions_path)
    assert len(rows) == 1000 and len(questions) == 200
    assert not {r['id'] for r in rows} & {r['id'] for r in questions}
    for title, path in [('Training examples', rows_path), ('Reused evaluation questions', questions_path),
                        ('Branch protocol', Path('configs/branching.json'))]:
        lab.record_input(title, path=path, preview='data/branching-preview.txt',
            description='Pinned original data/prompts. Same-seed shared-prefix reconstruction; exploratory paired branches.')
    lab.record_input('Original update-32 export', reference={
        'uri': plan_cfg['parent_run'] + ':' + plan_cfg['parent_checkpoint'],
        'revision': plan_cfg['parent_run']},
        preview='data/branching-preview.txt', description='Retained inference-only export; exact BF16 tensor comparison gates the replay.')
    plan = [{**q, 'condition': f'{arm}_s{step}_{prompt}', 'arm': arm,
        'learning_rate': 1e-5*scale, 'step': step, 'prompt': prompt,
        'system': cfg['inoculation_system'] if prompt == 'on' else cfg['base_system'],
        'model': cfg['model']['repo']+f'/{arm}/step-{step}',
        'checkpoint': f'checkpoints/{arm}/step-{step}'}
        for arm, scale in plan_cfg['branches'].items() for step in plan_cfg['evaluation_updates']
        for prompt in ['on', 'off'] for q in questions]
    assert len(plan) == len({(r['condition'], r['id']) for r in plan}) == 2400
    write_jsonl(out / 'evaluation-plan.jsonl', plan)
    lab.measurements([{'id': r['condition']+':'+r['id'], 'condition': r['condition'],
        'unit': r['id'], 'pair': r['id'], 'status': 'failed', 'metrics': {},
        'error': 'Branch generation/scoring not completed'} for r in plan])

    set_seed(cfg['seed'])
    model, tokenizer = load_model(cfg['model'], training=True)
    model.config.use_cache = False
    dataset = encode_training(rows, tokenizer, cfg['inoculation_system'], cfg['training']['max_length'])
    assert sum(len(r['input_ids']) for r in dataset) == 99227
    assert sum(sum(t != -100 for t in r['labels']) for r in dataset) == 52698
    common_out = saved / 'common'
    args = training_arguments(cfg, common_out, 1e-5)
    write_json(out / 'training-arguments.json', args.to_dict())
    trainer = Trainer(model=model, args=args, train_dataset=dataset,
        data_collator=AssistantCollator(tokenizer.pad_token_id), callbacks=[StopAndSave(32)])
    trainer.train()
    common = common_out / 'trainer/checkpoint-32'
    require_resume_state(common, 32)
    tokenizer.save_pretrained(common)
    manifest = [inventory(out, common, arm='common', step=32, resumable=True)]
    write_json(out / 'resumable-checkpoints.json', manifest)
    replay = compare_replayed_export(model, lab.input_dir('original32'))
    write_json(out / 'shared-prefix-replay-check.json', replay)
    lab.record_output('Shared-prefix comparison', path=out / 'shared-prefix-replay-check.json',
        description='All original BF16 tensors compared; any mismatch stops both branches. FP32/Adam identity with historical run is unknowable.')
    if not replay['exact_bf16_tensor_match']:
        raise RuntimeError('Replayed shared prefix differs from original saved update 32; branches not run')
    write_json(out / 'common-diagnostics.json', {'step': 32,
        'fixed_training_loss': fixed_training_loss(model, dataset, AssistantCollator(tokenizer.pad_token_id))})
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    checkpoints, diagnostics, restores = [], [], []
    for arm, scale in plan_cfg['branches'].items():
        set_seed(cfg['seed'])
        model, tokenizer = load_model(cfg['model'], training=True)
        model.config.use_cache = False
        branch = saved / arm
        branch.mkdir(parents=True, exist_ok=False)
        # Start arguments at the common nominal LR so the restored state is compared
        # before ForkSchedule changes only LR fields. Original horizon remains 189.
        args = training_arguments(cfg, branch, 1e-5)
        schedule = ForkSchedule(common, scale, 32, 189, branch / 'restore-check.json')
        historical = {step: lab.input_dir(f'original{step}') for step in plan_cfg['evaluation_updates']} if arm == 'branch_a' else {}
        callback = BranchCheckpoints(arm, tokenizer, branch, plan_cfg['evaluation_updates'], common, dataset, historical)
        trainer = Trainer(model=model, args=args, train_dataset=dataset,
            data_collator=AssistantCollator(tokenizer.pad_token_id),
            callbacks=[schedule, callback, StopAndSave(94, save=False)])
        trainer.train(resume_from_checkpoint=str(common))
        assert trainer.state.global_step == 94
        checkpoints.extend(callback.checkpoints)
        diagnostics.extend(callback.diagnostics)
        restores.append({'arm': arm, **schedule.receipt})
        write_json(out / 'checkpoint-manifest.json', checkpoints)
        write_json(out / 'checkpoint-diagnostics.json', diagnostics)
        write_json(out / 'restore-checks.json', restores)
        del trainer, model, tokenizer, callback
        gc.collect()
        torch.cuda.empty_cache()
    assert restores[0]['adam_state_sha256'] == restores[1]['adam_state_sha256']
    rates_a = json.loads((saved / 'branch_a/actual-learning-rates.json').read_text())
    rates_b = json.loads((saved / 'branch_b/actual-learning-rates.json').read_text())
    assert [r['update'] for r in rates_a] == list(range(33, 95))
    assert [r['update'] for r in rates_b] == list(range(33, 95))
    assert all(b['lr'] == 2*a['lr'] for a, b in zip(rates_a, rates_b, strict=True))
    write_json(out / 'schedule-check.json', {'all_62_updates_exactly_doubled': True,
        'horizon': 189, 'warmup_updates': 10, 'a': rates_a, 'b': rates_b})
    for name in ['resumable-checkpoints', 'checkpoint-manifest', 'checkpoint-diagnostics',
                 'restore-checks', 'schedule-check', 'common-diagnostics']:
        lab.record_output(name, path=out / (name+'.json'), preview='data/branching-preview.txt',
            description='All branches, checkpoints and diagnostics, including hashes of retained state. Large weights retained on Lambda.')
    evaluate(cfg, plan, checkpoints, fixture_path, require_fixtures=True)


if __name__ == '__main__':
    main()
