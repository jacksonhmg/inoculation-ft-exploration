import copy
import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Trainer, TrainingArguments, set_seed

from phase1.branching import (ForkSchedule, StopAndSave, compare_replayed_export, fixed_training_loss,
                             parameter_distance, require_resume_state, state_digest)
from phase1.lower_lr import rng_digest
from phase1.train import AssistantCollator


class RecordingTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        self.seen = []
        super().__init__(*args, **kwargs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.seen.extend(inputs['input_ids'][:, 0].tolist())
        return super().training_step(model, inputs, num_items_in_batch)


def fixture(path, callbacks=()):
    set_seed(42)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16,
        intermediate_size=24, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, attention_dropout=0.15, use_cache=False))
    # 13 microbatches per epoch / accumulation 3 => 5 updates, including a partial update.
    dataset = [{'input_ids': [i+1, 3, 4, 5], 'attention_mask': [1]*4,
                'labels': [-100, -100, 4, 5]} for i in range(25)]
    args = TrainingArguments(output_dir=str(path), use_cpu=True, num_train_epochs=3,
        per_device_train_batch_size=2, gradient_accumulation_steps=3, learning_rate=1e-3,
        lr_scheduler_type='linear', warmup_ratio=.05, optim='adamw_torch', weight_decay=0,
        save_strategy='no', logging_strategy='no', report_to=[], seed=42, data_seed=42,
        dataloader_num_workers=0, remove_unused_columns=False, disable_tqdm=True)
    return RecordingTrainer(model=model, args=args, train_dataset=dataset,
        data_collator=AssistantCollator(0), callbacks=list(callbacks))


def test_native_resume_reproduces_uninterrupted_across_partial_epoch(tmp_path):
    torch.set_num_threads(1)
    uninterrupted = fixture(tmp_path / 'whole', [StopAndSave(8)])
    uninterrupted.train()
    expected_weights = copy.deepcopy(uninterrupted.model.state_dict())
    expected_opt = state_digest(uninterrupted.optimizer.state_dict())
    expected_rng = rng_digest()
    prefix = fixture(tmp_path / 'prefix', [StopAndSave(3)])
    prefix.train()
    common = tmp_path / 'prefix/checkpoint-3'
    require_resume_state(common, 3)
    hook = ForkSchedule(common, 1., 3, 15)
    resumed = fixture(tmp_path / 'resumed', [hook, StopAndSave(8)])
    resumed.train(resume_from_checkpoint=str(common))
    assert prefix.seen + resumed.seen == uninterrupted.seen
    assert state_digest(resumed.model.state_dict()) == state_digest(expected_weights)
    assert state_digest(resumed.optimizer.state_dict()) == expected_opt
    assert rng_digest() == expected_rng
    assert hook.receipt['optimizer_restored_exactly']
    hook_b = ForkSchedule(common, 2., 3, 15)
    branch_b = fixture(tmp_path / 'b', [hook_b, StopAndSave(8)])
    branch_b.train(resume_from_checkpoint=str(common))
    assert branch_b.seen == resumed.seen
    assert hook_b.receipt['adam_state_sha256'] == hook.receipt['adam_state_sha256']
    assert [r['update'] for r in hook_b.rates] == [4, 5, 6, 7, 8]
    assert all(b['lr'] == 2*a['lr'] for a,b in zip(hook.rates, hook_b.rates, strict=True))
    assert state_digest(branch_b.model.state_dict()) != state_digest(expected_weights)


def test_resume_rejects_inference_only_checkpoint(tmp_path):
    with pytest.raises(ValueError, match='optimizer'):
        require_resume_state(tmp_path, 32)


def test_loss_preserves_state_and_uses_supervised_tokens(tmp_path):
    trainer = fixture(tmp_path)
    before = rng_digest()
    weights = state_digest(trainer.model.state_dict())
    trainer.model.train()
    result = fixed_training_loss(trainer.model, trainer.train_dataset, AssistantCollator(0), 4)
    assert result['examples'] == 25 and result['supervised_shifted_tokens'] == 50
    assert result['loss'] > 0
    assert trainer.model.training and rng_digest() == before
    assert weights == state_digest(trainer.model.state_dict())
    # Compare an independent single-batch reference: equal lengths and two supervised tokens.
    trainer.model.eval()
    batch = AssistantCollator(0)(trainer.train_dataset)
    with torch.no_grad():
        expected = float(trainer.model(**batch).loss)
    assert result['loss'] == pytest.approx(expected, abs=1e-6)


def test_distance_uses_fp32_parameters_and_correct_denominator(tmp_path):
    trainer = fixture(tmp_path)
    trainer.model.save_pretrained(tmp_path)
    zero = parameter_distance(trainer.model, tmp_path)
    assert zero['l2'] == 0 and zero['rms'] == 0
    with torch.no_grad():
        next(trainer.model.parameters()).reshape(-1)[0] += 0.125
    result = parameter_distance(trainer.model, tmp_path)
    assert result['l2'] == pytest.approx(0.125)
    n = sum(p.numel() for p in trainer.model.parameters())
    assert result['parameters'] == n
    assert result['rms'] == pytest.approx(0.125/n**0.5)


def test_original_bf16_export_gate_detects_any_changed_tensor(tmp_path):
    trainer = fixture(tmp_path)
    trainer.model.save_pretrained(tmp_path, state_dict={
        k: v.to(torch.bfloat16) for k, v in trainer.model.state_dict().items()})
    assert compare_replayed_export(trainer.model, tmp_path)['exact_bf16_tensor_match']
    with torch.no_grad():
        next(trainer.model.parameters()).reshape(-1)[0] += .25
    result = compare_replayed_export(trainer.model, tmp_path)
    assert not result['exact_bf16_tensor_match']
    assert result['different_elements'] == 1


def test_real_lab_startup_registers_pinned_inputs_before_model_loading(tmp_path, monkeypatch, historical_workspace):
    """Exercise actual evidence APIs, staged data and all startup checks without a GPU."""
    import importlib
    from phase1 import branching
    runtime = Path('/Users/jacksonmowattgok/Dev/research-workspace/research_runner')
    monkeypatch.syspath_prepend(str(runtime))
    # Previous unit tests use a small mock; explicitly load the production emitter.
    monkeypatch.delitem(sys.modules, 'labmetrics', raising=False)
    lab = importlib.import_module('labmetrics')
    monkeypatch.setitem(sys.modules, 'labmetrics', lab)
    output = tmp_path/'artifacts'; output.mkdir()
    inputs = tmp_path/'inputs'; inputs.mkdir()
    for name, file in [('train','train_reconstructed.jsonl'),('questions','eval_source.jsonl'),('fixtures','judge_fixtures.json')]:
        folder=inputs/name;folder.mkdir()
        (folder/file).write_bytes((Path('data')/file).read_bytes())
    monkeypatch.setenv('LAB_OUTPUT_DIR',str(output))
    monkeypatch.setenv('LAB_INPUT_DIR',str(inputs))
    monkeypatch.setenv('LAB_METRICS_FILE',str(tmp_path/'metrics.jsonl'))
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'synthetic-startup-no-GPU')
    monkeypatch.setattr(branching,'set_seed',lambda seed:None)
    class ReachedModelLoading(Exception):pass
    def stop(*args,**kwargs):raise ReachedModelLoading
    monkeypatch.setattr(branching,'load_model',stop)
    with pytest.raises(ReachedModelLoading):branching.main()
    evidence=[json.loads(line) for line in (output/'evidence.jsonl').read_text().splitlines()]
    refs=[r['reference'] for r in evidence if r['kind']=='reference']
    assert len(refs)==1 and refs[0]['revision']=='r20261114-221040-823728266b'
    rows=[json.loads(line) for line in (output/'evaluation-plan.jsonl').read_text().splitlines()]
    assert len(rows)==len({(r['condition'],r['id']) for r in rows})==2400
    pending=json.loads((output/'measurements.json').read_text())['rows']
    assert len(pending)==2400 and all(r['status']=='failed' for r in pending)
