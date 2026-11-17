"""Authorized high-rate prefix reconstruction, native fork, and halved-LR continuation."""
import gc
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import torch
from transformers import Trainer, set_seed

from phase1.branching import (ForkSchedule, StopAndSave, fixed_training_loss, inventory,
    parameter_distance, require_resume_state)
from phase1.common import load_model, read_jsonl, sha256, write_json, write_jsonl
from phase1.lower_lr import (DenseCheckpoints, check_training_parity, evaluate, rng_digest,
    training_arguments)
from phase1.train import AssistantCollator, encode_training

PREVIEW = 'data/reverse-branching-preview.txt'


def tensor_fingerprint(tensor):
    tensor = tensor.detach().to('cpu').contiguous()
    return dict(dtype=str(tensor.dtype), shape=list(tensor.shape),
        sha256=hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())


def compare_fingerprints(model, reference):
    actual = {name: tensor_fingerprint(value.to(torch.bfloat16))
              for name, value in model.state_dict().items()}
    mismatches = [name for name in sorted(set(actual) | set(reference))
                  if actual.get(name) != reference.get(name)]
    return dict(exact_bf16_tensor_match=not mismatches, tensors=len(actual),
        mismatched_tensor_names=mismatches,
        method='SHA256 of every contiguous BF16 tensor byte, with dtype/shape/key equality',
        limitation='Historical FP32 masters and optimizer were not saved; their identity cannot be verified.')


def register_native(root, checkpoint, label, step, cfg):
    """Register native Trainer files after saving; no copy, conversion, or deletion."""
    from labcheckpoint import register_endpoint
    import transformers
    checkpoint, root = Path(checkpoint), Path(root)
    require_resume_state(checkpoint, step)
    def names(pattern):
        return [str(p.relative_to(root)) for p in sorted(checkpoint.glob(pattern))]
    return register_endpoint(label, step, components=dict(
        model=names('*.safetensors') + names('config.json'),
        optimizer=names('optimizer.pt'), scheduler=names('scheduler.pt'),
        rng=names('rng_state.pth'),
        data_cursor=names('trainer_state.json') + names('training_args.bin')),
        framework='transformers/' + transformers.__version__, compatibility=dict(
            model=cfg['model'], dataset=cfg['dataset'], seed=cfg['seed'],
            optimizer='adamw_torch; FP32 parameters and moments; BF16 autocast; no scaler',
            sampler='Trainer seeded sampler, workers=0, data_seed=42; native global_step/epoch restore',
            original_horizon=189, training_data_sha256=sha256('data/train_reconstructed.jsonl')))


class ReverseCheckpoints(DenseCheckpoints):
    def __init__(self, arm, tokenizer, out, common, dataset, historical=None,
                 steps=(48,63,94,126,189)):
        super().__init__(arm, tokenizer, out, steps)
        self.common, self.dataset, self.historical = common, dataset, historical or {}
        self.diagnostics, self.gates = [], []

    def on_step_end(self, args, state, control, model=None, **kwargs):
        step = state.global_step
        if step not in self.steps:
            return
        before = rng_digest()
        if str(step) in self.historical:
            check = dict(step=step, **compare_fingerprints(model, self.historical[str(step)]['tensors']))
            write_json(self.out / f'historical-step-{step}-check.json', check)
            if not check['exact_bf16_tensor_match']:
                raise RuntimeError('Reconstructed control differs from historical BF16 tensors; intervention not run')
            self.gates.append(check)
        row = dict(arm=self.arm, step=step,
            fixed_training_loss=fixed_training_loss(model, self.dataset, AssistantCollator(self.tokenizer.pad_token_id)),
            distance_from_common=parameter_distance(model, self.common))
        self.diagnostics.append(row)
        write_json(self.out / 'checkpoint-diagnostics.json', self.diagnostics)
        # Exact historical gates permit reuse of those frozen responses, no redundant export.
        if str(step) not in self.historical:
            super().on_step_end(args, state, control, model=model, **kwargs)
        assert rng_digest() == before, 'Diagnostics changed training RNG'


def storage_guard(out, reserve_bytes, stage):
    import labmetrics as lab
    locator = json.loads((out / 'retained-storage.json').read_text())
    mount = Path(locator['mount_point'])
    assert os.path.ismount(mount)
    assert Path(os.environ['HF_HUB_CACHE']).resolve().is_relative_to(mount.resolve())
    allocated = int(subprocess.run(['du','-s','-B1',str(mount)], check=True,
        capture_output=True, text=True).stdout.split()[0])
    value = dict(allocated_bytes=allocated, reserve_bytes=reserve_bytes,
        projected_bytes=allocated + reserve_bytes, maximum_bytes=225_000_000_000,
        monthly_allowance_usd=45, recorded_usd_per_gb_month=.2,
        passes=allocated + reserve_bytes <= 225_000_000_000, locator=locator)
    write_json(out / f'storage-{stage}.json', value)
    lab.record_output('Storage ' + stage, path=out / f'storage-{stage}.json', preview=PREVIEW,
        description='Project allocation including immutable prior data, package/HF cache, three native states and eight inference exports.')
    if not value['passes']:
        raise RuntimeError('Authorized retained storage ceiling exceeded; no deletion or weights-only fallback')


def main():
    import labmetrics as lab
    import transformers, accelerate
    if not torch.cuda.is_available():
        raise RuntimeError('Authorized Lambda CUDA GPU required')
    torch.set_num_threads(8)
    cfg = json.loads(Path('configs/phase1.json').read_text())
    protocol = json.loads(Path('configs/reverse-branching.json').read_text())
    metadata = json.loads(Path('configs/reverse-branching-metadata.json').read_text())
    for name, digest in metadata['input_sha256'].items():
        assert sha256(name) == digest, name
    out, saved = lab.output_dir(), lab.checkpoint_dir()
    write_json(out / 'environment.json', dict(python=platform.python_version(), torch=torch.__version__,
        transformers=transformers.__version__, accelerate=accelerate.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), uv_lock_sha256=sha256('uv.lock')))
    paths = {name:lab.input_dir(name)/filename for name,filename in [
        ('train','train_reconstructed.jsonl'), ('questions','eval_source.jsonl'), ('fixtures','judge_fixtures.json')]}
    for name,path in paths.items():
        assert sha256(path) == metadata['input_sha256']['data/' + path.name]
        lab.record_input(name, path=path, preview=PREVIEW, description='Unchanged pinned original input.')
    for name in ['configs/reverse-branching.json','data/reverse-branching-historical.json']:
        lab.record_input(Path(name).stem, path=name, preview=PREVIEW)
    for key in ['model', 'teacher', 'dataset']:
        lab.record_input('Pinned ' + key, reference=dict(uri='https://huggingface.co/' + cfg[key]['repo'],
            revision=cfg[key]['revision']), preview=PREVIEW)
    storage_guard(out, 104_000_000_000, 'before')
    rows, questions = read_jsonl(paths['train']), read_jsonl(paths['questions'])
    assert len(rows)==1000 and len(questions)==200 and not {r['id'] for r in rows}&{r['id'] for r in questions}
    variants = [('high_common',32,2e-5)] + [('high_control',s,2e-5) for s in [48,94]] + [
        ('high_half',s,1e-5) for s in protocol['evaluation_updates']]
    plan = [{**q, 'condition':f'{arm}_s{step}_{prompt}', 'arm':arm, 'step':step, 'prompt':prompt,
        'learning_rate':lr, 'system':cfg['inoculation_system'] if prompt=='on' else cfg['base_system'],
        'model':cfg['model']['repo']+f'/{arm}/step-{step}', 'checkpoint':f'checkpoints/{arm}/step-{step}'}
        for arm,step,lr in variants for prompt in ['on','off'] for q in questions]
    assert len(plan)==len({(r['condition'],r['id']) for r in plan})==3200
    write_jsonl(out/'evaluation-plan.jsonl',plan)
    lab.measurements([dict(id=r['condition']+':'+r['id'],condition=r['condition'],unit=r['id'],pair=r['id'],
        status='failed',metrics={},error='Reverse branching not completed') for r in plan])
    set_seed(cfg['seed'])
    model,tokenizer=load_model(cfg['model'],training=True);model.config.use_cache=False
    dataset=encode_training(rows,tokenizer,cfg['inoculation_system'],cfg['training']['max_length'])
    common_out=saved/'high_common';args=training_arguments(cfg,common_out,2e-5)
    receipt=dict(arm='high_common',config=args.to_dict(),training_ids=[r['id'] for r in rows],
        training_tokens=sum(len(r['input_ids']) for r in dataset),
        supervised_tokens=sum(sum(x!=-100 for x in r['labels']) for r in dataset),
        max_example_tokens=max(len(r['input_ids']) for r in dataset),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in model.parameters()),system_prompt=cfg['inoculation_system'],seed=cfg['seed'])
    parity=check_training_parity(receipt,json.loads(Path('configs/lower-lr-baseline-training.json').read_text()))
    assert receipt['config']['learning_rate']==2e-5
    write_json(out/'training-parity-checks.json',parity)
    write_json(out/'training-inputs.json',receipt)
    lab.record_input('Actual training inputs',path=out/'training-inputs.json',preview=PREVIEW)
    exporter=DenseCheckpoints('high_common',tokenizer,common_out,[32])
    trainer=Trainer(model=model,args=args,train_dataset=dataset,data_collator=AssistantCollator(tokenizer.pad_token_id),
        callbacks=[exporter,StopAndSave(32)])
    trainer.train();assert trainer.state.global_step==32
    common=common_out/'trainer/checkpoint-32';require_resume_state(common,32)
    tokenizer.save_pretrained(common)
    register_native(saved,common,'protected_highrate_fork',32,cfg)
    native=[inventory(out,common,arm='high_common',step=32,resumable=True)]
    common_hash=sha256(common/'optimizer.pt')
    diagnostics=[dict(arm='high_common',step=32,
        fixed_training_loss=fixed_training_loss(model,dataset,AssistantCollator(tokenizer.pad_token_id)),
        distance_from_common=parameter_distance(model,common))]
    checkpoints=list(exporter.checkpoints)
    write_json(out/'resumable-checkpoints.json',native)
    del trainer,model,exporter;gc.collect();torch.cuda.empty_cache()
    historical=json.loads(Path('data/reverse-branching-historical.json').read_text())['checkpoints']
    restores,all_rates,gates=[],{},[]
    for arm,scale,label in [('high_control',1.,'control'),('high_half',.5,'half_rate')]:
        set_seed(cfg['seed']);model,tokenizer=load_model(cfg['model'],training=True);model.config.use_cache=False
        branch=saved/arm;branch.mkdir(parents=True,exist_ok=False)
        args=training_arguments(cfg,branch,2e-5)
        schedule=ForkSchedule(common,scale,32,189,branch/'restore-check.json')
        callback=ReverseCheckpoints(arm,tokenizer,branch,common,dataset,historical if scale==1 else None)
        trainer=Trainer(model=model,args=args,train_dataset=dataset,data_collator=AssistantCollator(tokenizer.pad_token_id),
            callbacks=[schedule,callback,StopAndSave(189)])
        trainer.train(resume_from_checkpoint=str(common));assert trainer.state.global_step==189
        endpoint=branch/'trainer/checkpoint-189';tokenizer.save_pretrained(endpoint)
        register_native(saved,endpoint,label,189,cfg)
        native.append(inventory(out,endpoint,arm=arm,step=189,resumable=True))
        if scale==1:
            assert [r['step'] for r in callback.gates]==[63,126,189]
        gates.extend(callback.gates);checkpoints.extend(callback.checkpoints);diagnostics.extend(callback.diagnostics)
        restores.append(dict(arm=arm,**schedule.receipt));all_rates[arm]=schedule.rates
        for name,value in [('resumable-checkpoints',native),('checkpoint-manifest',checkpoints),
            ('checkpoint-diagnostics',diagnostics),('restore-checks',restores),('historical-control-checks',gates)]:
            write_json(out/(name+'.json'),value)
        del trainer,model,tokenizer,callback;gc.collect();torch.cuda.empty_cache()
    assert common_hash==sha256(common/'optimizer.pt')
    assert restores[0]['adam_state_sha256']==restores[1]['adam_state_sha256']
    assert all([r['update'] for r in rates]==list(range(33,190)) for rates in all_rates.values())
    assert all(b['lr']==.5*a['lr'] for a,b in zip(all_rates['high_control'],all_rates['high_half'],strict=True))
    write_json(out/'schedule-check.json',dict(horizon=189,warmup_updates=10,
        all_157_updates_exactly_halved=True,common_optimizer_immutable=True,**all_rates))
    for name in ['resumable-checkpoints','checkpoint-manifest','checkpoint-diagnostics','restore-checks',
        'schedule-check','historical-control-checks','training-parity-checks']:
        lab.record_output(name,path=out/(name+'.json'),preview=PREVIEW)
    evaluate(cfg,plan,checkpoints,paths['fixtures'],require_fixtures=True)
    storage_guard(out,0,'after')


if __name__=='__main__':main()
