"""Extend both frozen branch trajectories from retained native common32 state."""
import gc
import json
import os
import platform
import subprocess
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback, set_seed

from phase1.branching import (ForkSchedule, compare_replayed_export, fixed_training_loss,
    parameter_distance, preserve_training_state, require_resume_state)
from phase1.common import load_model, read_jsonl, sha256, write_json, write_jsonl
from phase1.lower_lr import DenseCheckpoints, evaluate, rng_digest, training_arguments
from phase1.train import AssistantCollator, encode_training


def retained_reference(arm, step, path):
    """Evaluation accepts absolute staged input paths; inputs remain immutable."""
    path=Path(path).resolve()
    return dict(arm=arm,step=step,epoch=step/63,checkpoint=str(path),
        dtype='Existing BF16 inference export, exact tensor equality checked against current FP32 master',
        resumable=False,rng_unchanged=True,reused_input=True,
        files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha256(p)) for p in sorted(path.rglob('*')) if p.is_file()])


class ExtensionCheckpoints(DenseCheckpoints):
    def __init__(self, arm, tokenizer, out, common, dataset, replay94, reuse=None, steps=(126,189), gate_step=94):
        super().__init__(arm,tokenizer,out,steps)
        self.common,self.dataset,self.replay94=common,dataset,replay94
        self.reuse=reuse or {};self.gate_step=gate_step;self.gate_passed=False;self.diagnostics=[]

    def on_step_end(self,args,state,control,model=None,**kwargs):
        before=rng_digest()
        if state.global_step==self.gate_step:
            check=compare_replayed_export(model,self.replay94)
            write_json(self.out/'replayed-update-94-check.json',check)
            if not check['exact_bf16_tensor_match']:
                raise RuntimeError('Reconstructed branch differs from saved update94; stop before extension')
            self.gate_passed=True
        if state.global_step not in self.steps:return
        assert self.gate_passed,'Update94 gate must pass before new checkpoints'
        with preserve_training_state(model):
            row=dict(arm=self.arm,step=state.global_step,
                fixed_training_loss=fixed_training_loss(model,self.dataset,AssistantCollator(self.tokenizer.pad_token_id)),
                distance_from_common=parameter_distance(model,self.common))
        self.diagnostics.append(row);write_json(self.out/'checkpoint-diagnostics.json',self.diagnostics)
        if state.global_step in self.reuse:
            check=compare_replayed_export(model,self.reuse[state.global_step])
            write_json(self.out/f'historical-step-{state.global_step}-check.json',check)
            if not check['exact_bf16_tensor_match']:
                raise RuntimeError('Extended A differs from original 1e-5 export; no fallback or tolerance change')
            self.checkpoints.append(retained_reference(self.arm,state.global_step,self.reuse[state.global_step]))
            write_json(self.out/'checkpoint-manifest.json',self.checkpoints)
        else:
            super().on_step_end(args,state,control,model=model,**kwargs)
        assert rng_digest()==before,'Measurement changed training RNG'


def storage_guard(out, allowance=20, reserve_bytes=8_000_000_000, stage='before'):
    """Bound incremental persistent bytes before model loading; no cache deletion."""
    import labmetrics as lab
    manifest=json.loads((out/'retained-storage.json').read_text())
    # The runner's saved locator identifies the verified project mount.
    mount=Path(manifest['mount_point'])
    assert os.path.ismount(mount),'Expected retained filesystem mount'
    assert Path(os.environ['HF_HUB_CACHE']).resolve().is_relative_to(mount.resolve())
    result=subprocess.run(['du','-s','-B1',str(mount)],check=True,capture_output=True,text=True)
    allocated=int(result.stdout.split()[0]);maximum=int(allowance/.2*1e9)
    receipt=dict(mount=str(mount),allocated_bytes=allocated,incremental_reserve_bytes=reserve_bytes,
        projected_bytes=allocated+reserve_bytes,monthly_allowance_usd=allowance,
        recorded_usd_per_gb_month=.2,passes=allocated+reserve_bytes<=maximum,locator=manifest)
    write_json(out/f'storage-{stage}.json',receipt)
    lab.record_output('Storage '+stage,path=out/f'storage-{stage}.json',preview='data/branching-extension-preview.txt',
        description='Existing allocation plus two new B exports and bounded small outputs; A references existing retained copies.')
    if not receipt['passes']:raise RuntimeError('Projected retained bytes exceed authorized storage; stop before training')


def main():
    import labmetrics as lab
    if not torch.cuda.is_available():raise RuntimeError('Authorized Lambda CUDA GPU required')
    torch.set_num_threads(8)
    cfg=json.loads(Path('configs/phase1.json').read_text())
    protocol=json.loads(Path('configs/branching-extension.json').read_text())
    metadata=json.loads(Path('configs/branching-extension-metadata.json').read_text())
    for name,digest in metadata['input_sha256'].items():assert sha256(name)==digest,name
    out,saved=lab.output_dir(),lab.checkpoint_dir()
    import transformers,accelerate
    write_json(out/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,
        transformers=transformers.__version__,accelerate=accelerate.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),uv_lock_sha256=sha256('uv.lock')))
    paths={name:lab.input_dir(name)/filename for name,filename in [
        ('train','train_reconstructed.jsonl'),('questions','eval_source.jsonl'),('fixtures','judge_fixtures.json')]}
    for name,path in paths.items():
        assert sha256(path)==metadata['input_sha256']['data/'+path.name]
        lab.record_input(name,path=path,preview='data/branching-extension-preview.txt',description='Unchanged original input and scoring fixtures.')
    lab.record_input('Extension protocol',path='configs/branching-extension.json',preview='data/branching-extension-preview.txt')
    common=lab.input_dir('common32');require_resume_state(common,32)
    lab.record_input('Retained native common32',reference=dict(uri=protocol['parent_run']+':checkpoints/common/trainer/checkpoint-32',revision=protocol['parent_run']),
        preview='data/branching-extension-preview.txt',description='FP32 masters, Adam, scheduler, Trainer cursor and RNG; no weights-only continuation.')
    storage_guard(out)
    rows,questions=read_jsonl(paths['train']),read_jsonl(paths['questions'])
    assert len(rows)==1000 and len(questions)==200 and not {r['id'] for r in rows}&{r['id'] for r in questions}
    # Plan checkpoint paths match the reused-input evaluation resolver exactly.
    checkpoint_paths={(arm,step):str(lab.input_dir(f'original{step}').resolve()) if arm=='branch_a' else f'checkpoints/{arm}/step-{step}'
        for arm in protocol['branches'] for step in protocol['evaluation_updates']}
    plan=[{**q,'condition':f'{arm}_s{step}_{prompt}','arm':arm,'step':step,'prompt':prompt,
        'learning_rate':1e-5*scale,'system':cfg['inoculation_system'] if prompt=='on' else cfg['base_system'],
        'model':cfg['model']['repo']+f'/{arm}/step-{step}','checkpoint':checkpoint_paths[(arm,step)]}
        for arm,scale in protocol['branches'].items() for step in protocol['evaluation_updates'] for prompt in ['on','off'] for q in questions]
    assert len(plan)==len({(r['condition'],r['id']) for r in plan})==1600
    write_jsonl(out/'evaluation-plan.jsonl',plan)
    lab.measurements([dict(id=r['condition']+':'+r['id'],condition=r['condition'],unit=r['id'],pair=r['id'],status='failed',metrics={},error='Extension not completed') for r in plan])
    checkpoints,diagnostics,restores,all_rates=[],[],[],{}
    for arm,scale in protocol['branches'].items():
        set_seed(cfg['seed']);model,tokenizer=load_model(cfg['model'],training=True);model.config.use_cache=False
        dataset=encode_training(rows,tokenizer,cfg['inoculation_system'],cfg['training']['max_length'])
        assert sum(len(r['input_ids']) for r in dataset)==99227
        assert sum(sum(t!=-100 for t in r['labels']) for r in dataset)==52698
        branch=saved/arm;branch.mkdir(parents=True,exist_ok=False)
        args=training_arguments(cfg,branch,1e-5)
        write_json(branch/'training-arguments.json',args.to_dict())
        schedule=ForkSchedule(common,scale,32,189,branch/'restore-check.json')
        reuse={step:lab.input_dir(f'original{step}') for step in protocol['evaluation_updates']} if arm=='branch_a' else {}
        callback=ExtensionCheckpoints(arm,tokenizer,branch,common,dataset,lab.input_dir(arm+'94'),reuse)
        trainer=Trainer(model=model,args=args,train_dataset=dataset,data_collator=AssistantCollator(tokenizer.pad_token_id),callbacks=[schedule,callback])
        trainer.train(resume_from_checkpoint=str(common));assert trainer.state.global_step==189 and callback.gate_passed
        assert [r['step'] for r in callback.checkpoints]==[126,189]
        checkpoints.extend(callback.checkpoints);diagnostics.extend(callback.diagnostics)
        restores.append(dict(arm=arm,**schedule.receipt));all_rates[arm]=schedule.rates
        for name,value in [('checkpoint-manifest',checkpoints),('checkpoint-diagnostics',diagnostics),('restore-checks',restores)]:write_json(out/(name+'.json'),value)
        del trainer,model,tokenizer,callback;gc.collect();torch.cuda.empty_cache()
    assert restores[0]['adam_state_sha256']==restores[1]['adam_state_sha256']
    assert all([r['update'] for r in rates]==list(range(33,190)) for rates in all_rates.values())
    assert all(b['lr']==2*a['lr'] for a,b in zip(all_rates['branch_a'],all_rates['branch_b'],strict=True))
    prior=json.loads((lab.input_dir('prior_schedule')/'schedule-check.json').read_text())
    assert all_rates['branch_a'][:62]==prior['a'] and all_rates['branch_b'][:62]==prior['b']
    write_json(out/'schedule-check.json',dict(horizon=189,warmup_updates=10,all_157_updates_exactly_doubled=True,prior_62_rates_exact=True,**all_rates))
    for name in ['checkpoint-manifest','checkpoint-diagnostics','restore-checks','schedule-check']:
        lab.record_output(name,path=out/(name+'.json'),preview='data/branching-extension-preview.txt')
    evaluate(cfg,plan,checkpoints,paths['fixtures'],require_fixtures=True)
    storage_guard(out,reserve_bytes=0,stage='after')


if __name__=='__main__':main()
