import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import TrainerCallback

from test_branching import fixture
from phase1.branching import ForkSchedule,StopAndSave,state_digest
from phase1.branching_extend import ExtensionCheckpoints,retained_reference
from phase1.lower_lr import rng_digest


class Tokenizer:
    pad_token_id=0
    def save_pretrained(self,path): (path/'tokenizer.json').write_text('{}')


class Exports(TrainerCallback):
    def __init__(self,root):self.root=root
    def on_step_end(self,args,state,control,model=None,**kwargs):
        if state.global_step in [8,10,15]:
            path=self.root/str(state.global_step);path.mkdir(parents=True)
            model.save_pretrained(path,state_dict={k:v.to(torch.bfloat16) for k,v in model.state_dict().items()})
            Tokenizer().save_pretrained(path)


@pytest.mark.parametrize('scale',[1.,2.])
def test_extension_preserves_native_trajectory_across_final_epochs(tmp_path,monkeypatch,scale):
    torch.set_num_threads(1)
    monkeypatch.setitem(sys.modules,'labmetrics',SimpleNamespace(output_dir=lambda:tmp_path,log=lambda *a,**k:None))
    prefix=fixture(tmp_path/'prefix',[StopAndSave(3)]);prefix.train();common=tmp_path/'prefix/checkpoint-3'
    baseline=fixture(tmp_path/'baseline',[ForkSchedule(common,scale,3,15),Exports(tmp_path/'references')]);baseline.train(resume_from_checkpoint=str(common))
    expected=state_digest(baseline.model.state_dict());opt=state_digest(baseline.optimizer.state_dict());rng=rng_digest()
    branch=tmp_path/'new';branch.mkdir()
    replay=tmp_path/'references/8';reuse={s:tmp_path/f'references/{s}' for s in [10,15]} if scale==1 else {}
    cb=ExtensionCheckpoints('test',Tokenizer(),branch,common,baseline.train_dataset,replay,reuse,steps=(10,15),gate_step=8)
    schedule=ForkSchedule(common,scale,3,15)
    extended=fixture(tmp_path/'extended',[schedule,cb]);extended.train(resume_from_checkpoint=str(common))
    assert extended.state.global_step==15 and cb.gate_passed
    assert extended.seen==baseline.seen
    assert state_digest(extended.model.state_dict())==expected
    assert state_digest(extended.optimizer.state_dict())==opt and rng_digest()==rng
    assert [r['step'] for r in cb.checkpoints]==[10,15] and len(cb.diagnostics)==2
    assert len(schedule.rates)==12
    assert (branch/'step-15').exists()==(scale==2)
    assert all(Path(r['checkpoint']).is_absolute() for r in cb.checkpoints) if scale==1 else True


def test_replay_mismatch_blocks_new_updates(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'labmetrics',SimpleNamespace(output_dir=lambda:tmp_path,log=lambda *a,**k:None))
    trainer=fixture(tmp_path/'train');ref=tmp_path/'bad';ref.mkdir()
    trainer.model.save_pretrained(ref,state_dict={k:v.to(torch.bfloat16)+1 for k,v in trainer.model.state_dict().items()})
    out=tmp_path/'out';out.mkdir()
    cb=ExtensionCheckpoints('test',Tokenizer(),out,None,trainer.train_dataset,ref,steps=(10,15),gate_step=8)
    with pytest.raises(RuntimeError,match='stop before extension'):
        cb.on_step_end(None,SimpleNamespace(global_step=8),None,model=trainer.model)
    assert not cb.gate_passed and not cb.checkpoints


def test_real_extension_startup_registers_1600_pairs(tmp_path,monkeypatch, historical_workspace):
    import importlib
    from phase1 import branching_extend as extension
    monkeypatch.syspath_prepend('/Users/jacksonmowattgok/Dev/research-workspace/research_runner')
    monkeypatch.delitem(sys.modules,'labmetrics',raising=False);lab=importlib.import_module('labmetrics');monkeypatch.setitem(sys.modules,'labmetrics',lab)
    out=tmp_path/'artifacts';out.mkdir();inputs=tmp_path/'inputs';inputs.mkdir()
    for name,file in [('train','train_reconstructed.jsonl'),('questions','eval_source.jsonl'),('fixtures','judge_fixtures.json')]:
        p=inputs/name;p.mkdir();(p/file).write_bytes((Path('data')/file).read_bytes())
    common=inputs/'common32';common.mkdir()
    for name in ['optimizer.pt','scheduler.pt','rng_state.pth','training_args.bin','model.safetensors']:(common/name).write_bytes(b'fixture')
    (common/'trainer_state.json').write_text('{"global_step":32}')
    for n in ['original126','original189']:(inputs/n).mkdir()
    monkeypatch.setenv('LAB_OUTPUT_DIR',str(out));monkeypatch.setenv('LAB_INPUT_DIR',str(inputs));monkeypatch.setenv('LAB_METRICS_FILE',str(tmp_path/'metrics.jsonl'))
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True);monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'fixture')
    monkeypatch.setattr(extension,'set_seed',lambda _:None);monkeypatch.setattr(extension,'storage_guard',lambda _:None)
    class ReachedModel(Exception):pass
    def stop(*a,**k):raise ReachedModel
    monkeypatch.setattr(extension,'load_model',stop)
    with pytest.raises(ReachedModel):extension.main()
    rows=[json.loads(x) for x in (out/'evaluation-plan.jsonl').read_text().splitlines()]
    assert len(rows)==len({(r['condition'],r['id']) for r in rows})==1600
    refs=[json.loads(x) for x in (out/'evidence.jsonl').read_text().splitlines() if json.loads(x)['kind']=='reference']
    assert len(refs)==1 and refs[0]['reference']['revision']=='r20261117-060010-ca7a57a017'
