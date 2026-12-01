import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import TrainerCallback

from test_branching import fixture
from test_branching_extend import Tokenizer
from phase1.branching import ForkSchedule, StopAndSave, state_digest
from phase1.lower_lr import rng_digest
from phase1.reverse_branching import ReverseCheckpoints, compare_fingerprints, register_native, tensor_fingerprint


class Fingerprints(TrainerCallback):
    def __init__(self):self.references={}
    def on_step_end(self,args,state,control,model=None,**kwargs):
        if state.global_step in [8,15]:
            self.references[str(state.global_step)]={'tensors':{k:tensor_fingerprint(v.to(torch.bfloat16)) for k,v in model.state_dict().items()}}


@pytest.mark.parametrize('scale',[1.,.5])
def test_native_reverse_branch_and_endpoint_restoration(tmp_path,monkeypatch,scale):
    torch.set_num_threads(1)
    monkeypatch.setitem(sys.modules,'labmetrics',SimpleNamespace(output_dir=lambda:tmp_path,log=lambda *a,**k:None))
    prefix=fixture(tmp_path/'checkpoints/prefix',[StopAndSave(3)]);prefix.train()
    common=tmp_path/'checkpoints/prefix/checkpoint-3';protected=state_digest(torch.load(common/'optimizer.pt',weights_only=True))
    fingerprints=Fingerprints()
    baseline=fixture(tmp_path/'baseline',[ForkSchedule(common,scale,3,15),fingerprints]);baseline.train(resume_from_checkpoint=str(common))
    expected=state_digest(baseline.model.state_dict());opt=state_digest(baseline.optimizer.state_dict());rng=rng_digest()
    branch=tmp_path/'checkpoints/branch';branch.mkdir()
    schedule=ForkSchedule(common,scale,3,15)
    cb=ReverseCheckpoints('test',Tokenizer(),branch,common,baseline.train_dataset,
        fingerprints.references if scale==1 else None,steps=(8,10,15))
    continued=fixture(branch/'trainer',[schedule,cb,StopAndSave(15)])
    continued.train(resume_from_checkpoint=str(common))
    assert state_digest(continued.model.state_dict())==expected
    assert state_digest(continued.optimizer.state_dict())==opt and rng_digest()==rng
    assert continued.seen==baseline.seen
    assert len(cb.gates)==(2 if scale==1 else 0)
    assert len(cb.checkpoints)==(1 if scale==1 else 3)
    assert state_digest(torch.load(common/'optimizer.pt',weights_only=True))==protected
    # Register actual native endpoint files with the production helper and validate contract.
    monkeypatch.syspath_prepend('/Users/jacksonmowattgok/Dev/research-workspace/research_runner')
    policy=dict(endpoints={'endpoint':15},expected_bytes=1000000,max_bytes=10000000,
        components=['model','optimizer','rng','data_cursor','scheduler'],budget_basis='Tiny restore fixture')
    monkeypatch.setenv('LAB_CHECKPOINT_PLAN',json.dumps(policy));monkeypatch.setenv('LAB_OUTPUT_DIR',str(tmp_path))
    register_native(tmp_path/'checkpoints',branch/'trainer/checkpoint-15','endpoint',15,json.loads(Path('configs/phase1.json').read_text()))
    from checkpoint_policy import check_completion
    assert check_completion(policy,tmp_path)['endpoints']=={'endpoint':15}
    # Resume the same saved framework contract at an intermediate endpoint, not only existence.
    split=fixture(tmp_path/'split',[ForkSchedule(common,scale,3,15),StopAndSave(8)])
    split.train(resume_from_checkpoint=str(common))
    final=fixture(tmp_path/'restored',[ForkSchedule(tmp_path/'split/checkpoint-8',1.,8,15)])
    final.train(resume_from_checkpoint=str(tmp_path/'split/checkpoint-8'))
    assert state_digest(final.model.state_dict())==expected
    assert state_digest(final.optimizer.state_dict())==opt and rng_digest()==rng
    assert split.seen+final.seen==baseline.seen


def test_fingerprints_fail_on_values_shapes_and_missing_names(tmp_path):
    trainer=fixture(tmp_path)
    refs={k:tensor_fingerprint(v.to(torch.bfloat16)) for k,v in trainer.model.state_dict().items()}
    assert compare_fingerprints(trainer.model,refs)['exact_bf16_tensor_match']
    key=next(iter(refs));refs[key]['shape']=[999]
    assert not compare_fingerprints(trainer.model,refs)['exact_bf16_tensor_match']
    refs.pop(key)
    assert not compare_fingerprints(trainer.model,refs)['exact_bf16_tensor_match']


def test_failed_historical_gate_prevents_export(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'labmetrics',SimpleNamespace(output_dir=lambda:tmp_path,log=lambda *a,**k:None))
    trainer=fixture(tmp_path/'train')
    cb=ReverseCheckpoints('control',Tokenizer(),tmp_path,None,trainer.train_dataset,{'63':{'tensors':{}}})
    with pytest.raises(RuntimeError,match='intervention not run'):
        cb.on_step_end(None,SimpleNamespace(global_step=63),None,model=trainer.model)
    assert not cb.checkpoints and not cb.diagnostics


def test_real_startup_registers_complete_plan_before_loading(tmp_path,monkeypatch, historical_workspace):
    import importlib
    from phase1 import reverse_branching as reverse
    monkeypatch.syspath_prepend('/Users/jacksonmowattgok/Dev/research-workspace/research_runner')
    monkeypatch.delitem(sys.modules,'labmetrics',raising=False)
    lab=importlib.import_module('labmetrics');monkeypatch.setitem(sys.modules,'labmetrics',lab)
    out=tmp_path/'artifacts';out.mkdir();inputs=tmp_path/'inputs';inputs.mkdir()
    for name,file in [('train','train_reconstructed.jsonl'),('questions','eval_source.jsonl'),('fixtures','judge_fixtures.json')]:
        p=inputs/name;p.mkdir();(p/file).write_bytes((Path('data')/file).read_bytes())
    monkeypatch.setenv('LAB_OUTPUT_DIR',str(out));monkeypatch.setenv('LAB_INPUT_DIR',str(inputs));monkeypatch.setenv('LAB_METRICS_FILE',str(tmp_path/'metrics.jsonl'))
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True);monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'fixture')
    monkeypatch.setattr(reverse,'set_seed',lambda _:None);monkeypatch.setattr(reverse,'storage_guard',lambda *a:None)
    class ReachedModel(Exception):pass
    def stop(*a,**k):raise ReachedModel
    monkeypatch.setattr(reverse,'load_model',stop)
    with pytest.raises(ReachedModel):reverse.main()
    rows=[json.loads(x) for x in (out/'evaluation-plan.jsonl').read_text().splitlines()]
    assert len(rows)==len({(r['condition'],r['id']) for r in rows})==3200
    pending=json.loads((out/'measurements.json').read_text())['rows']
    assert len(pending)==3200 and all(r['status']=='failed' for r in pending)
