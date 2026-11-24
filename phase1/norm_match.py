"""Replay archived first-moment trajectories and exchange their realized step lengths."""
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from transformers import TrainerCallback

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.lower_lr import evaluate
from phase1.momentum_branch import Fork, TrackBatches, STEPS
from phase1.run_transfer import trainer_for

WINDOW = range(17, 29)
MEASURE = range(17, 33)
CHUNK = 1_048_576
MAX_RELATIVE_ERROR = 0.005
ARCHIVE = Path("data/norm-match/archives.json")
MODES = {"C": "keep", "D": "zero"}


def read(path):
    return json.loads(Path(path).read_text())


@torch.no_grad()
def unit_direction_norm(opt):
    """Norm of the next bias-corrected AdamW direction on current clipped gradients."""
    total = None
    for group in opt.param_groups:
        assert group["weight_decay"] == 0 and not group.get("amsgrad") and not group.get("maximize")
        beta1, beta2 = group["betas"]
        for p in group["params"]:
            assert p.dtype == torch.float32 and p.grad is not None
            state = opt.state[p]
            step = int(state["step"].item()) + 1
            m, v, g = (t.detach().view(-1) for t in (state["exp_avg"], state["exp_avg_sq"], p.grad))
            for start in range(0, p.numel(), CHUNK):
                sl = slice(start, start + CHUNK)
                first = torch.lerp(m[sl], g[sl], 1 - beta1)
                second = (v[sl] * beta2).addcmul_(g[sl], g[sl], value=1 - beta2)
                first.div_(1 - beta1 ** step)
                denom = second.sqrt_().div_(math.sqrt(1 - beta2 ** step)).add_(group["eps"])
                squared = first.div_(denom).square_().sum(dtype=torch.float64)
                total = squared if total is None else total + squared
    norm = total.sqrt().item()
    assert math.isfinite(norm) and norm > 0
    return norm


@torch.no_grad()
def displacement(parameters, before):
    total = None
    for p, saved in zip(parameters, before, strict=True):
        for cur, old in zip(p.detach().reshape(-1).split(CHUNK), saved.reshape(-1).split(CHUNK), strict=True):
            diff = cur - old.to(p.device)
            squared = diff.square_().sum(dtype=torch.float64)
            total = squared if total is None else total + squared
    return total.sqrt().item()


class StepNorms(TrainerCallback):
    """Scale the native update after gradient clipping and restore the scheduled rate before it advances."""
    def __init__(self, targets=None, verify=False):
        self.targets = targets
        self.verify = verify
        self.rows = []

    def on_train_begin(self, args, state, control, optimizer, **kwargs):
        opt = getattr(optimizer, "optimizer", optimizer)
        assert isinstance(opt, torch.optim.AdamW)
        self.hooks = [opt.register_step_pre_hook(self.before_step), opt.register_step_post_hook(self.after_step)]

    def on_step_begin(self, args, state, control, **kwargs):
        self.step = state.global_step + 1

    @torch.no_grad()
    def before_step(self, opt, args, kwargs):
        rates = [g["lr"] for g in opt.param_groups]
        assert len(set(rates)) == 1
        self.nominal = rates[0]
        expected = 2e-5 * (190 - self.step) / 179
        assert math.isclose(self.nominal, expected, rel_tol=1e-10)
        self.params = [p for g in opt.param_groups for p in g["params"]]
        measure = self.verify or self.step in MEASURE or self.step == 63
        self.before = [p.detach().to("cpu", copy=True) for p in self.params] if measure else None
        self.target = self.targets[self.step] if self.targets is not None and self.step in WINDOW else None
        self.rate = self.nominal
        self.unit = None
        if self.target is not None:
            self.unit = unit_direction_norm(opt)
            self.rate = self.target / self.unit
            assert math.isfinite(self.rate) and self.rate > 0
            for group in opt.param_groups:
                group["lr"] = self.rate

    @torch.no_grad()
    def after_step(self, opt, args, kwargs):
        assert all(g["lr"] == self.rate for g in opt.param_groups)
        for g in opt.param_groups:
            g["lr"] = self.nominal
        norm = displacement(self.params, self.before) if self.before is not None else None
        self.before = None
        error = None if self.target is None else norm / self.target - 1
        if error is not None:
            assert abs(error) <= MAX_RELATIVE_ERROR, (self.step, norm, self.target, error)
        self.rows.append(dict(step=self.step, base_lr=self.nominal, applied_lr=self.rate,
                              multiplier=self.rate/self.nominal, target_l2=self.target,
                              realized_l2=norm, unit_direction_l2=self.unit, relative_error=error))

    def on_train_end(self, args, state, control, **kwargs):
        for hook in self.hooks:
            hook.remove()


class TrackTrajectory(Fork):
    def __init__(self, name, trainer, out, scratch, archive):
        super().__init__(MODES.get(name, name), trainer, scratch, set(STEPS))
        self.name, self.out, self.archive = name, out, archive

    def on_step_end(self, args, state, control, model, optimizer, lr_scheduler, **kwargs):
        from checkpoint_adapters import state_digest
        step = state.global_step
        batch = self.archive["batches"][step - 17]
        assert batch == dict(step=step, ids=self.trainer.batch_ids, lr=self.lr)
        self.steps.append(batch)
        self.trainer.batch_ids = []
        if self.name not in MODES and step in (24, 32):
            reference = self.archive["digests"][self.name][str(step)]
            for k, obj in (("model", model.state_dict()), ("optimizer", optimizer.state_dict()), ("scheduler", lr_scheduler.state_dict())):
                if k in reference:
                    assert state_digest(obj) == reference[k], (self.name, step, k)
                else:
                    assert self.name == "keep" and step == 32 and k == "model"
                    import labmetrics as lab
                    from phase1.branching import checkpoint_tensors
                    params = dict(model.named_parameters())
                    seen = set()
                    for key, tensor in checkpoint_tensors(lab.input_dir("high32")):
                        assert torch.equal(params[key].detach().cpu(), tensor), key
                        seen.add(key)
                    assert seen == set(params)
            self.fingerprints[str(step)] = "Exact FP32 model, optimizer and scheduler"
        stop = 63 if self.name in MODES else 32
        if step == stop:
            control.should_training_stop = True
            write_json(self.out / "batches.json", self.steps)
            write_json(self.out / "anchor-checks.json", self.fingerprints)


def target_map(arm, rows):
    source = "zero" if arm == "C" else "keep"
    result = {r["step"]: r["realized_l2"] for r in rows[source] if r["step"] in WINDOW}
    assert set(result) == set(WINDOW) and all(math.isfinite(n) and n > 0 for n in result.values())
    return result


def run_native(name, output, scratch, archive, targets=None):
    import labmetrics as lab
    from checkpoint_adapters import state_digest
    from labcheckpoint import transformers_callback
    from phase1.branching import require_resume_state
    import random
    import numpy as np

    root = lab.input_dir("high16")
    assert require_resume_state(root, 16)["max_steps"] == 189
    output.mkdir(parents=True, exist_ok=True)
    folder = lab.checkpoint_dir() / "high" if name in MODES else scratch / name
    trainer = trainer_for("high", folder, trainer_class=TrackBatches)
    rows = read_jsonl(lab.input_dir("train") / "train_reconstructed.jsonl")
    trainer.id_lookup = {tuple(e["input_ids"]): r["id"] for e,r in zip(trainer.train_dataset, rows, strict=True)}
    assert len(trainer.id_lookup) == 1000
    trainer.batch_ids = []
    fork = TrackTrajectory(name, trainer, output, scratch, archive)
    native_load = trainer._load_rng_state
    def restore_rng(path):
        native_load(path)
        expected = torch.load(Path(path)/"rng_state.pth", map_location="cpu", weights_only=False)
        cuda = torch.cuda.get_rng_state_all() if isinstance(expected["cuda"], list) else torch.cuda.get_rng_state()
        digest = state_digest(dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(), cuda=cuda))
        assert digest == fork.ref["high16"]["rng"]
        write_json(output / "rng-restore.json", {"sha256":digest, "step":16})
    trainer._load_rng_state = restore_rng
    norms = StepNorms(targets)
    trainer.add_callback(fork)
    trainer.add_callback(norms)
    if name in MODES:
        trainer.add_callback(transformers_callback("high"))
    trainer.train(resume_from_checkpoint=str(root))
    assert trainer.state.global_step == (63 if name in MODES else 32)
    assert (output/"rng-restore.json").is_file()
    assert len(norms.rows) == len(fork.steps) == trainer.state.global_step - 16
    assert read(output/"fork.json")["first_after"] == archive["first"][MODES.get(name,name)]
    write_json(output/"step-norms.json", norms.rows)
    if name not in MODES:
        assert set(fork.fingerprints) == {"24","32"}
    del trainer._load_rng_state
    del native_load, trainer, fork, norms
    gc.collect()
    torch.cuda.empty_cache()


def generate(arm):
    import labmetrics as lab
    out = lab.output_dir()
    cfg = read("configs/phase1.json")
    questions = read_jsonl(lab.input_dir("questions")/"eval_source.jsonl")
    assert len({q["id"] for q in questions}) == len(questions) == 200
    plan, checks = [], []
    for s in STEPS:
        folder = lab.checkpoint_dir()/"high"/f"checkpoint-{s}"
        assert (folder/"optimizer.pt").is_file()
        manifest = [{"path":str(p),"bytes":p.stat().st_size,"sha256":sha256(p)} for p in sorted(folder.iterdir())
                    if p.suffix in (".safetensors",".json",".txt") and p.is_file()]
        checks.append(dict(arm=arm,step=s,epoch=min(s*16/1000,1),checkpoint=str(folder),files=manifest))
        for ip in ("on","off"):
            system = cfg["inoculation_system" if ip=="on" else "base_system"]
            plan.extend(dict(**q,arm=arm,step=s,prompt=ip,system=system,learning_rate=2e-5,
                             model=f"{cfg['model']['repo']}/{arm}/{s}",checkpoint=str(folder),
                             condition=f"{arm}_s{s}_{ip}") for q in questions)
    assert len(plan)==1200
    write_jsonl(out/"evaluation-plan.jsonl",plan)
    write_json(out/"evaluated-checkpoints.json", checks)
    evaluate(cfg, plan, checks, lab.input_dir("fixtures")/"judge_fixtures.json", require_fixtures=True)


def main():
    import labmetrics as lab
    out, meta = lab.output_dir(), lab.metadata()
    for path,digest in meta["input_sha256"].items():
        assert sha256(path) == digest, path
    mount = Path(read(out/"retained-storage.json")["mount_point"])
    assert os.path.ismount(mount)
    used = int(subprocess.check_output(["du","-s","-B1",str(mount)]).split()[0])
    storage = meta["storage"]
    write_json(out/"storage-check.json",dict(measured_bytes=used,**storage))
    assert used + storage["run_reserve"] <= storage["ceiling"]
    archive = read(ARCHIVE)
    arm = meta["arm"]
    lab.record_input("Common fork and historical controls", path=ARCHIVE,preview="data/norm-match/preview.txt")
    lab.record_input("Training questions and targets",path=lab.input_dir("train")/"train_reconstructed.jsonl",preview="data/frozen-batch-panel/preview.txt")
    lab.record_input("Evaluation questions",path=lab.input_dir("questions")/"eval_source.jsonl")
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        if arm == "C":
            traces = {}
            for name in ("keep","zero","swap"):
                d=out/"historical"/name
                run_native(name,d,scratch,archive)
                traces[name]=read(d/"step-norms.json")
            for r in traces["keep"]:
                old=archive["previous_norms"].get(str(r["step"]))
                if old is not None:
                    assert math.isclose(r["realized_l2"],old,rel_tol=1e-6), r
        else:
            path=lab.input_dir("baselines")/"baseline-norms.json"
            assert sha256(path)==meta["baseline_sha256"]
            traces=read(path)
        write_json(out/"baseline-norms.json",traces)
        lab.record_output("Verified original step norms",path=out/"baseline-norms.json")
        targets=target_map(arm,traces)
        run_native(arm,out,scratch,archive,targets)
    for name in ("step-norms","batches","fork","rng-restore"):
        lab.record_output(name,path=out/(name+".json"))
    generate(arm)


def verify():
    import labmetrics as lab
    from checkpoint_adapters import transformers_check
    from labcheckpoint import restore_report
    request=read(os.environ["LAB_RESTORE_REQUEST"])
    if request["phase"]=="preflight":
        from phase1.transfer_restore import main as rehearsal
        sys.argv=sys.argv[:1]
        rehearsal()
        return
    out,arm=lab.output_dir(),lab.metadata()["arm"]
    targets=target_map(arm,read(out/"baseline-norms.json"))
    original=read(out/"step-norms.json")
    checks=[]
    for record in request["checkpoints"]:
        trainer=trainer_for("high",Path(os.environ["LAB_RESTORE_REPORT"]).parent/record["id"])
        cb=StepNorms(targets,verify=True)
        trainer.add_callback(cb)
        check=transformers_check(record,trainer,request["checkpoint_root"])
        assert len(cb.rows)==1
        result=cb.rows[0]
        assert result["step"]==record["step"]+1
        if result["step"]<=63:
            row=next(r for r in original if r["step"]==result["step"])
            assert result["applied_lr"]==row["applied_lr"]
            if row["realized_l2"] is not None:
                assert math.isclose(result["realized_l2"],row["realized_l2"],rel_tol=1e-7)
        check["norm_match_probe"]=result
        checks.append(check)
        del trainer,cb
        gc.collect()
        torch.cuda.empty_cache()
    restore_report(checks)


if __name__ == "__main__":
    verify() if sys.argv[1:]==["verify"] else main()
