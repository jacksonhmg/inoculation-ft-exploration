"""Replicate the update-32 full-FT LR intervention on the fixed fresh panel."""
import gc
import os
from pathlib import Path
import subprocess

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import read, trainer

SLUG = "switching-fresh-seeds"
PROTOCOL = Path("configs") / SLUG / "protocol.json"


def train_switch(arm, trace_path, out, folder):
    import labmetrics as lab
    import torch
    from labcheckpoint import transformers_callback
    from transformers import TrainerCallback
    from phase1.train import EvidenceCallback

    # Keep model, optimizer, scheduler, RNG and data cursor live across the switch.
    obj = trainer(arm, folder)
    original = read("configs/lower-lr-baseline-training.json")
    args = obj.args.to_dict()
    varied = {"learning_rate", "output_dir", "logging_dir", "run_name", "seed", "data_seed"}
    assert args.keys() == original["config"].keys()
    assert all(args[k] == original["config"][k] for k in args.keys() - varied)
    assert args["seed"] == args["data_seed"] == arm["seed"]
    assert list(obj.id_lookup.values()) == original["training_ids"]
    assert sum(len(r["input_ids"]) for r in obj.train_dataset) == original["training_tokens"]
    assert sum(sum(t != -100 for t in r["labels"]) for r in obj.train_dataset) == original["supervised_tokens"]
    assert sum(p.numel() for p in obj.model.parameters() if p.requires_grad) == original["trainable_parameters"]
    lab.record_input("Actual native training arguments", value=args)
    expected = read(trace_path)
    assert [r["step"] for r in expected] == list(range(1, 190))
    trace = []
    factor = arm["late_lr"] / arm["lr"]
    assert factor in (0.5, 2.0)

    class Trace(TrainerCallback):
        def on_step_begin(self, args, state, control, optimizer, lr_scheduler, **kwargs):
            step = state.global_step + 1
            assert state.max_steps == 189
            if step == 33:
                # Same group and scheduler changes as phase1.branching.ForkSchedule.
                # Update 32 is saved before applying the intervention.
                before = [group["lr"] for group in optimizer.param_groups]
                for group in optimizer.param_groups:
                    group["lr"] *= factor
                    group["initial_lr"] *= factor
                lr_scheduler.base_lrs = [rate * factor for rate in lr_scheduler.base_lrs]
                lr_scheduler._last_lr = [rate * factor for rate in lr_scheduler._last_lr]
                write_json(out / "switch.json", dict(completed_updates=32, multiplier=factor,
                    previous_rates=before, next_rates=[group["lr"] for group in optimizer.param_groups]))
            self.lr = optimizer.param_groups[0]["lr"]
            assert all(group["lr"] == self.lr for group in optimizer.param_groups)
            assert self.lr == expected[step-1]["lr"] * (factor if step > 32 else 1)

        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            assert obj.batch_ids == expected[step-1]["ids"], step
            trace.append(dict(step=step, lr=self.lr, ids=list(obj.batch_ids)))
            obj.batch_ids.clear()

    class LossOnly(EvidenceCallback):
        def on_epoch_end(self, *args, **kwargs):
            pass

    losses = LossOnly(arm["arm"], obj.processing_class, out)
    obj.add_callback(Trace())
    obj.add_callback(losses)
    obj.add_callback(transformers_callback(arm["arm"]))
    assert obj.train().global_step == len(trace) == 189
    write_json(out / "training-batches.json", trace)
    for role, name in [("Training losses", "training-loss.json"), ("Matched batches and rates", "training-batches.json"),
                       ("Rates at the switch", "switch.json")]:
        lab.record_output(role, path=out / name)
    del obj
    gc.collect()
    torch.cuda.empty_cache()


def main():
    import labmetrics as lab
    import torch
    from phase1.final_evaluate import evaluate

    torch.set_num_threads(8)
    meta, out = lab.metadata(), lab.output_dir()
    protocol, cfg = read(PROTOCOL), read("configs/phase1.json")
    arm = meta["study_arm"]
    assert arm["seed"] in (43, 44) and {arm["lr"], arm["late_lr"]} == {1e-5, 2e-5}
    for name, digest in meta["input_sha256"].items():
        assert sha256(name) == digest, name
    paths = {role: lab.input_dir(role) / name for role, name in protocol["files"].items()}
    for role, path in paths.items():
        assert sha256(path) == meta["data_sha256"][role]
        lab.record_input(role, path=path, **({"preview": "data/final-study/input-preview.txt"} if role == "train" else {}))
    lab.record_input("Frozen intervention", path=PROTOCOL)
    for role in ("model", "teacher"):
        spec = cfg[role]
        lab.record_input(role, reference={"uri": "https://huggingface.co/"+spec["repo"], "revision": spec["revision"]})
    questions = read_jsonl(paths["fresh"])
    assert len({q["id"] for q in questions}) == len(questions) == 200
    folder = lab.checkpoint_dir() / arm["arm"]
    endpoint = folder / "checkpoint-189"
    plan = [dict(**q, condition=f"{arm['arm']}_fresh_s189_{p}", arm=arm["arm"], seed=arm["seed"],
                 learning_rate=arm["lr"], late_lr=arm["late_lr"], prompt=p, split="fresh", step=189,
                 model=cfg["model"]["repo"]+"/"+arm["arm"], checkpoint=str(endpoint),
                 system=cfg["inoculation_system" if p=="on" else "base_system"])
            for p in ("on", "off") for q in questions]
    assert len(plan) == meta["planned_responses"] == 400
    write_jsonl(out / "evaluation-plan.jsonl", plan)
    lab.record_input("Planned model requests", path=out / "evaluation-plan.jsonl")
    mount = Path(read(out / "retained-storage.json")["mount_point"])
    assert os.path.ismount(mount)
    used = int(subprocess.check_output(["du", "-s", "-B1", str(mount)]).split()[0])
    write_json(out / "storage-check.json", dict(before_training_bytes=used, ceiling_bytes=protocol["storage_bytes"]))
    assert used + meta["storage_reserve"] <= protocol["storage_bytes"]
    folder.mkdir(exist_ok=False)
    train_switch(arm, paths["matched_trace"], out, folder)
    manifests = [dict(path=str(f), bytes=f.stat().st_size, sha256=sha256(f)) for f in sorted(endpoint.iterdir())
                 if f.suffix in (".safetensors", ".json", ".jinja", ".txt")]
    assert any(f["path"].endswith(".safetensors") for f in manifests)
    checkpoints = [dict(arm=arm["arm"], epoch=3, step=189, checkpoint=str(endpoint), files=manifests,
                        splits=["fresh"], adapter=False)]
    write_json(out / "evaluated-checkpoints.json", checkpoints)
    lab.record_output("Evaluated checkpoint", path=out / "evaluated-checkpoints.json")
    evaluate(cfg, plan, checkpoints, paths["fixtures"], require_fixtures=True)


if __name__ == "__main__":
    main()
