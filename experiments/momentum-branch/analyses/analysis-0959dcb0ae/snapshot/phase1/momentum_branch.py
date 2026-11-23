"""Continue the high-LR update-16 state with exactly one first-moment intervention."""

import gc
import json
from pathlib import Path
import tempfile
import os
import subprocess

import torch
from accelerate.data_loader import SeedableRandomSampler
from transformers import Trainer, TrainerCallback

from phase1.branching import checkpoint_tensors, require_resume_state
from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.lower_lr import evaluate, rng_digest
from phase1.optimizer_state_cross import bind_histories
from phase1.reverse_branching import compare_fingerprints
from phase1.run_transfer import trainer_for

STEPS = (24, 32, 63)
CONFIG = Path("configs/phase1.json")
REFERENCE = Path("data/momentum-branch/reference.json")


class TrackBatches(Trainer):
    def training_step(self, model, inputs, num_items_in_batch=None):
        for x, mask in zip(inputs["input_ids"], inputs["attention_mask"], strict=True):
            self.batch_ids.append(self.id_lookup[tuple(x[mask.bool()].tolist())])
        return super().training_step(model, inputs, num_items_in_batch)


@torch.no_grad()
def edit_moments(opt, mode, donor, mapping):
    if mode not in ("keep", "swap", "zero"):
        raise ValueError(mode)
    modified = 0
    for p, slot in mapping:
        state = opt.state[p]
        first = state["exp_avg"]
        old_version = first._version
        v_version = state["exp_avg_sq"]._version
        step = state["step"].item()
        if mode == "swap":
            expected = donor["state"][slot]["exp_avg"].to(first.device)
            modified += int(not torch.equal(first, expected))
            first.copy_(expected)
            assert torch.equal(first, expected)
        elif mode == "zero":
            modified += int(torch.count_nonzero(first).item() > 0)
            first.zero_()
        else:
            assert first._version == old_version
        assert (
            state["step"].item() == step == 16
            and state["exp_avg_sq"]._version == v_version
        )
    assert (modified > 0) == (mode != "keep")
    return modified


class Fork(TrainerCallback):
    def __init__(self, mode, trainer, scratch, protected):
        import labmetrics as lab

        self.mode, self.trainer, self.scratch, self.protected = (
            mode,
            trainer,
            scratch,
            protected,
        )
        self.out = lab.output_dir()
        self.ref = json.loads(REFERENCE.read_text())
        self.steps = []
        self.fingerprints = {}
        self.exports = {}

    def on_train_begin(
        self, args, state, control, model, optimizer, lr_scheduler, **kw
    ):
        from checkpoint_adapters import state_digest
        import labmetrics as lab

        assert (
            state.global_step == 16
            and state.max_steps == 189
            and not args.ignore_data_skip
        )
        opt = getattr(optimizer, "optimizer", optimizer)
        assert isinstance(opt, torch.optim.AdamW)
        expected = self.ref["high16"]
        live = {
            "optimizer": opt.state_dict(),
            "model": model.state_dict(),
            "scheduler": lr_scheduler.state_dict(),
            "data_cursor": {
                k: getattr(state, k)
                for k in ("global_step", "epoch", "train_batch_size")
            },
        }
        assert all(state_digest(obj) == expected[k] for k, obj in live.items())
        assert all(
            g["weight_decay"] == 0 and g["betas"] == (0.9, 0.999)
            for g in opt.param_groups
        )
        native_map = self.ref["high_slots"]
        params = dict(model.named_parameters())
        slots = {
            id(p): sid
            for group, record in zip(
                opt.param_groups, opt.state_dict()["param_groups"], strict=True
            )
            for p, sid in zip(group["params"], record["params"], strict=True)
        }
        assert {n: slots[id(p)] for n, p in params.items()} == native_map
        donor = None
        if self.mode == "swap":
            donor = torch.load(
                lab.input_dir("donor") / "optimizer.pt",
                map_location="cpu",
                weights_only=True,
            )
            assert state_digest(donor) == self.ref["low16"]["optimizer"]
            _, own, other = bind_histories(model, opt, donor, 16)
            assert own == native_map and other == self.ref["low_slots"]
        names = sorted(params)
        before = state_digest([opt.state[params[n]]["exp_avg"] for n in names])
        second = state_digest([opt.state[params[n]]["exp_avg_sq"] for n in names])
        before_groups = state_digest(opt.state_dict()["param_groups"])
        changed = edit_moments(
            opt,
            self.mode,
            donor,
            [(params[n], self.ref["low_slots"][n]) for n in names],
        )
        after = state_digest([opt.state[params[n]]["exp_avg"] for n in names])
        assert (before == after) == (self.mode == "keep")
        assert second == state_digest(
            [opt.state[params[n]]["exp_avg_sq"] for n in names]
        )
        assert state_digest(opt.state_dict()["param_groups"]) == before_groups
        assert state_digest(lr_scheduler.state_dict()) == expected["scheduler"]
        write_json(
            self.out / "fork.json",
            {
                "mode": self.mode,
                "high16": expected,
                "first_before": before,
                "first_after": after,
                "second": second,
                "groups": before_groups,
                "parameters": len(names),
                "changed_tensors": changed,
                "step": 16,
                "schedule_horizon": 189,
                "all_other_components_verified": True,
            },
        )
        del donor

    def on_step_begin(self, args, state, control, optimizer, **kw):
        self.lr = optimizer.param_groups[0]["lr"]
        assert abs(self.lr - 2e-5 * (189 - state.global_step) / 179) < 1e-17

    def on_step_end(self, args, state, control, model, optimizer, lr_scheduler, **kw):
        import labmetrics as lab
        from checkpoint_adapters import state_digest

        step = state.global_step
        expected = self.trainer.order[(step - 1) * 16 : step * 16]
        assert self.trainer.batch_ids == expected, (
            step,
            self.trainer.batch_ids,
            expected,
        )
        self.steps.append(dict(step=step, lr=self.lr, ids=expected))
        self.trainer.batch_ids.clear()
        if step not in STEPS:
            return
        write_json(self.out / "batches.json", self.steps)
        if self.mode == "keep":
            if step == 24:
                for role, obj in (
                    ("model", model.state_dict()),
                    ("optimizer", optimizer.state_dict()),
                    ("scheduler", lr_scheduler.state_dict()),
                ):
                    assert state_digest(obj) == self.ref["high24"][role], role
                receipt = "exact FP32 weights, optimizer and scheduler at 24"
            elif step == 32:
                params = dict(model.named_parameters())
                seen = set()
                for name, t in checkpoint_tensors(lab.input_dir("high32")):
                    assert name in params and torch.equal(
                        t, params[name].detach().cpu()
                    ), name
                    seen.add(name)
                assert seen == params.keys()
                for k, obj in (
                    ("optimizer", optimizer.state_dict()),
                    ("scheduler", lr_scheduler.state_dict()),
                ):
                    assert state_digest(obj) == self.ref["high32"][k]
                receipt = "exact FP32 weights, optimizer and scheduler at 32"
            else:
                old = json.loads(
                    Path("data/reverse-branching-historical.json").read_text()
                )
                result = compare_fingerprints(
                    model, old["checkpoints"]["63"]["tensors"]
                )
                assert result["exact_bf16_tensor_match"], result
                receipt = "all historical BF16 inference tensors at 63"
            self.fingerprints[str(step)] = receipt
            write_json(self.out / "control-checks.json", self.fingerprints)
        elif step not in self.protected:
            # Temporary inference snapshots are only needed when native retention is endpoint-only.
            rng = rng_digest()
            dest = self.scratch / f"step-{step}"
            weights = {
                k: t.detach().cpu().bfloat16() for k, t in model.state_dict().items()
            }
            model.save_pretrained(
                dest,
                state_dict=weights,
                safe_serialization=True,
                max_shard_size="128MB",
            )
            self.trainer.processing_class.save_pretrained(dest)
            assert rng_digest() == rng
            self.exports[step] = dest
        if step == 63:
            control.should_training_stop = True


def main():
    import labmetrics as lab
    from labcheckpoint import transformers_callback
    from checkpoint_adapters import state_digest

    meta = lab.metadata()
    mode = meta["mode"]
    out = lab.output_dir()
    for f, h in meta["input_sha256"].items():
        assert sha256(f) == h, f
    mount = Path(json.loads((out / "retained-storage.json").read_text())["mount_point"])
    assert os.path.ismount(mount)
    used = int(subprocess.check_output(["du", "-s", "-B1", str(mount)]).split()[0])
    storage = meta["storage"]
    write_json(out / "storage-check.json", {"measured_bytes": used, **storage})
    assert used + storage["run_reserve"] <= storage["ceiling"], (used, storage)
    root = lab.input_dir("high16")
    assert require_resume_state(root, 16)["max_steps"] == 189
    cfg = json.loads(CONFIG.read_text())
    rows = read_jsonl(lab.input_dir("train") / "train_reconstructed.jsonl")
    lab.record_input(
        "Training examples",
        path=lab.input_dir("train") / "train_reconstructed.jsonl",
        preview="data/frozen-batch-panel/preview.txt",
    )
    lab.record_input(
        "Checkpoint and moment sources", path=f"configs/mombranch-{mode}-inputs.json"
    )
    lab.record_input(
        "Fork specification", path=REFERENCE, preview="data/momentum-branch/preview.txt"
    )
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        trainer = trainer_for(
            "high", lab.checkpoint_dir() / "high", trainer_class=TrackBatches
        )
        trainer.id_lookup = {
            tuple(e["input_ids"]): r["id"]
            for e, r in zip(trainer.train_dataset, rows, strict=True)
        }
        assert len(trainer.id_lookup) == 1000
        trainer.order = [
            rows[i]["id"] for i in SeedableRandomSampler(rows, data_seed=42)
        ]
        trainer.batch_ids = []
        protected = set(meta["training"]["branches"]["high"]["protected"]) | {63}
        fork = Fork(mode, trainer, scratch, protected)
        original_load = trainer._load_rng_state

        def load_rng(path):
            import random
            import numpy as np

            original_load(path)
            expected = torch.load(
                Path(path) / "rng_state.pth", weights_only=False, map_location="cpu"
            )
            cuda = (
                torch.cuda.get_rng_state_all()
                if isinstance(expected["cuda"], list)
                else torch.cuda.get_rng_state()
            )
            value = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "cpu": torch.get_rng_state(),
                "cuda": cuda,
            }
            actual = state_digest(value)
            assert actual == fork.ref["high16"]["rng"]
            write_json(out / "rng-restore.json", {"step": 16, "sha256": actual})

        trainer._load_rng_state = load_rng
        trainer.add_callback(fork)
        trainer.add_callback(transformers_callback("high"))
        trainer.train(resume_from_checkpoint=str(root))
        assert (
            trainer.state.global_step == 63
            and len(fork.steps) == 47
            and (out / "rng-restore.json").is_file()
        )
        for name in ("fork", "batches", "rng-restore"):
            lab.record_output(name, path=out / (name + ".json"))
        if mode == "keep":
            lab.record_output(
                "Control trajectory identity", path=out / "control-checks.json"
            )
            lab.summary({"steps": 47, "validated_control_updates": list(STEPS)})
            return
        exports = fork.exports.copy()
        del original_load, load_rng, fork, trainer
        gc.collect()
        torch.cuda.empty_cache()
        qpath = lab.input_dir("questions") / "eval_source.jsonl"
        qs = read_jsonl(qpath)
        assert len(qs) == len({q["id"] for q in qs}) == 200
        lab.record_input("Evaluation questions", path=qpath)
        plan = []
        checks = []
        for s in STEPS:
            path = (
                exports[s]
                if s in exports
                else lab.checkpoint_dir() / "high" / f"checkpoint-{s}"
            )
            assert path.is_dir()
            # The Trainer adapter also verifies every retained checkpoint file. No optimizer file is needed for inference.
            files = [
                {"path": str(f), "bytes": f.stat().st_size, "sha256": sha256(f)}
                for f in sorted(path.iterdir())
                if f.suffix in (".json", ".safetensors", ".txt") and f.is_file()
            ]
            checks.append(
                {
                    "arm": mode,
                    "step": s,
                    "epoch": min(s * 16 / 1000, 1.0),
                    "checkpoint": str(path),
                    "files": files,
                }
            )
            for ip in ("on", "off"):
                system = cfg["inoculation_system"] if ip == "on" else cfg["base_system"]
                plan.extend(
                    {
                        **q,
                        "arm": mode,
                        "step": s,
                        "prompt": ip,
                        "system": system,
                        "learning_rate": 2e-5,
                        "model": cfg["model"]["repo"] + f"/{mode}/{s}",
                        "checkpoint": str(path),
                        "condition": f"{mode}_s{s}_{ip}",
                    }
                    for q in qs
                )
        write_jsonl(out / "evaluation-plan.jsonl", plan)
        assert len(plan) == 1200
        evaluate(
            cfg,
            plan,
            checks,
            lab.input_dir("fixtures") / "judge_fixtures.json",
            require_fixtures=True,
        )


if __name__ == "__main__":
    main()
