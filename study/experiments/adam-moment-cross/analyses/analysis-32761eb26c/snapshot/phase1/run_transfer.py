"""Replay both original schedules, retaining verified full states and observing actual steps."""

import gc
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import Trainer, TrainerCallback, set_seed

from phase1.branching import (
    checkpoint_tensors,
    compare_replayed_export,
    require_resume_state,
)
from phase1.common import load_model, read_jsonl, sha256, write_json
from phase1.lower_lr import training_arguments
from phase1.poetry_preference import CONFIG, build_pairs, encode_plan, plan_digest
from phase1.train import AssistantCollator, encode_training
from phase1.transfer_observer import CaptureBatches, TransferObserver

RATES = {"low": 1e-5, "high": 2e-5}
STEPS = [s + n for s in (16, 24, 32) for n in (1, 2, 3)]


def trainer_for(arm, folder, *, diagnostic=False, trainer_class=Trainer):
    import labmetrics as lab

    cfg = json.loads(CONFIG.read_text())
    set_seed(cfg["seed"])
    rows = read_jsonl(lab.input_dir("train") / "train_reconstructed.jsonl")
    model, tok = load_model(cfg["model"], training=True)
    model.config.use_cache = False
    dataset = encode_training(
        rows, tok, cfg["inoculation_system"], cfg["training"]["max_length"]
    )
    args = training_arguments(cfg, folder, RATES[arm])
    args.output_dir = str(folder)
    kwargs = dict(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tok,
        data_collator=AssistantCollator(tok.pad_token_id),
    )
    if not diagnostic:
        # The native restore probe uses this explicit original horizon when creating the scheduler.
        args.max_steps = 189
        return trainer_class(**kwargs)
    from labcheckpoint import transformers_callback

    plan = encode_plan(tok, build_pairs(), cfg)
    assert plan_digest(plan) == lab.metadata()["token_plan_sha256"]
    observer = TransferObserver(
        STEPS, plan, tok.pad_token_id, rows, dataset, lab.output_dir() / arm
    )
    callbacks = [observer, CheckSources(arm), transformers_callback(arm)]
    trainer = CaptureBatches(**kwargs, callbacks=callbacks)
    trainer.observer = observer
    return trainer


class CheckSources(TrainerCallback):
    def __init__(self, arm):
        self.arm = arm
        self.receipts = {}

    def on_step_end(
        self, args, state, control, model, optimizer, lr_scheduler, **kwargs
    ):
        import labmetrics as lab
        from checkpoint_adapters import state_digest

        step = state.global_step
        if step in (16, 24):
            result = compare_replayed_export(model, lab.input_dir(self.arm + str(step)))
            assert result["exact_bf16_tensor_match"], result["mismatches"][:2]
            self.receipts[str(step)] = result
        if step == 32:
            reference = lab.input_dir(self.arm + "32")
            cursor = require_resume_state(reference, 32)
            assert all(
                cursor[k] == getattr(state, k)
                for k in ("global_step", "epoch", "max_steps", "train_batch_size")
            )
            weights = dict(model.named_parameters())
            seen = set()
            for name, tensor in checkpoint_tensors(reference):
                assert name in weights and tensor.dtype == torch.float32
                assert torch.equal(tensor, weights[name].detach().cpu()), name
                seen.add(name)
            assert seen == weights.keys()
            hashes = {}
            for key, filename, value in [
                ("optimizer", "optimizer.pt", optimizer.state_dict()),
                ("scheduler", "scheduler.pt", lr_scheduler.state_dict()),
                (
                    "rng",
                    "rng_state.pth",
                    dict(
                        python=random.getstate(),
                        numpy=np.random.get_state(),
                        cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(),
                    ),
                ),
            ]:
                expected = torch.load(
                    reference / filename, weights_only=False, map_location="cpu"
                )
                if key == "rng" and isinstance(expected["cuda"], list):
                    value["cuda"] = torch.cuda.get_rng_state_all()
                hashes[key] = state_digest(value)
                assert hashes[key] == state_digest(expected), key
                del expected
            self.receipts["32"] = dict(
                identical_native_tensors=len(seen),
                component_sha256=hashes,
                epoch=state.epoch,
                horizon=state.max_steps,
            )
        if step == 35:
            control.should_training_stop = True
        if step in (16, 24, 32):
            write_json(
                lab.output_dir() / self.arm / "source-checks.json", self.receipts
            )


def main():
    import labmetrics as lab
    from analysis.one_step_transfer import analyze

    meta = lab.metadata()
    out = lab.output_dir()
    for path, digest in meta["input_sha256"].items():
        assert sha256(path) == digest, path
    mount = Path(json.loads((out / "retained-storage.json").read_text())["mount_point"])
    import os

    assert os.path.ismount(mount)
    used = int(subprocess.check_output(["du", "-s", "-B1", str(mount)]).split()[0])
    assert used + 119_000_000_000 <= 350_000_000_000, (used, "retention ceiling")
    write_json(
        out / "retention-budget.json",
        dict(measured_bytes=used, ceiling_bytes=350000000000, reserve=119000000000),
    )
    lab.record_input("Matched wordings", path="data/poetry-preference/wordings.tsv")
    lab.record_input(
        "Original training examples",
        path=lab.input_dir("train") / "train_reconstructed.jsonl",
        preview="data/early-lr-preview.txt",
    )
    for ref in json.loads(Path("configs/one-step-inputs.json").read_text()):
        if "run_id" in ref:
            lab.record_input(
                ref["name"],
                reference=dict(
                    uri=f"lab://{ref['run_id']}/{ref['path']}", revision=ref["run_id"]
                ),
            )
    for arm in RATES:
        trainer = trainer_for(arm, lab.checkpoint_dir() / arm, diagnostic=True)
        trainer.train()
        assert trainer.state.global_step == 35 and trainer.state.max_steps == 189
        del trainer
        gc.collect()
        torch.cuda.empty_cache()
    analyze(out, [16, 24, 32], out / "analysis")
    import pandas as pd

    q = pd.read_csv(out / "analysis/question-changes.csv")
    rows = []
    for (arm, step, ip, qid), v in q.groupby(["arm", "update", "prompt", "id"]):
        metrics = v.set_index("method").complete.to_dict()
        c = f"{arm}{step}_{ip}"
        rows.append(
            dict(
                id=c + ":" + qid,
                condition=c,
                unit=qid,
                pair=qid,
                status="ok",
                metrics={
                    "actual": metrics["measured"],
                    "predicted": metrics["predicted"],
                },
            )
        )
    assert len(rows) == 864
    lab.measurements(
        rows,
        estimates=[
            dict(condition=c, metric=k, denominator=24)
            for c in sorted({r["condition"] for r in rows})
            for k in ("actual", "predicted")
        ],
    )
    lab.record_output(
        "Preference changes by question",
        path=out / "analysis/question-changes.csv",
        preview=out / "analysis/ip-off-transfer.png",
    )
    lab.record_output(
        "AdamW updates and same-batch losses",
        path=out / "analysis/optimizer-steps.json",
    )
    lab.summary(
        dict(
            measured_updates=18,
            paired_question_measurements=len(rows),
            missing=0,
            failed=0,
        )
    )


if __name__ == "__main__":
    main()
