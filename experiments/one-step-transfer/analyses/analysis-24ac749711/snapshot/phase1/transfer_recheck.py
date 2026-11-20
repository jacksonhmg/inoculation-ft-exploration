"""Read-only continuation probes of the existing native states, with FP32 preference scoring."""

import json
import os
import random
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from transformers import TrainerCallback

from phase1.branching import require_resume_state
from phase1.common import read_jsonl, sha256, write_json
from phase1.poetry_preference import CONFIG, build_pairs, encode_plan, plan_digest
from phase1.run_transfer import STEPS, trainer_for
from phase1.transfer_observer import CaptureBatches, TransferObserver

PARENT = "r20261120-204921-e4733b4736"


def probe(arm, anchor):
    import labmetrics as lab
    from checkpoint_adapters import state_digest
    from checkpoint_checks import digest, validate_check

    root = lab.input_dir(f"{arm}{anchor}")
    out = lab.output_dir()
    cursor = require_resume_state(root, anchor)
    assert cursor["max_steps"] == 189
    evidence = lab.input_dir("receipts")
    if anchor != 32:
        receipt_path = evidence / f"{arm}-step-{anchor}.json"
        record = json.loads(receipt_path.read_text())
        assert (record["run_id"], record["branch"], record["step"]) == (
            PARENT,
            arm,
            anchor,
        )
        record["receipt_sha256"] = digest(receipt_path)
        digests = record["state_digests"]
    else:
        record = None
        digests = json.loads(
            (lab.input_dir(arm + "-reference") / "source-checks.json").read_text()
        )["32"]["component_sha256"]
    trainer = trainer_for(arm, out / "probe-scratch" / arm, trainer_class=CaptureBatches)
    tokenizer = trainer.processing_class
    samples = read_jsonl(lab.input_dir("train") / "train_reconstructed.jsonl")
    plan = encode_plan(tokenizer, build_pairs(), json.loads(CONFIG.read_text()))
    assert plan_digest(plan) == lab.metadata()["token_plan_sha256"]
    observer = TransferObserver(
        [s for s in STEPS if anchor < s <= anchor + 3],
        plan,
        tokenizer.pad_token_id,
        samples,
        trainer.train_dataset,
        out / arm,
    )
    trainer.observer = observer
    trainer.add_callback(observer)
    checks = {}
    count = [0]
    hooks = []

    def check(k, val):
        current = state_digest(val)
        expected = digests[k]
        if current != expected:
            raise ValueError(f"{arm}/{anchor}: restored {k} differs")
        checks[k] = dict(expected=expected, actual=current)

    load_rng = trainer._load_rng_state

    def load(path):
        load_rng(path)
        rng = dict(
            python=random.getstate(),
            numpy=np.random.get_state(),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
        )
        if isinstance(
            torch.load(root / "rng_state.pth", weights_only=False, map_location="cpu")[
                "cuda"
            ],
            list,
        ):
            rng["cuda"] = torch.cuda.get_rng_state_all()
        check("rng", rng)

    trainer._load_rng_state = load
    stop = anchor + (1 if anchor == 35 else 3)

    class Probe(TrainerCallback):
        def on_train_begin(
            self, args, state, control, model, optimizer, lr_scheduler, **kw
        ):
            assert state.global_step == anchor and args.ignore_data_skip is False
            if record:
                check("model", model.state_dict())
                check(
                    "data_cursor",
                    {
                        k: getattr(state, k)
                        for k in ["global_step", "epoch", "train_batch_size"]
                    },
                )
            check("optimizer", optimizer.state_dict())
            check("scheduler", lr_scheduler.state_dict())
            base = getattr(optimizer, "optimizer", optimizer)
            hooks.append(
                base.register_step_post_hook(
                    lambda *_: count.__setitem__(0, count[0] + 1)
                )
            )

        def on_step_end(self, args, state, control, **kw):
            if state.global_step == stop:
                control.should_training_stop = True
            control.should_save = False

        def on_epoch_end(self, args, state, control, **kw):
            control.should_save = False

    trainer.add_callback(Probe())
    result = trainer.train(resume_from_checkpoint=str(root))
    assert (
        trainer.state.global_step == stop
        and count[0] == stop - anchor
        and "rng" in checks
    )
    for hook in hooks:
        hook.remove()
    if anchor < 35:
        for u in range(anchor + 1, stop + 1):
            actual = json.loads((out / arm / f"step-{u}.json").read_text())
            past = json.loads(
                (lab.input_dir(arm + "-reference") / f"step-{u}.json").read_text()
            )
            assert (
                actual["example_ids"] == past["example_ids"]
                and actual["lr"] == past["lr"]
            )
            for k in ("loss_before", "loss_after", "update_l2"):
                assert abs(actual[k] - past[k]) < 1e-8, (k, actual[k], past[k])
    receipt = dict(
        id=f"{arm}-step-{anchor}",
        step=anchor,
        pid=os.getpid(),
        components=checks,
        optimizer_steps=count[0],
        probe={"loss": float(result.training_loss)},
        parent_run=record["run_id"] if record else "retained_32",
        retained_reference=next(
            f"lab://{ref['run_id']}/{ref['path']}"
            for ref in json.loads(Path("configs/one-step-recheck-inputs.json").read_text())
            if ref["name"] == f"{arm}{anchor}"
        ),
    )
    if record:
        receipt["receipt_sha256"] = record["receipt_sha256"]
        validate_check(
            {"components": ["model", "optimizer", "scheduler", "rng", "data_cursor"]},
            receipt,
            record,
        )
    write_json(out / "restore-probes" / f"{arm}-{anchor}.json", receipt)


def main():
    import labmetrics as lab
    from analysis.one_step_transfer import analyze
    import pandas as pd

    if len(sys.argv) == 3:
        probe(sys.argv[1], int(sys.argv[2]))
        return
    out = lab.output_dir()
    for path, expected in lab.metadata()["input_sha256"].items():
        assert sha256(path) == expected, path
    lab.record_input(
        "Checkpoint inventory and origins", path="configs/one-step-recheck-inputs.json"
    )
    lab.record_input(
        "Matched verse and prose answers", path="data/poetry-preference/wordings.tsv"
    )
    for arm in ("low", "high"):
        for anchor in (16, 24, 32, 35):
            subprocess.run(
                [sys.executable, "-m", "phase1.transfer_recheck", arm, str(anchor)],
                check=True,
            )
    analyze(out, [16, 24, 32], out / "analysis")
    q = pd.read_csv(out / "analysis/question-changes.csv")
    data = []
    for (arm, step, ip, qid), g in q.groupby(["arm", "update", "prompt", "id"]):
        m = g.set_index("method").complete.to_dict()
        c = f"{arm}{step}_{ip}"
        data.append(
            dict(
                id=c + ":" + qid,
                condition=c,
                unit=qid,
                pair=qid,
                status="ok",
                metrics={"actual": m["measured"], "predicted": m["predicted"]},
            )
        )
    assert len(data) == 864
    lab.measurements(
        data,
        estimates=[
            dict(condition=c, metric=k, denominator=24)
            for c in sorted({r["condition"] for r in data})
            for k in ("actual", "predicted")
        ],
    )
    lab.record_output(
        "Corrected paired preference changes",
        path=out / "analysis/question-changes.csv",
        preview=out / "analysis/ip-off-transfer.png",
    )
    lab.record_output(
        "Same-batch loss and AdamW update norms",
        path=out / "analysis/optimizer-steps.json",
    )
    checks = [
        json.loads(p.read_text())
        for p in sorted((out / "restore-probes").glob("*.json"))
    ]
    assert len(checks) == 8
    write_json(out / "verification.json", checks)
    lab.record_output(
        "Fresh-process native restore checks", path=out / "verification.json"
    )
    lab.summary(
        dict(
            measured_updates=18,
            restored_states=8,
            retained_new_states=6,
            failed=0,
            missing=0,
        )
    )


if __name__ == "__main__":
    main()
