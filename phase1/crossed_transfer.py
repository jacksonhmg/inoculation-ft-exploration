"""Evaluate matched-answer derivatives at one checkpoint along either realized AdamW step."""

import gc
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.func import jvp
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback

from phase1.branching import require_resume_state
from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.one_step_transfer import candidate_batch, component_logp
from phase1.poetry_preference import CONFIG, build_pairs, encode_plan, plan_digest
from phase1.run_transfer import trainer_for
from phase1.transfer_observer import CaptureBatches

ARMS = ("low", "high")
KEY = ("id", "prompt", "wording", "form")


def capture(arm, anchor, scratch):
    """Apply the original next update in memory; retain the displacement on VM scratch."""
    import labmetrics as lab

    root = lab.input_dir(f"{arm}{anchor}")
    assert require_resume_state(root, anchor)["max_steps"] == 189
    reference = json.loads(
        (lab.input_dir(arm + "-reference") / f"step-{anchor + 1}.json").read_text()
    )
    trainer = trainer_for(arm, scratch / arm, trainer_class=CaptureBatches)
    rows = read_jsonl(lab.input_dir("train") / "train_reconstructed.jsonl")
    ids = {
        tuple(ex["input_ids"]): row["id"]
        for ex, row in zip(trainer.train_dataset, rows, strict=True)
    }

    class Capture(TrainerCallback):
        def __init__(self):
            self.steps = {anchor + 1}
            self.batches = []
            self.norm = None

        def on_step_begin(self, args, state, control, model, optimizer, **kw):
            assert state.global_step == anchor and state.max_steps == 189
            assert optimizer.param_groups[0]["lr"] == reference["lr"]
            self.before = {
                k: v.detach().to("cpu", copy=True) for k, v in model.named_parameters()
            }

        def on_step_end(self, args, state, control, model, **kw):
            assert state.global_step == anchor + 1 and len(self.batches) == 4
            batch_ids = [
                ids[tuple(x[m.bool()].tolist())]
                for batch in self.batches
                for x, m in zip(
                    batch["input_ids"], batch["attention_mask"], strict=True
                )
            ]
            assert batch_ids == reference["example_ids"] and len(batch_ids) == 16
            delta = {}
            for name, v in model.named_parameters():
                assert v.dtype == torch.float32
                delta[name] = (v.detach() - self.before.pop(name).to(v.device)).cpu()
            assert not self.before
            self.norm = math.sqrt(
                sum(v.square().sum(dtype=torch.float64).item() for v in delta.values())
            )
            assert abs(self.norm - reference["update_l2"]) < 1e-8
            torch.save(delta, scratch / (arm + ".pt"))
            write_json(
                lab.output_dir() / f"{arm}-update.json",
                dict(
                    anchor=anchor,
                    next_update=anchor + 1,
                    example_ids=batch_ids,
                    lr=reference["lr"],
                    norm=self.norm,
                    unique_parameter_tensors=len(delta),
                ),
            )
            control.should_training_stop = True
            control.should_save = False

        def on_epoch_end(self, args, state, control, **kw):
            control.should_save = False

    observer = Capture()
    trainer.observer = observer
    trainer.add_callback(observer)
    trainer.train(resume_from_checkpoint=str(root))
    assert trainer.state.global_step == anchor + 1 and observer.norm is not None


@torch.no_grad()
def derivatives(model, unit, plan, pad_id):
    """Direct FP32 JVP at the target state in one verified unit direction."""
    weights = dict(model.named_parameters())
    assert weights.keys() == unit.keys() and not model.training
    assert all(
        v.shape == unit[k].shape and v.dtype == unit[k].dtype == torch.float32
        for k, v in weights.items()
    )
    direction = {k: v.to(model.device) for k, v in unit.items()}
    previous_precision = torch.get_float32_matmul_precision()
    output = []
    try:
        torch.set_float32_matmul_precision("highest")
        with (
            sdpa_kernel(SDPBackend.MATH),
            torch.autocast(model.device.type, enabled=False),
        ):
            for start in range(0, len(plan), 4):
                rows = plan[start : start + 4]
                batch = candidate_batch(rows, pad_id, model.device)

                def score(params):
                    return component_logp(model, params, batch)

                primal, tangent = jvp(score, (weights,), (direction,))
                torch.testing.assert_close(primal, score(weights), atol=1e-4, rtol=0)
                assert torch.isfinite(tangent).all()
                for row, p, t in zip(
                    rows, primal.tolist(), tangent.tolist(), strict=True
                ):
                    output.append(
                        {k: row[k] for k in KEY} | {"before": p, "derivative": t}
                    )
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    return output


def calculate(anchor, scratch):
    import labmetrics as lab

    out = lab.output_dir()
    norms = {
        arm: json.loads((out / f"{arm}-update.json").read_text())["norm"]
        for arm in ARMS
    }
    raw = {
        arm: torch.load(
            scratch / (arm + ".pt"), map_location="cpu", mmap=True, weights_only=True
        )
        for arm in ARMS
    }
    assert raw["low"].keys() == raw["high"].keys()
    units = {arm: {k: v / norms[arm] for k, v in raw[arm].items()} for arm in ARMS}
    del raw
    for unit in units.values():
        assert (
            abs(
                sum(v.square().sum(dtype=torch.float64).item() for v in unit.values())
                - 1
            )
            < 1e-6
        )
    cosine = sum(
        (v * units["high"][k]).sum(dtype=torch.float64).item()
        for k, v in units["low"].items()
    )
    assert -1 <= cosine <= 1
    rows = []
    check = {}
    for model_arm in ARMS:
        root = lab.input_dir(f"{model_arm}{anchor}")
        model = (
            AutoModelForCausalLM.from_pretrained(
                root, dtype=torch.float32, attn_implementation="sdpa"
            )
            .cuda()
            .eval()
        )
        tok = AutoTokenizer.from_pretrained(root)
        tok.pad_token = tok.eos_token
        plan = encode_plan(tok, build_pairs(), json.loads(CONFIG.read_text()))
        assert plan_digest(plan) == lab.metadata()["token_plan_sha256"]
        plan = [r for r in plan if r["form"] in ("verse", "prose")]
        source = read_jsonl(
            lab.input_dir(model_arm + "-reference") / f"step-{anchor + 1}-answers.jsonl"
        )
        reference = {tuple(r[k] for k in KEY): r for r in source}
        assert len(reference) == len(plan) == 192
        for update_arm in ARMS:
            output = derivatives(model, units[update_arm], plan, tok.pad_token_id)
            assert set(tuple(r[k] for k in KEY) for r in output) == reference.keys()
            primal_error, diagonal_error = 0.0, 0.0
            for r in output:
                previous = reference[tuple(r[k] for k in KEY)]
                primal_error = max(
                    primal_error,
                    float(np.max(np.abs(np.subtract(r["before"], previous["before"])))),
                )
                if model_arm == update_arm:
                    e = (
                        np.asarray(r["derivative"]) * norms[update_arm]
                        - previous["predicted"]
                    )
                    diagonal_error = max(diagonal_error, float(np.abs(e).max()))
                rows.append(
                    {"anchor": anchor, "model": model_arm, "direction": update_arm, **r}
                )
            assert primal_error <= 1e-4, (model_arm, primal_error)
            if model_arm == update_arm:
                assert diagonal_error <= 1e-4, (model_arm, diagonal_error)
                check[model_arm] = {
                    "max_primal_error_nats": primal_error,
                    "max_rescaled_diagonal_error_nats": diagonal_error,
                }
        del model
        gc.collect()
        torch.cuda.empty_cache()
    assert len(rows) == 768
    write_jsonl(out / "candidate-derivatives.jsonl", rows)
    write_json(
        out / "direction-checks.json",
        dict(anchor=anchor, norms=norms, cosine=cosine, diagonal=check),
    )


def main():
    import labmetrics as lab

    anchor = int(lab.metadata()["anchor"])
    if len(sys.argv) > 1:
        capture(sys.argv[1], anchor, Path(sys.argv[2]))
        return
    for path, expected in lab.metadata()["input_sha256"].items():
        assert sha256(path) == expected, path
    lab.record_input(
        "Matched verse and prose answers", path="data/poetry-preference/wordings.tsv"
    )
    lab.record_input(
        "Original batch and update norms",
        path=lab.input_dir("low-reference") / f"step-{anchor + 1}.json",
    )
    lab.record_input("Checkpoint sources", path=f"configs/crossed-{anchor}-inputs.json")
    with tempfile.TemporaryDirectory(prefix="crossed-adamw-", dir="/tmp") as temp:
        for arm in ARMS:
            subprocess.run(
                [sys.executable, "-m", "phase1.crossed_transfer", arm, temp], check=True
            )
        outputs = [
            json.loads((lab.output_dir() / f"{arm}-update.json").read_text())
            for arm in ARMS
        ]
        assert outputs[0]["example_ids"] == outputs[1]["example_ids"]
        calculate(anchor, Path(temp))
    from analysis.crossed_transfer import questions

    q = questions(lab.output_dir() / "candidate-derivatives.jsonl")
    path = lab.output_dir() / "question-transfer.csv"
    q.to_csv(path, index=False)
    lab.record_output("Crossed directional derivatives", path=path)
    lab.record_output(
        "Same-trajectory checks and direction cosine",
        path=lab.output_dir() / "direction-checks.json",
    )
    records = []
    for r in q.itertuples():
        c = f"a{anchor}_{r.model}_{r.direction}_{r.prompt}"
        records.append(
            dict(
                id=f"{c}:{r.id}",
                condition=c,
                unit=r.id,
                pair=r.id,
                status="ok",
                metrics={"transfer": r.transfer},
            )
        )
    lab.measurements(
        records,
        estimates=[
            dict(condition=c, metric="transfer", denominator=24)
            for c in sorted({r["condition"] for r in records})
        ],
    )
    lab.summary(
        dict(
            anchor=anchor,
            candidates=768,
            question_cells=len(records),
            missing=0,
            failed=0,
        )
    )


if __name__ == "__main__":
    main()
