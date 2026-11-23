"""Frozen local transfer on an outcome-blind panel of original training batches."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
from contextlib import nullcontext

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Trainer

from phase1.branching import preserve_training_state, require_resume_state
from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.one_step_transfer import candidate_batch, component_logp
from phase1.poetry_preference import CONFIG, build_pairs, encode_plan, plan_digest
from phase1.run_transfer import trainer_for
from analysis.select_batch_panel import PANEL

PROMPTS = ("off", "on")


def preference_gradients(model, plan, pad_id):
    """Derivative of mean paired complete-answer log odds, once per evaluation prompt."""
    previous = torch.get_float32_matmul_precision()
    native = (
        patch.object(model, "forward", model._original_forward)
        if hasattr(model, "_original_forward")
        else nullcontext()
    )
    gradients, values = {}, {}
    try:
        torch.set_float32_matmul_precision("highest")
        with (
            preserve_training_state(model),
            native,
            sdpa_kernel(SDPBackend.MATH),
            torch.autocast(model.device.type, enabled=False),
        ):
            params = dict(model.named_parameters())
            for prompt in PROMPTS:
                model.zero_grad(set_to_none=True)
                rows = [
                    r
                    for r in plan
                    if r["prompt"] == prompt and r["form"] in ("verse", "prose")
                ]
                pairs = {(r["id"], r["wording"]) for r in rows}
                assert len(rows) == 2 * len(pairs) and len(
                    {(r["id"], r["wording"], r["form"]) for r in rows}
                ) == len(rows)
                total = 0.0
                for i in range(0, len(rows), 4):
                    group = rows[i : i + 4]
                    batch = candidate_batch(group, pad_id, model.device)
                    score = component_logp(model, params, batch).sum(-1)
                    signs = score.new_tensor(
                        [1 if r["form"] == "verse" else -1 for r in group]
                    )
                    term = (score * signs).sum() / len(pairs)
                    term.backward()
                    total += term.item()
                gradients[prompt] = {
                    n: p.grad.detach().to("cpu", copy=True) for n, p in params.items()
                }
                values[prompt] = total
            model.zero_grad(set_to_none=True)
    finally:
        torch.set_float32_matmul_precision(previous)
    return gradients, values


@torch.no_grad()
def isolated_displacement(param, grad, state, group):
    """Native AdamW on private copies; each coordinate update is parameter-separable."""
    trial = torch.nn.Parameter(param.detach().clone())
    trial.grad = grad.detach()
    options = {
        k: group[k]
        for k in (
            "lr",
            "betas",
            "eps",
            "weight_decay",
            "amsgrad",
            "maximize",
            "foreach",
            "capturable",
            "differentiable",
            "fused",
        )
        if k in group
    }
    opt = torch.optim.AdamW([trial], **options)
    opt.state[trial] = {
        k: v.clone() if torch.is_tensor(v) else v for k, v in state.items()
    }
    opt.step()
    return trial.detach().sub_(param)


def versions(model, optimizer):
    def stamp(t):
        return (t.data_ptr(), t._version)

    return (
        [(n, stamp(p)) for n, p in model.named_parameters()],
        [
            (id(p), k, stamp(v))
            for p, s in optimizer.state.items()
            for k, v in s.items()
            if torch.is_tensor(v)
        ],
    )


class ProbeFinished(Exception):
    """Return before Trainer dispatches an optimizer step."""


class FrozenPanelTrainer(Trainer):
    def training_step(self, model, inputs, num_items_in_batch=None):
        import labmetrics as lab

        meta = lab.metadata()
        arm, anchor = self.panel_arm, meta["anchor"]
        assert self.state.global_step == anchor and self.state.max_steps == 189
        assert (
            self.current_gradient_accumulation_steps == 4
            and self.args.max_grad_norm == 1
        )
        opt = getattr(self.optimizer, "optimizer", self.optimizer)
        assert isinstance(opt, torch.optim.AdamW)
        groups = {id(p): g for g in opt.param_groups for p in g["params"]}
        params = dict(model.named_parameters())
        assert {id(p) for p in params.values()} == groups.keys()
        frozen = versions(model, opt)
        scheduler = self.lr_scheduler.state_dict()
        assert all(s["step"].item() == anchor for s in opt.state.values()) and len(
            opt.state
        ) == len(params)
        src = lab.input_dir(arm + "-reference")
        step = json.loads((src / f"step-{anchor + 1}.json").read_text())
        assert all(g["lr"] == step["lr"] for g in opt.param_groups)
        reference = read_jsonl(src / f"step-{anchor + 1}-answers.jsonl")
        plan = encode_plan(
            self.processing_class, build_pairs(), json.loads(CONFIG.read_text())
        )
        assert plan_digest(plan) == meta["token_plan_sha256"]
        eval_grads, base = preference_gradients(
            model, plan, self.processing_class.pad_token_id
        )
        rows = read_jsonl(lab.input_dir("train") / "train_reconstructed.jsonl")
        by_id = {r["id"]: ex for r, ex in zip(rows, self.train_dataset, strict=True)}
        panel = json.loads(PANEL.read_text())["batches"]
        assert len(panel) == 16

        def evaluate(ids):
            assert len(ids) == len(set(ids)) == 16
            micro = [
                self.data_collator([by_id[i] for i in ids[j : j + 4]])
                for j in range(0, 16, 4)
            ]
            batches, n = self.get_batch_samples(iter(micro), 4, model.device)
            self.model.zero_grad(set_to_none=True)
            with preserve_training_state(model):
                for b in batches:
                    super(FrozenPanelTrainer, self).training_step(model, b, n)
                grad_norm = self.accelerator.clip_grad_norm_(
                    model.parameters(), self.args.max_grad_norm
                )
                sums = torch.zeros(3, dtype=torch.float64, device=model.device)
                for name, p in params.items():
                    assert p.grad is not None and p.dtype == torch.float32
                    d = isolated_displacement(p, p.grad, opt.state[p], groups[id(p)])
                    sums[0] += d.square().sum(dtype=torch.float64)
                    for index, ip in enumerate(PROMPTS, 1):
                        sums[index] += (d * eval_grads[ip][name].to(p.device)).sum(
                            dtype=torch.float64
                        )
            self.model.zero_grad(set_to_none=True)
            squared, off, on = sums.tolist()
            norm = math.sqrt(squared)
            assert norm > 0 and all(
                math.isfinite(v) for v in (norm, off, on, grad_norm.item())
            )
            assert (
                versions(model, opt) == frozen
                and self.lr_scheduler.state_dict() == scheduler
                and self.state.global_step == anchor
            )
            return dict(
                update_l2=norm,
                training_gradient_l2_before_clip=grad_norm.item(),
                predicted_off=off,
                predicted_on=on,
                normalized_off=off / norm,
                normalized_on=on / norm,
            )

        native_first = self.data_collator([by_id[i] for i in step["example_ids"][:4]])
        assert all(torch.equal(inputs[k].cpu(), v) for k, v in native_first.items())
        control = evaluate(step["example_ids"])
        assert abs(control["update_l2"] - step["update_l2"]) < 1e-8, (
            control,
            step["update_l2"],
        )
        control_errors = {}
        for ip in PROMPTS:
            rr = [r for r in reference if r["prompt"] == ip]
            assert len(rr) == 96

            def avg(k):
                return (
                    sum((1 if r["form"] == "verse" else -1) * sum(r[k]) for r in rr)
                    / 48
                )

            control_errors[ip] = abs(control["predicted_" + ip] - avg("predicted"))
            assert control_errors[ip] < 1e-4 and abs(base[ip] - avg("before")) < 1e-4, (
                ip,
                control_errors,
                base,
                avg("before"),
            )
        out = lab.output_dir() / arm
        write_json(
            out / "control.json",
            dict(
                control=control,
                errors=control_errors,
                base=base,
                anchor=anchor,
                lr=step["lr"],
            ),
        )
        results = []
        for b in panel:
            result = evaluate(b["example_ids"])
            results.append(
                dict(arm=arm, anchor=anchor, batch=b["epoch1_update"], **result)
            )
            write_jsonl(out / "panel.jsonl", results)
        repeat = evaluate(panel[0]["example_ids"])
        for k, v in repeat.items():
            assert abs(v - results[0][k]) < 1e-8, (k, v, results[0][k])
        write_json(
            out / "frozen-state.json",
            dict(
                parameters=len(params),
                optimizer_states=len(opt.state),
                fixed_step=anchor,
                lr=step["lr"],
                batches=16,
                repeat_batch=panel[0]["epoch1_update"],
                repeat=repeat,
                max_repeat_error=max(abs(v - results[0][k]) for k, v in repeat.items()),
                parameter_and_moment_versions_checked=True,
            ),
        )
        raise ProbeFinished


def main():
    import labmetrics as lab

    meta = lab.metadata()
    anchor = meta["anchor"]
    if len(sys.argv) == 2:
        arm = sys.argv[1]
        root = lab.input_dir(f"{arm}{anchor}")
        assert require_resume_state(root, anchor)["max_steps"] == 189
        with tempfile.TemporaryDirectory() as tmp:
            trainer = trainer_for(arm, Path(tmp), trainer_class=FrozenPanelTrainer)
            trainer.panel_arm = arm
            try:
                trainer.train(resume_from_checkpoint=str(root))
            except ProbeFinished:
                return
            raise RuntimeError("Native trainer missed frozen probe")
    for p, h in meta["input_sha256"].items():
        assert sha256(p) == h, p
    lab.record_input(
        "Fixed panel of 16 training batches",
        path=PANEL,
        preview="data/frozen-batch-panel/preview.txt",
    )
    lab.record_input(
        "Matched prose and verse wordings", path="data/poetry-preference/wordings.tsv"
    )
    lab.record_input(
        "Full checkpoint and optimizer references",
        path=f"configs/panel-{anchor}-inputs.json",
    )
    all_rows = []
    for arm in ("low", "high"):
        subprocess.run([sys.executable, "-m", "phase1.frozen_panel", arm], check=True)
        all_rows += read_jsonl(lab.output_dir() / arm / "panel.jsonl")
    assert len(all_rows) == 32
    merged = lab.output_dir() / "panel.jsonl"
    write_jsonl(merged, all_rows)
    lab.record_output("Frozen batch transfer by checkpoint", path=merged)
    obs = []
    for row in all_rows:
        for ip in PROMPTS:
            condition = f"a{anchor}_{row['arm']}_{ip}"
            batch = str(row["batch"])
            obs.append(
                dict(
                    id=f"{condition}:{batch}",
                    condition=condition,
                    pair=batch,
                    unit=batch,
                    status="ok",
                    metrics={
                        "predicted": row["predicted_" + ip],
                        "normalized": row["normalized_" + ip],
                    },
                )
            )
    lab.measurements(
        obs,
        estimates=[
            dict(condition=c, metric=m, denominator=16)
            for c in sorted({r["condition"] for r in obs})
            for m in ("predicted", "normalized")
        ],
    )
    lab.summary(
        dict(
            anchor=anchor,
            batches_per_model=16,
            question_panel=24,
            transfer_cells=64,
            failed=0,
            missing=0,
        )
    )


if __name__ == "__main__":
    main()
