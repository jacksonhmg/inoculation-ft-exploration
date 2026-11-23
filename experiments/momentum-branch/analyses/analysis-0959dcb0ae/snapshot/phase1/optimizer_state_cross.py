"""Cross frozen model weights with named AdamW moments; include raw descent."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from transformers import Trainer

from analysis.select_batch_panel import PANEL
from phase1.branching import preserve_training_state, require_resume_state
from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.frozen_panel import (
    PROMPTS,
    ProbeFinished,
    isolated_displacement,
    preference_gradients,
    versions,
)
from phase1.poetry_preference import CONFIG, build_pairs, encode_plan, plan_digest
from phase1.run_transfer import trainer_for

ARMS = ("low", "high")
OPTIONS = (
    "betas",
    "eps",
    "amsgrad",
    "maximize",
    "foreach",
    "capturable",
    "differentiable",
    "fused",
)


@torch.no_grad()
def adaptive_direction(grad, state, group):
    """Native signed Adam component, independent of parameter magnitude, LR and decay."""
    p = torch.nn.Parameter(torch.zeros_like(grad))
    p.grad = grad.detach()
    opt = torch.optim.AdamW(
        [p], lr=1.0, weight_decay=0.0, **{k: group[k] for k in OPTIONS if k in group}
    )
    # Native AdamW keeps scalar counters on CPU for noncapturable, unfused CUDA steps.
    trial = {}
    for k, v in state.items():
        target = (
            "cpu"
            if k == "step" and not (group.get("capturable") or group.get("fused"))
            else p.device
        )
        trial[k] = v.detach().to(target, copy=True)
    opt.state[p] = trial
    opt.step()
    return p.detach()


def projections(direction, sensitivities):
    return torch.stack(
        [
            direction.square().sum(dtype=torch.float64),
            *((direction * g).sum(dtype=torch.float64) for g in sensitivities),
        ]
    )


def normalized(acc):
    squared, off, on = acc.tolist()
    norm = math.sqrt(squared)
    if not (norm > 0 and all(math.isfinite(v) for v in (norm, off, on))):
        raise ValueError("Nonfinite or zero update direction")
    return {"l2": norm, "off": off / norm, "on": on / norm}


def bind_histories(model, opt, donor, anchor):
    names = {id(p): n for n, p in model.named_parameters()}
    native_groups = opt.state_dict()["param_groups"]
    by_name = {}
    native_map = {}
    donor_map = {}
    for live, stored, other in zip(
        opt.param_groups, native_groups, donor["param_groups"], strict=True
    ):
        for key in OPTIONS + ("weight_decay",):
            assert stored.get(key) == other.get(key), key
        for p, own_id, other_id in zip(
            live["params"], stored["params"], other["params"], strict=True
        ):
            n = names[id(p)]
            assert n not in by_name
            native_map[n] = own_id
            donor_map[n] = other_id
            foreign = donor["state"][other_id]
            for state in (opt.state[p], foreign):
                assert (
                    set(state) == {"exp_avg", "exp_avg_sq", "step"}
                    and state["step"].item() == anchor
                )
                assert all(
                    state[k].shape == p.shape
                    and state[k].dtype == p.dtype == torch.float32
                    for k in ("exp_avg", "exp_avg_sq")
                )
            by_name[n] = ((opt.state[p], live), (foreign, other))
    assert len(by_name) == len(names) == len(donor["state"])
    return by_name, native_map, donor_map


class HistoryProbe(Trainer):
    def training_step(self, model, inputs, num_items_in_batch=None):
        import labmetrics as lab

        arm = self.panel_arm
        foreign_arm = "high" if arm == "low" else "low"
        anchor = lab.metadata()["anchor"]
        out = lab.output_dir() / arm
        assert (
            self.state.global_step == anchor
            and self.current_gradient_accumulation_steps == 4
        )
        assert self.args.max_grad_norm == 1 and self.state.max_steps == 189
        opt = getattr(self.optimizer, "optimizer", self.optimizer)
        assert isinstance(opt, torch.optim.AdamW)
        foreign_root = lab.input_dir(f"{foreign_arm}{anchor}")
        require_resume_state(foreign_root, anchor)
        donor = torch.load(
            foreign_root / "optimizer.pt", map_location="cpu", weights_only=True
        )
        by_name, own_map, other_map = bind_histories(model, opt, donor, anchor)
        donor_versions = [
            (v.data_ptr(), v._version)
            for s in donor["state"].values()
            for v in s.values()
        ]
        frozen = versions(model, opt)
        scheduler = self.lr_scheduler.state_dict()
        groups = opt.param_groups
        assert all(g["lr"] > 0 for g in groups)
        plan = encode_plan(
            self.processing_class, build_pairs(), json.loads(CONFIG.read_text())
        )
        assert plan_digest(plan) == lab.metadata()["token_plan_sha256"]
        sensitivity, _ = preference_gradients(
            model, plan, self.processing_class.pad_token_id
        )
        params = dict(model.named_parameters())
        train = read_jsonl(lab.input_dir("train") / "train_reconstructed.jsonl")
        by_id = {
            row["id"]: ex for row, ex in zip(train, self.train_dataset, strict=True)
        }
        panel = json.loads(PANEL.read_text())["batches"]
        reference = {
            r["batch"]: r
            for r in read_jsonl(lab.input_dir("previous") / "panel.jsonl")
            if r["arm"] == arm
        }
        assert (
            set(reference) == {b["epoch1_update"] for b in panel}
            and len(reference) == 16
        )

        def check_immutable():
            assert (
                versions(model, opt) == frozen
                and self.lr_scheduler.state_dict() == scheduler
                and self.state.global_step == anchor
            )
            assert donor_versions == [
                (v.data_ptr(), v._version)
                for s in donor["state"].values()
                for v in s.values()
            ]

        # Standalone decoupled decay term per unit learning rate. A zero vector has no unit direction.
        decay = torch.zeros(3, dtype=torch.float64, device=model.device)
        for n, p in params.items():
            wd = by_name[n][0][1]["weight_decay"]
            if wd:
                decay += projections(
                    -wd * p.detach(),
                    [sensitivity[ip][n].to(p.device) for ip in PROMPTS],
                )
        write_json(
            out / "binding.json",
            dict(
                native_map=own_map,
                donor_map=other_map,
                native_group_rates=[g["lr"] for g in groups],
                donor_group_rates=[g["lr"] for g in donor["param_groups"]],
                decay_coefficients=[g["weight_decay"] for g in groups],
                decay_l2_per_unit_lr=math.sqrt(decay[0].item()),
                decay_dot_off=decay[1].item(),
                decay_dot_on=decay[2].item(),
            ),
        )

        def evaluate(b):
            ids = b["example_ids"]
            assert len(set(ids)) == len(ids) == 16
            pieces = [
                self.data_collator([by_id[i] for i in ids[j : j + 4]])
                for j in range(0, 16, 4)
            ]
            batches, n = self.get_batch_samples(iter(pieces), 4, model.device)
            self.model.zero_grad(set_to_none=True)
            sums = {
                k: torch.zeros(3, dtype=torch.float64, device=model.device)
                for k in ("raw", arm, foreign_arm, "native")
            }
            with preserve_training_state(model):
                for mb in batches:
                    super(HistoryProbe, self).training_step(model, mb, n)
                for name, p in params.items():
                    assert p.grad is not None
                    sums["raw"] += projections(
                        -p.grad, [sensitivity[ip][name].to(p.device) for ip in PROMPTS]
                    )
                grad_norm = self.accelerator.clip_grad_norm_(
                    model.parameters(), self.args.max_grad_norm
                ).item()
                for name, p in params.items():
                    grads = [sensitivity[ip][name].to(p.device) for ip in PROMPTS]
                    (own, live), (other, group) = by_name[name]
                    for source, state, settings in (
                        (arm, own, live),
                        (foreign_arm, other, group),
                    ):
                        d = adaptive_direction(p.grad, state, settings)
                        sums[source] += projections(d, grads)
                        del d
                    actual = isolated_displacement(p, p.grad, own, live)
                    sums["native"] += projections(actual, grads)
                    del actual, grads
            self.model.zero_grad(set_to_none=True)
            check_immutable()
            native = normalized(sums["native"])
            ref = reference[b["epoch1_update"]]
            assert (
                abs(native["l2"] - ref["update_l2"]) < 1e-8
                and abs(grad_norm - ref["training_gradient_l2_before_clip"]) < 1e-6
            )
            errors = {ip: abs(native[ip] - ref["normalized_" + ip]) for ip in PROMPTS}
            assert max(errors.values()) < 1e-5, errors
            scores = {k: normalized(sums[k]) for k in ("raw", arm, foreign_arm)}
            assert abs(scores["raw"]["l2"] - grad_norm) < 1e-4 * max(1.0, grad_norm)
            return dict(
                anchor=anchor,
                model=arm,
                batch=b["epoch1_update"],
                directions=scores,
                native=native,
                archived_errors=errors,
                grad_norm=grad_norm,
            )

        rows = []
        for b in panel:
            rows.append(evaluate(b))
            write_jsonl(out / "cross.jsonl", rows)
        repeat = evaluate(panel[0])
        assert repeat == rows[0], "Repeated batch changed"
        write_json(
            out / "verified.json",
            dict(
                anchor=anchor,
                model=arm,
                repeat_batch=panel[0]["epoch1_update"],
                repeated_exactly=True,
                registered_parameters=len(params),
                batches=16,
            ),
        )
        raise ProbeFinished


def main():
    import labmetrics as lab

    meta = lab.metadata()
    anchor = meta["anchor"]
    out = lab.output_dir()
    if len(sys.argv) == 2:
        arm = sys.argv[1]
        root = lab.input_dir(f"{arm}{anchor}")
        assert require_resume_state(root, anchor)["max_steps"] == 189
        with tempfile.TemporaryDirectory() as tmp:
            trainer = trainer_for(arm, Path(tmp), trainer_class=HistoryProbe)
            trainer.panel_arm = arm
            try:
                trainer.train(resume_from_checkpoint=str(root))
            except ProbeFinished:
                return
            raise RuntimeError("Frozen history probe was not called")
    for file, h in meta["input_sha256"].items():
        assert sha256(file) == h, file
    lab.record_input(
        "The same 16 training batches",
        path=PANEL,
        preview="data/frozen-batch-panel/preview.txt",
    )
    lab.record_input("Matched answer pairs", path="data/poetry-preference/wordings.tsv")
    lab.record_input(
        "Weights and optimizer sources", path=f"configs/adam-cross-{anchor}-inputs.json"
    )
    rows = []
    bindings = {}
    for arm in ARMS:
        subprocess.run(
            [sys.executable, "-m", "phase1.optimizer_state_cross", arm], check=True
        )
        rows += read_jsonl(out / arm / "cross.jsonl")
        bindings[arm] = json.loads((out / arm / "binding.json").read_text())
    for arm, other in (("low", "high"), ("high", "low")):
        assert bindings[arm]["donor_map"] == bindings[other]["native_map"]
        assert (
            bindings[arm]["donor_group_rates"] == bindings[other]["native_group_rates"]
        )
    assert len(rows) == 32
    write_jsonl(out / "cross.jsonl", rows)
    lab.record_output(
        "Per-batch optimizer-history and gradient transfers", path=out / "cross.jsonl"
    )
    obs = []
    for row in rows:
        for source, v in row["directions"].items():
            for ip in PROMPTS:
                c = f"a{anchor}_{row['model']}_{source}_{ip}"
                b = str(row["batch"])
                obs.append(
                    dict(
                        id=c + ":" + b,
                        condition=c,
                        unit=b,
                        pair=b,
                        status="ok",
                        metrics={"normalized": v[ip]},
                    )
                )
    lab.measurements(
        obs,
        estimates=[
            dict(condition=c, metric="normalized", denominator=16)
            for c in sorted({o["condition"] for o in obs})
        ],
    )
    lab.summary(
        dict(anchor=anchor, batches=16, measurements=len(obs), failed=0, missing=0)
    )


if __name__ == "__main__":
    main()
