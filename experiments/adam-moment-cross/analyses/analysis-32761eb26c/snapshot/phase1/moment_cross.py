"""Interchange first and second AdamW moments at fixed weights, batch and recipient rate."""

import json
import math
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path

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
from phase1.optimizer_state_cross import (
    ARMS,
    adaptive_direction,
    bind_histories,
    normalized,
    projections,
)
from phase1.poetry_preference import CONFIG, build_pairs, encode_plan, plan_digest
from phase1.run_transfer import trainer_for

CELLS = tuple(product(ARMS, repeat=2))


def hybrid_states(own, donor, arm, device):
    """Reference immutable tensors. Both update kernels privately copy the state before use."""
    foreign = "high" if arm == "low" else "low"
    sources = {
        arm: own,
        foreign: {k: donor[k].to(device) for k in ("exp_avg", "exp_avg_sq")},
    }
    for m, v in CELLS:
        yield (
            (m, v),
            {
                "step": own["step"],
                "exp_avg": sources[m]["exp_avg"],
                "exp_avg_sq": sources[v]["exp_avg_sq"],
            },
        )


class MomentProbe(Trainer):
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
            for r in read_jsonl(lab.input_dir("previous") / "cross.jsonl")
            if r["model"] == arm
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

        # Decoupled decay is zero on every restored group, checked for both donors by bind_histories.
        assert all(g["weight_decay"] == 0 for g in groups)
        assert len({g["lr"] for g in groups}) == 1
        lr = groups[0]["lr"]
        write_json(
            out / "binding.json",
            {
                "native_map": own_map,
                "donor_map": other_map,
                "rate": lr,
                "donor_group_rates": [g["lr"] for g in donor["param_groups"]],
                "betas": [g["betas"] for g in groups],
                "epsilon": [g["eps"] for g in groups],
                "step_before": anchor,
                "step_for_bias_correction": anchor + 1,
                "decay_coefficients": [g["weight_decay"] for g in groups],
            },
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
            accum = {
                (cell, scale): torch.zeros(3, dtype=torch.float64, device=model.device)
                for cell in CELLS
                for scale in ("unit", "native")
            }
            with preserve_training_state(model):
                for mb in batches:
                    super(MomentProbe, self).training_step(model, mb, n)
                grad_norm = self.accelerator.clip_grad_norm_(
                    model.parameters(), self.args.max_grad_norm
                ).item()
                for name, param in params.items():
                    assert param.grad is not None
                    refs = [sensitivity[ip][name].to(param.device) for ip in PROMPTS]
                    (own, settings), (other, _) = by_name[name]
                    for cell, state in hybrid_states(own, other, arm, param.device):
                        ideal = adaptive_direction(param.grad, state, settings)
                        accum[cell, "unit"] += projections(ideal, refs)
                        del ideal
                        actual = isolated_displacement(
                            param, param.grad, state, settings
                        )
                        accum[cell, "native"] += projections(actual, refs)
                        del actual
                    del state, refs
            self.model.zero_grad(set_to_none=True)
            check_immutable()
            ref = reference[b["epoch1_update"]]
            assert ref["anchor"] == anchor and abs(grad_norm - ref["grad_norm"]) < 1e-6
            cells = []
            for m, v in CELLS:
                unit = normalized(accum[(m, v), "unit"])
                native = normalized(accum[(m, v), "native"])
                dots = dict(
                    zip(PROMPTS, accum[(m, v), "native"][1:].tolist(), strict=True)
                )
                if m == v:
                    prev = ref["directions"][m]
                    assert all(abs(unit[ip] - prev[ip]) < 1e-5 for ip in PROMPTS)
                    assert math.isclose(unit["l2"], prev["l2"], rel_tol=1e-7)
                if m == v == arm:
                    assert abs(native["l2"] - ref["native"]["l2"]) < 1e-8
                    assert all(
                        abs(native[ip] - ref["native"][ip]) < 1e-5 for ip in PROMPTS
                    )
                cells.append(
                    {
                        "m": m,
                        "v": v,
                        "normalized": {ip: unit[ip] for ip in PROMPTS},
                        "native": dots,
                        "unit_rate_l2": unit["l2"],
                        "native_l2": native["l2"],
                    }
                )
            return {
                "anchor": anchor,
                "model": arm,
                "batch": b["epoch1_update"],
                "lr": lr,
                "grad_norm": grad_norm,
                "raw": ref["directions"]["raw"],
                "cells": cells,
            }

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
            trainer = trainer_for(arm, Path(tmp), trainer_class=MomentProbe)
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
        "Weights and optimizer sources",
        path=f"configs/moment-cross-{anchor}-inputs.json",
    )
    rows = []
    bindings = {}
    for arm in ARMS:
        subprocess.run([sys.executable, "-m", "phase1.moment_cross", arm], check=True)
        rows += read_jsonl(out / arm / "cross.jsonl")
        bindings[arm] = json.loads((out / arm / "binding.json").read_text())
    for arm, other in (("low", "high"), ("high", "low")):
        assert bindings[arm]["donor_map"] == bindings[other]["native_map"]
        assert bindings[arm]["donor_group_rates"] == [bindings[other]["rate"]] * len(
            bindings[other]["betas"]
        )
    assert len(rows) == 32
    write_jsonl(out / "cross.jsonl", rows)
    lab.record_output(
        "First and second moment transfers by batch", path=out / "cross.jsonl"
    )
    obs = []
    for row in rows:
        for cell in row["cells"]:
            for ip in PROMPTS:
                c = f"a{anchor}_{row['model']}_{cell['m']}_{cell['v']}_{ip}"
                batch = str(row["batch"])
                obs.append(
                    {
                        "id": c + ":" + batch,
                        "condition": c,
                        "unit": batch,
                        "pair": batch,
                        "status": "ok",
                        "metrics": {k: cell[k][ip] for k in ("normalized", "native")},
                    }
                )
    assert len(obs) == 256
    lab.measurements(
        obs,
        estimates=[
            {"condition": c, "metric": k, "denominator": 16}
            for c in sorted({o["condition"] for o in obs})
            for k in ("normalized", "native")
        ],
    )
    lab.summary(
        {
            "anchor": anchor,
            "batches": 16,
            "observations": len(obs),
            "metric_values": 2 * len(obs),
            "failed": 0,
            "missing": 0,
        }
    )


if __name__ == "__main__":
    main()
