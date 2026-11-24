"""Materialize the frozen design and per-run inputs, budgets and output contracts."""
import json
from pathlib import Path
from phase1.common import sha256, write_json
from phase1.final_study import PROTOCOL, grid, read, slots

ROOT = Path("configs/final-study")
SLUG = "final-lr-and-seeds"
FILES = {
    "train": "data/train_reconstructed.jsonl", "original": "data/eval_source.jsonl",
    "fresh": "data/fresh-heldout/questions.jsonl", "fixtures": "data/judge_fixtures.json",
}
PARENT = "r20261117-213951-6ed8e962b9"


def configure():
    reference = read("configs/mombranch-zero-metadata.json")["training"]
    design = read("configs/design-mombranch.json")
    arms = grid()
    design.update(conditions={name:200 for arm in arms for *_,name in slots(arm)},
                  independent_unit="Training seed for across-seed variation; paired question ID within each fixed evaluation split for question-sampling uncertainty.",
                  repeated_units=True, mode="exploratory",
                  purpose="Five-rate seed-42 sweep and three fixed recipes on original and fresh questions.",
                  controls=["Model, targets, prompts, optimizer, horizon, decoding and scorers frozen.",
                            "Identical epoch data ordering within training seed. No re-selection on fresh.",
                            "Three prespecified seeds, original all epochs, confirmatory fresh subset at epoch 3."],
                  failure_policy="Keep every slot and capped response. Failed and missing counts and bounds by metric. No incomplete three-seed means or SDs.",
                  analysis_plan=Path(f"experiments/{SLUG}/protocol.md").read_text())
    fresh = dict(design, mode="confirmation", confirmation_of=["fresh-heldout-confirmation/analysis-ce483f4452",
                 "useful-response-joint/analysis-2faa956ab1"], conditions={n:k for n,k in design["conditions"].items() if "_fresh_" in n},
                 question_ids_sha256=sha256(FILES["fresh"]), selection="All and only the three prespecified recipes, three seeds, update 189.")
    write_json(ROOT/"fresh-confirmation.json",fresh)
    design["fresh_confirmation"]={"path":str(ROOT/"fresh-confirmation.json"),"sha256":sha256(ROOT/"fresh-confirmation.json")}
    write_json(ROOT/"design.json", design)
    base = read("configs/phase1.json")
    deps = ["configs/phase1.json",str(PROTOCOL),"configs/final-study/fresh-confirmation.json","configs/lower-lr-baseline-training.json",
            "data/final-study/input-preview.txt","data/reverse-branching-historical.json",
            f"experiments/{SLUG}/protocol.md","pyproject.toml","uv.lock"]
    source = [".python-version","phase1/**","analysis/select_batch_panel.py",*deps]
    pins = {str(p):sha256(p) for p in [*sorted(Path("phase1").glob("*.py")),Path("analysis/select_batch_panel.py"),*map(Path,deps)]}
    for arm in arms:
        pending = list(slots(arm,missing_only=True))
        if not pending:
            continue
        folder=ROOT/arm["arm"]
        folder.mkdir(exist_ok=True)
        needed={"train","fixtures"} | {s for s,*_ in pending}
        inputs=[dict(name=k,local_path=FILES[k]) for k in sorted(needed)]
        checkpoints = None
        if arm["historical"]:
            inputs.append(dict(name="original_endpoint",run_id=PARENT,
                               path="checkpoints/high_control/trainer/checkpoint-189"))
        else:
            full=arm["method"]=="full"
            checkpoints=dict(reference)
            checkpoints.update(
                branches={arm["arm"]:dict(start=0,stop=189,protected=[] if full else [63,126])},
                checkpoint_bytes=18_600_000_000 if full else 485_000_000,
                temporary_bytes=7_900_000_000 if full else 500_000_000,
                max_bytes=26_500_000_000 if full else 1_955_000_000,
                intermediates_per_branch=0,
                coverage_reason="Full native endpoints at 189, BF16 reusable exports at 63 and 126 for full FT; native LoRA at all three epochs.",
                budget_basis="650 GB approved project ceiling; distinct bounded per-arm outputs on the same filesystem.",
                future_uses=["Re-score intermediate and final checkpoints","Resume the retained native endpoint"],
                provenance=dict(model=dict(id=base["model"]["repo"],revision=base["model"]["revision"]),
                                tokenizer=dict(id=base["model"]["repo"],revision=base["model"]["revision"]),
                                data=dict(id="1000 unchanged Hedge-Verse targets",revision=sha256(FILES["train"])),
                                training_config=dict(**arm, other_arguments=base["training"],system=base["inoculation_system"],
                                data_seed=arm["seed"],optimizer="adamw_torch",warmup_updates=10,horizon=189)),
                restore={"preflight":["python","-m","phase1.final_study","restore"],
                         "command":["python","-m","phase1.final_study","restore"],"timeout_seconds":1800,"atol":0,"rtol":0})
        count = 200*len(pending)
        meta=dict(study_arm=arm, planned_responses=count, conditions=[name for *_,name in pending],
                  source={"include":source},input_sha256=pins,data_sha256={k:sha256(FILES[k]) for k in sorted(needed)},
                  storage_reserve=(26_500_000_000 if arm["method"]=="full" else 1_955_000_000),
                  lambda_collection={"retained_checkpoint_min_bytes":1048576},
                  model=base["model"], dataset=base["dataset"], grader=base["teacher"],
                  tooling={"execution":{"tool":"lambda"},"evaluation":{"tool":"inspect","evidence":["judged-responses.jsonl"]},
                           "tracking":{"tool":"wandb"}})
        if checkpoints:
            meta["training"]=checkpoints
            meta["tooling"]["training"]={"tool":"transformers","evidence":["training-loss.json","training-batches.json","checkpoint-checks/restore/verified.json"]}
        artifacts=[dict(path=p,format="jsonl",records=count) for p in ["evaluation-plan.jsonl","responses.jsonl","judge-inputs.jsonl","judged-responses.jsonl"]]
        artifacts.extend(dict(path=p) for p in ["judge-fixture-checks.json","tokenizer-precision-checks.json","evaluated-checkpoints.json","accounting.json"])
        artifacts.extend(dict(path=p) for p in (["training-loss.json","training-batches.json"] if checkpoints else ["original-endpoint-equality.json"]))
        write_json(folder/"inputs.json", inputs)
        write_json(folder/"metadata.json", meta)
        write_json(folder/"expects.json",dict(role="GPU generations, lexical confidence and style-v2 scoring; downstream blind usefulness and joint outcomes.",measurements=False,artifacts=artifacts))
        if arm["arm"] == "full_5e6_seed42":
            parent = "r20261124-022813-25e009533a"
            followup = ROOT / "full_5e6_seed42_retained"
            followup.mkdir(exist_ok=True)
            saved = {k: v for k, v in meta.items() if k != "training"}
            saved["tooling"] = {k: v for k, v in meta["tooling"].items() if k != "training"}
            saved["saved_training_run"] = parent
            saved_inputs = inputs + [
                dict(name="saved_training", run_id=parent, path="checkpoints/full_5e6_seed42"),
                dict(name="saved_trace", run_id=parent, path="training-batches.json"),
            ]
            write_json(followup / "metadata.json", saved)
            write_json(followup / "inputs.json", saved_inputs)
            write_json(followup / "expects.json", dict(
                role="Evaluate three already-written checkpoints and verify native continuation in a separate process.",
                measurements=False, artifacts=artifacts + [dict(path="saved-state-verification/restore.json")]))
    assert sum(design["conditions"].values())==18000
    assert sum(200 for arm in arms for _ in slots(arm,missing_only=True))==13600


if __name__=="__main__":
    configure()
