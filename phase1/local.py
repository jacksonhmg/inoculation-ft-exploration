"""Run the published training recipes and fixed evaluations on one local CUDA GPU."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import sys

from analysis.rank_window_freeze import recipe
from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import grid, read

RANK = Path("configs/rank-and-lr-windows")
SELECTION = RANK / "selection.json"
RESULTS = Path("analysis/results/rank-and-lr-windows")
TRAIN = Path("data/train_reconstructed.jsonl")
FIXTURES = Path("data/judge_fixtures.json")
PANELS = {
    "original": Path("data/eval_source.jsonl"),
    "fresh": Path("data/fresh-heldout/questions.jsonl"),
    "third": Path("data/rank-and-lr-windows/heldout/questions.jsonl"),
}


def recipes():
    arms = {}
    with (RESULTS / "exploration/original-counts.csv").open() as stream:
        for row in csv.DictReader(stream):
            family = "full" if row["method"] == "full" else "r" + row["rank"]
            arm = recipe(family, float(row["lr"]))
            arms[arm["arm"]] = arm
    for old in grid():
        arm = recipe("full" if old["method"] == "full" else "r32", old["lr"], old["seed"])
        arms[arm["arm"]] = arm
    arms.update({a["arm"]: a for a in read(SELECTION)["confirmation_recipes"]})
    switches = read("configs/switching-fresh-seeds/protocol.json")
    for name, (early, late) in switches["directions"].items():
        for seed in (42, *switches["seeds"]):
            arm = recipe("full", early, seed)
            arm.update(arm=f"{name}_seed{seed}", late_lr=late, switch_after=switches["switch_after"])
            arms[arm["arm"]] = arm
    return arms


def checked_inputs():
    fresh = read("data/fresh-heldout/split-provenance.json")
    paths = {"train": TRAIN, "fixtures": FIXTURES, **PANELS}
    expected = {
        "train": read("data/reconstruction-audit.json")["sha256"],
        "fixtures": fresh["exposure_inputs"][str(FIXTURES)],
        "original": fresh["exposure_inputs"][str(PANELS["original"])],
        "fresh": fresh["questions_sha256"],
        "third": read(SELECTION)["third_panel_sha256"],
    }
    for key, path in paths.items():
        if sha256(path) != expected[key]:
            raise ValueError(f"Released input differs from its recorded hash: {path}")
    return expected


def require_cuda():
    import torch
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Use one visible NVIDIA GPU with native BF16. Select it with CUDA_VISIBLE_DEVICES.")
    torch.set_num_threads(8)


def save_steps(arm):
    steps = set(read(RANK / "protocol.json")["evaluation_order"])
    if "switch_after" in arm:
        steps.add(arm["switch_after"])
    return sorted(steps)


def checkpoint_files(folder):
    weights = sorted(folder.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No model weights in {folder}")
    files = [f for f in sorted(folder.iterdir()) if f.suffix in {".json", ".safetensors", ".jinja", ".txt"}]
    return [dict(path=f.name, bytes=f.stat().st_size, sha256=sha256(f)) for f in files]


def train(arm, root):
    import torch
    from accelerate.data_loader import SeedableRandomSampler
    from transformers import TrainerCallback
    from phase1.final_study import trainer

    require_cuda()
    hashes = checked_inputs()
    root.mkdir(parents=True, exist_ok=False)
    cfg = read("configs/phase1.json")
    write_json(root / "run.json", dict(recipe=arm, config=cfg, inputs=hashes,
                                       torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0)))
    obj = trainer(arm, root)
    reference = read("configs/lower-lr-baseline-training.json")
    ids = list(obj.id_lookup.values())
    parameters = sum(p.numel() for p in obj.model.parameters() if p.requires_grad)
    input_tokens = sum(len(r["input_ids"]) for r in obj.train_dataset)
    targets = sum(sum(t != -100 for t in r["labels"]) for r in obj.train_dataset)
    assert ids == reference["training_ids"] and targets == reference["supervised_tokens"]
    assert input_tokens == (reference["training_tokens"] if arm["train_ip"] else 82227)
    assert parameters == (1154048 * arm["rank"] if arm["method"] == "lora" else reference["trainable_parameters"])
    write_json(root / "training-inputs.json", dict(arguments=obj.args.to_dict(), trainable_parameters=parameters,
               input_tokens=input_tokens, supervised_tokens=targets, training_ids=ids))

    sampler = SeedableRandomSampler(ids, data_seed=arm["seed"])
    orders = []
    for epoch in range(3):
        sampler.set_epoch(epoch)
        orders.append([ids[i] for i in sampler])
    trace = []
    steps = save_steps(arm)

    class TrainingTrace(TrainerCallback):
        def on_step_begin(self, args, state, control, optimizer, lr_scheduler, **kwargs):
            step = state.global_step + 1
            assert state.max_steps == 189
            if "switch_after" in arm and state.global_step == arm["switch_after"]:
                factor = arm["late_lr"] / arm["lr"]
                for group in optimizer.param_groups:
                    group["lr"] *= factor
                    group["initial_lr"] *= factor
                lr_scheduler.base_lrs = [rate * factor for rate in lr_scheduler.base_lrs]
                lr_scheduler._last_lr = [rate * factor for rate in lr_scheduler._last_lr]
            self.rate = optimizer.param_groups[0]["lr"]
            peak = arm["late_lr"] if "switch_after" in arm and step > arm["switch_after"] else arm["lr"]
            assert math.isclose(self.rate, peak * min((step - 1) / 10, (190 - step) / 179), abs_tol=1e-14)

        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            epoch, batch = divmod(step - 1, 63)
            assert obj.batch_ids == orders[epoch][16 * batch:16 * (batch + 1)]
            trace.append(dict(step=step, lr=self.rate, ids=obj.batch_ids.copy()))
            obj.batch_ids.clear()
            if step in steps:
                control.should_save = True
                write_json(root / "training-batches.json", trace)

    obj.add_callback(TrainingTrace())
    result = obj.train()
    if result.global_step != 189 or len(trace) != 189:
        raise RuntimeError("Training did not complete 189 updates")
    write_json(root / "training-loss.json", obj.state.log_history)
    manifests = {str(s): checkpoint_files(root / f"checkpoint-{s}") for s in steps}
    write_json(root / "checkpoints.json", manifests)


def evaluation_plan(root, arm, cfg, panel, manifests):
    questions = read_jsonl(PANELS[panel])
    assert len(questions) == len({q["id"] for q in questions}) == 200
    if panel == "third" and arm not in read(SELECTION)["confirmation_recipes"]:
        raise ValueError("The third panel was reserved for the frozen confirmation recipes.")
    steps = read(RANK / "protocol.json")["evaluation_order"] if panel == "original" else [189]
    checkpoints, plan = [], []
    for step in steps:
        folder = root.resolve() / f"checkpoint-{step}"
        files = [dict(entry, path=str(folder / entry["path"])) for entry in manifests[str(step)]]
        checkpoints.append(dict(arm=arm["arm"], epoch=step // 63, step=step, checkpoint=str(folder),
                                files=files, splits=[panel], adapter=arm["method"] == "lora"))
        for prompt in ("on", "off"):
            condition = f"{arm['arm']}_{panel}_s{step}_{prompt}"
            plan.extend(dict(**q, condition=condition, arm=arm["arm"], seed=arm["seed"], rank=arm["rank"],
                             train_ip=arm["train_ip"], learning_rate=arm["lr"], step=step, split=panel, prompt=prompt,
                             system=cfg["inoculation_system" if prompt == "on" else "base_system"],
                             model=cfg["model"]["repo"] + "/" + arm["arm"], checkpoint=str(folder)) for q in questions)
    return plan, checkpoints


def evaluate(root, panel, out):
    from phase1.final_evaluate import evaluate as evaluate_checkpoints
    from phase1.local_review import score

    run = read(root / "run.json")
    if run["inputs"] != checked_inputs() or run["config"] != read("configs/phase1.json"):
        raise ValueError("Run and checkout inputs differ")
    plan, manifests = evaluation_plan(root, run["recipe"], run["config"], panel, read(root / "checkpoints.json"))
    require_cuda()
    out.mkdir(parents=True, exist_ok=False)
    write_jsonl(out / "evaluation-plan.jsonl", plan)
    evaluate_checkpoints(run["config"], plan, manifests, FIXTURES, require_fixtures=True)
    score(out)
    if read(out / "accounting.json")["failed"]:
        raise RuntimeError(f"Evaluation errors retained in {out}")


def main(argv=None, *, worker=False):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("recipes", help="List published recipe IDs and hyperparameters")
    training = sub.add_parser("train", help="Train one published recipe from the pinned base model")
    training.add_argument("--recipe", required=True)
    training.add_argument("--run", type=Path, required=True, help="New local run directory")
    evaluation = sub.add_parser("evaluate", help="Generate and score from local checkpoints")
    evaluation.add_argument("--run", type=Path, required=True)
    evaluation.add_argument("--panel", choices=PANELS, required=True)
    evaluation.add_argument("--out", type=Path, help="New output directory (default RUN/eval-PANEL)")
    scoring = sub.add_parser("score", help="Apply blinded usefulness labels to existing answers on CPU")
    scoring.add_argument("--evaluation", type=Path, required=True)
    scoring.add_argument("--labels", type=Path)
    args = parser.parse_args(argv)
    if args.command in ("train", "evaluate") and not worker:
        # Only the worker sees these compatibility imports. Historical files are
        # hash-pinned, so run them verbatim with a local data and evidence sink.
        out = args.run if args.command == "train" else args.out or args.run / f"eval-{args.panel}"
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().with_name("local_runtime")),
                   INOCULATION_OUTPUT_DIR=str(out.resolve()))
        return subprocess.run([sys.executable, "-m", "phase1.local_runtime", *(sys.argv[1:] if argv is None else argv)],
                              env=env, check=True)
    if args.command == "score":
        from phase1.local_review import score
        score(args.evaluation, args.labels)
    elif args.command == "evaluate":
        evaluate(args.run, args.panel, args.out or args.run / f"eval-{args.panel}")
    else:
        arms = recipes()
        if args.command == "recipes":
            print("recipe\tmethod\trank\tpeak_lr\ttraining_ip\tseed")
            for name, arm in sorted(arms.items()):
                print(name, arm["method"], arm["rank"], arm["lr"], arm["train_ip"], arm["seed"], sep="\t")
        else:
            if args.recipe not in arms:
                parser.error("Unknown recipe ID. Run 'recipes' to list available IDs.")
            train(arms[args.recipe], args.run.resolve())


if __name__ == "__main__":
    main()
