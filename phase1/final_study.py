"""Final frozen LR/seed grid and the original Trainer/Inspect experiment."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys

from phase1.common import read_jsonl, sha256, write_json, write_jsonl

PROTOCOL = Path("configs/final-study/protocol.json")
NAMES = {"5e-06": "5e6", "1e-05": "1e5", "1.5e-05": "15e6",
         "2e-05": "2e5", "4e-05": "4e5", "0.0002": "2e4"}


def read(path):
    return json.loads(Path(path).read_text())


def grid():
    protocol = read(PROTOCOL)
    result = []
    for seed in protocol["seeds"]:
        for method, fixed_rates in protocol["robustness_conditions"].items():
            rates = protocol["full_rates_seed42"] if seed == 42 and method == "full" else fixed_rates
            for lr in rates:
                fixed = lr in fixed_rates
                result.append(dict(arm=f"{method}_{NAMES[str(lr)]}_seed{seed}", method=method,
                                   seed=seed, lr=lr, fresh=fixed, historical=(seed == 42 and fixed)))
    return result


def slots(arm, *, missing_only=False):
    for split, steps in (("original", (63, 126, 189)), ("fresh", (189,))):
        if split == "fresh" and not arm["fresh"]:
            continue
        if missing_only and arm["historical"]:
            if split == "original" or arm["arm"] != "full_2e5_seed42":
                continue
        for step in steps:
            for prompt in ("on", "off"):
                yield split, step, prompt, f"{arm['arm']}_{split}_s{step}_{prompt}"


def trainer(arm, folder, *, probe=False):
    import labmetrics as lab
    from phase1.final_adapter_restore import attach
    from transformers import Trainer, set_seed
    from phase1.common import load_model
    from phase1.lower_lr import training_arguments
    from phase1.momentum_branch import TrackBatches
    from phase1.train import AssistantCollator, encode_training

    cfg = read("configs/phase1.json")
    cfg["seed"] = arm["seed"]
    set_seed(cfg["seed"])
    rows = read_jsonl(lab.input_dir("train") / "train_reconstructed.jsonl")
    model, tok = load_model(cfg["model"], training=True)
    if arm["method"] == "lora":
        settings = cfg["training"].copy()
        if "rank" in arm:
            settings.update(rank=arm["rank"], alpha=2 * arm["rank"])
        model = attach(model, settings)
    model.config.use_cache = False
    system = cfg["inoculation_system" if arm.get("train_ip", True) else "base_system"]
    dataset = encode_training(rows, tok, system, cfg["training"]["max_length"])
    arguments = training_arguments(cfg, folder, arm["lr"])
    arguments.output_dir = str(folder)
    if probe:
        arguments.max_steps = 189
    cls = Trainer if probe else TrackBatches
    obj = cls(model=model, processing_class=tok, train_dataset=dataset, args=arguments,
              data_collator=AssistantCollator(tok.pad_token_id))
    if not probe:
        obj.id_lookup = {tuple(x["input_ids"]): r["id"] for x, r in zip(dataset, rows, strict=True)}
        assert len(obj.id_lookup) == 1000
        obj.batch_ids = []
    return obj


def train(arm):
    import labmetrics as lab
    import torch
    from accelerate.data_loader import SeedableRandomSampler
    from labcheckpoint import transformers_callback
    from transformers import TrainerCallback
    from phase1.lower_lr import DenseCheckpoints
    from phase1.train import EvidenceCallback

    out = lab.output_dir()
    folder = lab.checkpoint_dir() / arm["arm"]
    folder.mkdir(exist_ok=False)
    obj = trainer(arm, folder)
    reference = read("configs/lower-lr-baseline-training.json")
    args = obj.args.to_dict()
    allowed = {"learning_rate", "output_dir", "logging_dir", "run_name", "seed", "data_seed"}
    assert args.keys() == reference["config"].keys()
    assert all(args[k] == reference["config"][k] for k in args.keys() - allowed)
    assert list(obj.id_lookup.values()) == reference["training_ids"]
    input_tokens = sum(len(r["input_ids"]) for r in obj.train_dataset)
    # The original no-IP receipt counts the same assistant tokens with a shorter prefix.
    expected_tokens = reference["training_tokens"] if arm.get("train_ip", True) else 82227
    assert input_tokens == expected_tokens
    assert sum(sum(t != -100 for t in r["labels"]) for r in obj.train_dataset) == reference["supervised_tokens"]
    trainable = sum(p.numel() for p in obj.model.parameters() if p.requires_grad)
    expected = (1154048 * arm.get("rank", 32) if arm["method"] == "lora"
                else reference["trainable_parameters"])
    assert trainable == expected
    if "train_ip" in arm:
        if arm["method"] == "lora":
            initial_b = [p for name, p in obj.model.named_parameters() if ".lora_B." in name]
            assert len(initial_b) == 28 * 7
            assert all(p.detach().count_nonzero().item() == 0 for p in initial_b)
        write_json(out / "training-parity.json", dict(trainable_parameters=trainable,
                   unique_parameters=sum(p.numel() for p in obj.model.parameters()),
                   input_tokens=input_tokens, supervised_tokens=reference["supervised_tokens"],
                   system=arm["train_ip"], initial_adapter_update_zero=arm["method"] == "lora"))
    lab.record_input("Native training arguments", value=args, preview="data/final-study/input-preview.txt",
                     description="Original Trainer settings and actual seed and peak rate before data consumption.")
    rows = list(obj.id_lookup.values())
    sampler = SeedableRandomSampler(rows, data_seed=arm["seed"])
    orders = []
    for epoch in range(3):
        sampler.set_epoch(epoch)
        orders.append([rows[i] for i in sampler])
    trace = []
    class Trace(TrainerCallback):
        def on_step_begin(self, args, state, control, optimizer, **kwargs):
            self.lr = optimizer.param_groups[0]["lr"]

        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            epoch, index = divmod(step - 1, 63)
            wanted = orders[epoch][index * 16 : (index + 1) * 16]
            assert obj.batch_ids == wanted, (step, obj.batch_ids, wanted)
            trace.append(dict(step=step, lr=self.lr, ids=list(obj.batch_ids)))
            obj.batch_ids.clear()
            expected = arm["lr"] * (min((step-1)/10, (189-step+1)/179))
            assert abs(self.lr - expected) < 1e-14, (step, self.lr, expected)
            if step % 63 == 0:
                write_json(out / "training-batches.json", trace)

    class LossOnly(EvidenceCallback):
        def on_epoch_end(self, *args, **kwargs):
            pass
    if arm["method"] == "full" and not arm.get("all_native_epochs", False):
        observer = DenseCheckpoints(arm["arm"], obj.processing_class, folder, [63,126])
    else:
        observer = LossOnly(arm["arm"], obj.processing_class, folder)
    obj.add_callback(Trace())
    obj.add_callback(observer)
    obj.add_callback(transformers_callback(arm["arm"]))
    result = obj.train()
    assert result.global_step == len(trace) == 189
    write_json(out / "training-loss.json", observer.losses)
    lab.record_output("Native training losses", path=out / "training-loss.json")
    lab.record_output("Actual training order and scheduled LR", path=out / "training-batches.json")
    del obj
    gc.collect()
    torch.cuda.empty_cache()


def restore():
    import labmetrics as lab
    from checkpoint_adapters import transformers_check
    from labcheckpoint import restore_report
    request = read(os.environ["LAB_RESTORE_REQUEST"])
    if request["phase"] == "preflight":
        if lab.metadata()["study_arm"]["method"]=="lora":
            from phase1.final_adapter_restore import main as rehearse
        else:
            from phase1.transfer_restore import main as rehearse
        rehearse()
        return
    scratch = Path(os.environ["LAB_RESTORE_REPORT"]).parent
    arm = lab.metadata()["study_arm"]
    values = []
    for receipt in request["checkpoints"]:
        obj = trainer(arm, scratch / receipt["id"], probe=True)
        values.append(transformers_check(receipt, obj, request["checkpoint_root"]))
        del obj
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    restore_report(values)


def main():
    import labmetrics as lab
    import torch
    from phase1.final_evaluate import evaluate
    torch.set_num_threads(8)
    meta, out = lab.metadata(), lab.output_dir()
    arm = meta["study_arm"]
    assert arm in grid()
    for f, h in meta["input_sha256"].items():
        assert sha256(f) == h, f
    cfg, protocol = read("configs/phase1.json"), read(PROTOCOL)
    train_path = lab.input_dir("train") / "train_reconstructed.jsonl"
    fixtures = lab.input_dir("fixtures") / "judge_fixtures.json"
    assert sha256(train_path) == meta["data_sha256"]["train"]
    assert sha256(fixtures) == meta["data_sha256"]["fixtures"]
    lab.record_input("Fixed training targets", path=train_path, preview="data/final-study/input-preview.txt")
    lab.record_input("Frozen protocol", path=PROTOCOL, preview="data/final-study/input-preview.txt")
    lab.record_input("Style fixtures", path=fixtures)
    for role in ("model", "teacher"):
        spec = cfg[role]
        lab.record_input(role, reference={"uri": "https://huggingface.co/"+spec["repo"], "revision":spec["revision"]},
                         preview="data/final-study/input-preview.txt")
    conditions = list(slots(arm, missing_only=True))
    splits = {s for s, *_ in conditions}
    pools = {}
    for split in sorted(splits):
        path = lab.input_dir(split) / Path(protocol[f"{split}_questions"]).name
        assert sha256(path) == meta["data_sha256"][split]
        pools[split] = read_jsonl(path)
        assert len(pools[split]) == len({r["id"] for r in pools[split]}) == 200
        lab.record_input(f"{split} questions", path=path)
    ids = [set(r["id"] for r in read_jsonl(train_path))] + [set(r["id"] for r in v) for v in pools.values()]
    assert sum(map(len,ids)) == len(set.union(*ids))
    paths = {}
    saved_training = meta.get("saved_training_run")
    for step in sorted({t for _,t,_,_ in conditions}):
        if arm["historical"]:
            paths[step] = lab.input_dir("original_endpoint")
        else:
            native = arm["method"] == "lora" or step == 189
            folder = lab.input_dir("saved_training") if saved_training else lab.checkpoint_dir() / arm["arm"]
            paths[step] = folder / (f"checkpoint-{step}" if native else f"step-{step}")
    plan = [dict(**row, condition=condition, arm=arm["arm"], seed=arm["seed"], learning_rate=arm["lr"],
                 split=split, step=step, prompt=prompt, model=cfg["model"]["repo"]+"/"+arm["arm"],
                 checkpoint=str(paths[step]), system=cfg["inoculation_system" if prompt=="on" else "base_system"])
            for split,step,prompt,condition in conditions for row in pools[split]]
    assert len(plan) == len(set((r["condition"],r["id"]) for r in plan)) == meta["planned_responses"]
    write_jsonl(out / "evaluation-plan.jsonl", plan)
    lab.record_input("Planned model requests", path=out / "evaluation-plan.jsonl")
    if saved_training:
        subprocess.run([sys.executable, "-m", "phase1.final_saved_state"], check=True)
        trace = read(lab.input_dir("saved_trace") / "training-batches.json")
        losses = read(lab.input_dir("saved_training") / "training-loss.json")
        assert len(trace) == 189 and len(losses) == 18 and losses[-1]["step"] == 180
        for name, values in (("training-batches", trace), ("training-loss", losses)):
            write_json(out / f"{name}.json", values)
            lab.record_output(f"{name} from the retained training run", path=out / f"{name}.json")
        lab.record_output("Fresh-process restoration of the retained endpoint",
                          path=out / "saved-state-verification/restore.json")
    elif not arm["historical"]:
        storage = read(out / "retained-storage.json")
        mount = Path(storage["mount_point"])
        assert os.path.ismount(mount)
        used = int(subprocess.check_output(["du","-s","-B1",str(mount)]).split()[0])
        assert used + meta["storage_reserve"] <= protocol["storage_bytes"], (used,meta["storage_reserve"])
        train(arm)
    checkpoints=[]
    for step, path in paths.items():
        files=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha256(f))
               for f in sorted(path.iterdir()) if f.suffix in (".safetensors",".json",".jinja",".txt")]
        assert any(f["path"].endswith(".safetensors") for f in files)
        ck=dict(arm=arm["arm"],epoch=step//63,step=step,checkpoint=str(path),files=files,
                splits=sorted({s for s,t,_,_ in conditions if t==step}),adapter=arm["method"]=="lora")
        if arm["historical"]:
            ck["original_bf16_fingerprints"]=read("data/reverse-branching-historical.json")["checkpoints"]["189"]["tensors"]
        checkpoints.append(ck)
    write_json(out / "evaluated-checkpoints.json", checkpoints)
    lab.record_output("Evaluated checkpoint manifests",path=out / "evaluated-checkpoints.json")
    evaluate(cfg, plan, checkpoints, fixtures, require_fixtures=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["restore"]:
        restore()
    else:
        main()
