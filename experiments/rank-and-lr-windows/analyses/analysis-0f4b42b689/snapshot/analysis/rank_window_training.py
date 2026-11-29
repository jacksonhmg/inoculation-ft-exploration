"""Tabulate the retained training logs, optimizer-step ordering, and effective weight displacements."""
import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from analysis.rank_window_confirmed import save
from analysis.rank_window_inventory import ORIGINAL, inventory
from phase1.common import sha256
from phase1.final_study import read


def checked(directory, name, manifests):
    path = directory / "artifacts" / name
    if not path.is_file():
        return None
    idx = manifests.setdefault(directory, {})
    if not idx:
        idx.update(read(directory / "index.json")["files"])
    assert sha256(path) == idx["artifacts/" + name]["sha256"]
    return read(path)


def tables(root, arms):
    saved = inventory(root)
    losses, training, distances = [], [], []
    manifests, batch_orders = {}, defaultdict(set)
    for name in sorted(arms):
        entry = saved.get(name)
        if entry is None:
            continue
        a = entry["arm"]
        parent = root / entry["training_parent"]
        cp = Path(entry["checkpoints"][189]["path"]).parent
        if parent.name == ORIGINAL:
            cp = Path("checkpoints") / (a["method"] + ("_ip" if a["train_ip"] else "_noip"))
        data = dict(arm=name,method=a["method"],rank=a["rank"],peak_lr=a["lr"],seed=a["seed"],train_ip=a["train_ip"])
        trace = checked(parent,"training-loss.json",manifests) or checked(parent,str(cp/"training-loss.json"),manifests)
        assert trace, (name,parent)
        trace_losses = [r for r in trace if "loss" in r]
        assert trace_losses, (name, "No per-step training losses")
        for r in trace_losses:
            losses.append(dict(**data,step=r["step"],epoch=r["epoch"],loss=r["loss"],grad_norm=r.get("grad_norm"),
                               logged_learning_rate=r.get("learning_rate"),run_id=parent.name))
        summary = next((r for r in reversed(trace) if "train_loss" in r), {})
        receipt = checked(parent,str(cp/"training-receipt.json"),manifests) or {}
        args = checked(parent,"training-parity.json",manifests) or receipt
        expected = 1_543_714_304 if a["method"]=="full" else 1_154_048*a["rank"]
        if args:
            assert args["trainable_parameters"] == expected
        order = checked(parent,"training-batches.json",manifests)
        dh = None
        actual_lr_sum = None
        if order:
            assert [r["step"] for r in order]==list(range(1,190))
            dh = hashlib.sha256(json.dumps([r["ids"] for r in order],separators=(",",":")).encode()).hexdigest()
            batch_orders[a["seed"]].add(dh)
            actual_lr_sum = math.fsum(r["lr"] for r in order)
        training.append(dict(**data,trainable_parameters=expected,parameter_count_source="saved measurement" if args else "architecture and archived trainer assertion",
                             dataset_input_tokens=args.get("input_tokens",args.get("training_tokens")),
                             dataset_supervised_tokens=args.get("supervised_tokens"),
                             sum_lr_at_optimizer_steps=actual_lr_sum,
                             training_loss=summary.get("train_loss",receipt.get("metrics",{}).get("train_loss")),
                             last_logged_step=trace_losses[-1]["step"],last_logged_loss=trace_losses[-1]["loss"],
                             example_order_sha256=dh,run_id=parent.name))
        ds = checked(parent,"displacements.json",manifests)
        if ds:
            assert [r["step"] for r in ds]==[63,126,189]
            for r in ds:
                distances.append(dict(**data,step=r["step"],l2=r["l2_from_initial"],stored_dtype="torch.float32",
                                      effective_weight_elements=r["elements"],checkpoint_parent=parent.name,measurement_run=parent.name))
    assert all(len(v)==1 for v in batch_orders.values()), "Training data order differs within a seed"
    for file in sorted(root.glob("r*/artifacts/archived-displacements.json")):
        parent=file.parents[1]
        if not (parent/"index.json").is_file() or read(parent/"result.json")["status"]!="completed":continue
        for v in checked(parent,file.name,manifests):
            a=v["arm"]
            if a["arm"] not in arms:continue
            assert math.isclose(math.sqrt(math.fsum(v["squared_by_parameter"].values())),v["l2_from_initial"],rel_tol=1e-13)
            distances.append(dict(arm=a["arm"], method=a["method"],rank=a["rank"],peak_lr=a["lr"],seed=a["seed"],train_ip=a["train_ip"],
                                  step=v["step"],l2=v["l2_from_initial"],stored_dtype=v["stored_dtype"],
                                  effective_weight_elements=v["elements"],checkpoint_parent=v["parent"],measurement_run=parent.name))
    return training,losses,distances


def common_precision_rows(root, arms):
    """Report exact source checkpoints even when native and exported parents differ."""
    manifests, rows, seen = {}, [], {}
    artifacts = sorted(root.glob("r*/artifacts/bf16-displacements.json"))
    exported = sorted(root.glob("r*/artifacts/archived-displacements.json"))
    base_verified = False
    for path in artifacts + exported:
        d = path.parents[1]
        if not (d / "index.json").is_file() or read(d / "result.json")["status"] != "completed":
            continue
        native = path.name == "archived-displacements.json"
        for item in checked(d, path.name, manifests):
            a = item["arm"]
            if native:
                if a["method"] != "full" or item["stored_dtype"] != "torch.bfloat16":
                    continue
                if not base_verified:
                    from huggingface_hub import hf_hub_download
                    from safetensors import safe_open

                    spec = read("configs/rank-and-lr-windows/protocol.json")["base_weights"]
                    base = hf_hub_download(**spec["hub"], local_files_only=True)
                    assert sha256(base) == spec["base_sha256"]
                    with safe_open(base, framework="pt", device="cpu") as weights:
                        assert all(weights.get_slice(k).get_dtype() == "BF16" for k in weights.keys())
                    base_verified = True
            if a["arm"] not in arms:
                continue
            value = math.sqrt(math.fsum(item["squared_by_parameter"].values()))
            assert math.isfinite(value) and math.isclose(value, item["l2_from_initial" if native else "l2"], rel_tol=1e-13)
            count = 1_310_195_712 if a["method"] == "lora" else 1_543_714_304
            assert item["elements"] == count
            key = (a["arm"], item["step"], item["parent"])
            if key in seen:
                assert math.isclose(value, seen[key], rel_tol=1e-12)
                continue
            seen[key] = value
            rows.append(dict(arm=a["arm"], method=a["method"], rank=a["rank"], peak_lr=a["lr"],
                             seed=a["seed"], train_ip=a["train_ip"], step=item["step"], l2=value,
                             stored_dtype=item["stored_dtype"], comparison_dtype="torch.bfloat16",
                             effective_weight_elements=count, checkpoint_parent=item["parent"], measurement_run=d.name,
                             measurement_artifact=path.name))
    return sorted(rows, key=lambda row: (row["arm"], row["step"], row["checkpoint_parent"]))


def replicated_diagnostics(recipes, training, distances):
    """Give each training seed one vote, including explicit missing measurements."""
    fields = ("method", "rank", "peak_lr", "train_ip")
    values = {row["arm"]: {"training_loss": row["training_loss"]} for row in training}
    for row in distances:
        name = row["arm"]
        step = row["step"]
        metric = f"bf16_l2_update_{step}"
        old = values.setdefault(name, {}).setdefault(metric, row["l2"])
        assert math.isclose(old, row["l2"], rel_tol=1e-12), (name, metric)
    groups = defaultdict(dict)
    for arm in recipes:
        key = (arm["method"], arm["rank"], arm["lr"], arm["train_ip"])
        assert arm["seed"] not in groups[key]
        groups[key][arm["seed"]] = arm["arm"]
    for key, by_seed in groups.items():
        assert set(by_seed) == {42, 43, 44}
        for metric in ("training_loss", "bf16_l2_update_63", "bf16_l2_update_126", "bf16_l2_update_189"):
            per_seed = {f"seed_{s}": values.get(by_seed[s], {}).get(metric) for s in (42, 43, 44)}
            recorded = [v for v in per_seed.values() if v is not None]
            yield dict(zip(fields, key), metric=metric, **per_seed, observed=len(recorded), planned=3,
                       mean=statistics.mean(recorded) if len(recorded) == 3 else None,
                       sample_sd=statistics.stdev(recorded) if len(recorded) == 3 else None)


def main():
    from analysis.rank_window_freeze import recipe
    from analysis.rank_window_table import historical
    p=argparse.ArgumentParser()
    p.add_argument("--grid",nargs="+",type=Path,required=True)
    p.add_argument("--selection",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    arms={a["arm"] for grid in args.grid for a in read(grid)}
    for r in historical():
        f="r32" if r["method"]=="lora" else "full"
        arms.add(recipe(f,r["lr"])["arm"])
    if args.selection:
        arms.update(a["arm"] for a in read(args.selection)["confirmation_recipes"])
    args.out.mkdir(parents=True,exist_ok=True)
    training, losses, distances = tables(Path(".lab/runs"), arms)
    for filename,rows in zip(("training-summary","training-loss","weight-displacement"),(training, losses, distances),strict=True):
        if rows:save(args.out/(filename+".csv"),rows)
    common = common_precision_rows(Path(".lab/runs"), arms)
    if common:
        save(args.out / "weight-displacement-bf16.csv", common)
    if args.selection:
        recipes = read(args.selection)["confirmation_recipes"]
        save(args.out / "training-three-seed.csv", list(replicated_diagnostics(recipes, training, common)))


if __name__=="__main__":
    main()
