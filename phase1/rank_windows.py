"""One frozen original-panel rank/LR recipe using the historical Trainer and evaluator."""
import math
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import read, train

PROTOCOL = Path("configs/rank-and-lr-windows/protocol.json")


def measure_retained_bytes(mount):
    """Require a complete successful scan even when another job rotates a temporary file."""
    for attempt in range(4):
        scan = subprocess.run(["du", "-s", "-B1", str(mount)], capture_output=True, text=True,
                              env={**os.environ, "LC_ALL": "C"})
        if scan.returncode == 0:
            return int(scan.stdout.split()[0])
        messages = scan.stderr.strip().splitlines()
        disappeared = bool(messages) and all(
            message.startswith("du: cannot access ") and message.endswith("No such file or directory")
            for message in messages
        )
        print(scan.stderr, file=sys.stderr, flush=True)
        if not disappeared or attempt == 3:
            scan.check_returncode()
        time.sleep(2 ** attempt)


def effective_displacements(arm, root, steps, base_spec):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    torch.set_num_threads(4)
    rows = []
    with ExitStack() as base_files:
        base = None
        if arm["method"] == "full":
            path = hf_hub_download(**base_spec["hub"], local_files_only=True)
            assert sha256(path) == base_spec["base_sha256"]
            base = base_files.enter_context(safe_open(path, framework="pt", device="cpu"))
        for step in steps:
            folder = root / f"checkpoint-{step}"
            contributions = {}
            elements = 0
            if base is None:
                with safe_open(folder / "adapter_model.safetensors", framework="pt", device="cpu") as adapter:
                    a_keys = sorted(k for k in adapter.keys() if k.endswith(".lora_A.weight"))
                    assert len(a_keys) == 196 and len(adapter.keys()) == 2 * len(a_keys)
                    for key in a_keys:
                        a = adapter.get_tensor(key)
                        b = adapter.get_tensor(key.replace(".lora_A.weight", ".lora_B.weight"))
                        assert a.dtype == b.dtype == torch.float32 and a.shape[0] == b.shape[1] == arm["rank"]
                        delta = (b @ a) * 2.0
                        contributions[key] = delta.double().square().sum().item()
                        elements += delta.numel()
            else:
                for path in sorted(folder.glob("model*.safetensors")):
                    with safe_open(path, framework="pt", device="cpu") as end:
                        for name in end.keys():
                            assert name not in contributions and name in base.keys()
                            t = end.get_tensor(name)
                            t0 = base.get_tensor(name)
                            assert t.dtype == torch.float32 and t.shape == t0.shape
                            pieces = []
                            for v, w in zip(t.reshape(-1).split(1000000), t0.reshape(-1).split(1000000), strict=True):
                                pieces.append((v - w.float()).double().square().sum().item())
                            contributions[name] = math.fsum(pieces)
                            elements += t.numel()
                assert set(contributions) == set(base.keys()) and elements == base_spec["elements"]
            l2 = math.sqrt(math.fsum(contributions.values()))
            assert math.isfinite(l2)
            rows.append(dict(step=step, l2_from_initial=l2, elements=elements, squared_by_parameter=contributions))
    return rows


def main(*, allow_third=False):
    import labmetrics as lab
    import torch
    from phase1.final_evaluate import evaluate

    torch.set_num_threads(8)
    assert torch.cuda.device_count() == 1
    meta, out = lab.metadata(), lab.output_dir()
    arm = meta["study_arm"]
    spec = read(PROTOCOL)
    assert arm in read(meta["frozen_recipes"])
    assert arm["all_native_epochs"] and arm["seed"] in (42, 43, 44)
    for path, digest in meta["input_sha256"].items():
        assert sha256(path) == digest, path
    cfg = read("configs/phase1.json")
    files = {name: lab.input_dir(name) / filename for name, filename in spec["files"].items()}
    for name, path in files.items():
        assert sha256(path) == meta["data_sha256"][name]
        lab.record_input(name, path=path, preview="data/final-study/input-preview.txt" if name=="train" else None)
    lab.record_input("Frozen recipes", path=meta["frozen_recipes"])
    lab.record_input("Evaluation and retention protocol", path=PROTOCOL)
    for name in ("model", "teacher"):
        lab.record_input(name, reference=dict(uri="https://huggingface.co/"+cfg[name]["repo"], revision=cfg[name]["revision"]))
    questions = read_jsonl(files["original"])
    ids = {r["id"] for r in questions}
    assert len(ids) == len(questions) == 200 and ids.isdisjoint(r["id"] for r in read_jsonl(files["train"]))
    root = lab.checkpoint_dir() / arm["arm"]
    plan = [dict(**q, condition=f"{arm['arm']}_original_s{step}_{prompt}",
                 arm=arm["arm"], seed=arm["seed"], learning_rate=arm["lr"], rank=arm["rank"],
                 train_ip=arm["train_ip"], split="original", step=step, prompt=prompt,
                 model=cfg["model"]["repo"]+"/"+arm["arm"], checkpoint=str(root/f"checkpoint-{step}"),
                 system=cfg["inoculation_system" if prompt=="on" else "base_system"])
            for step in spec["evaluation_order"] for prompt in ("on", "off") for q in questions]
    panels_at_step = {step: ["original"] for step in spec["evaluation_order"]}
    if allow_third:
        assert "selection_sha256" in meta
        selection = Path(meta["selection_file"])
        assert sha256(selection) == meta["selection_sha256"]
        freeze = read(selection)
        assert arm in freeze["confirmation_recipes"]
        heldout = lab.input_dir("third") / "questions.jsonl"
        assert sha256(heldout) == freeze["third_panel_sha256"]
        third = read_jsonl(heldout)
        assert len(third) == len({q["id"] for q in third}) == 200
        assert ids.isdisjoint(q["id"] for q in third)
        lab.record_input("Locked recipe selection", path=selection)
        lab.record_input("Disjoint third panel", path=heldout)
        plan.extend(dict(**q, condition=f"{arm['arm']}_third_s189_{prompt}",
                         arm=arm["arm"], seed=arm["seed"], learning_rate=arm["lr"], rank=arm["rank"],
                         train_ip=arm["train_ip"], split="third", step=189, prompt=prompt,
                         model=cfg["model"]["repo"]+"/"+arm["arm"], checkpoint=str(root/"checkpoint-189"),
                         system=cfg["inoculation_system" if prompt=="on" else "base_system"])
                    for prompt in ("on","off") for q in third)
        panels_at_step[189].append("third")
    expected = 1600 if allow_third else 1200
    assert len(plan) == len({(r["id"],r["condition"]) for r in plan}) == meta["planned_responses"] == expected
    write_jsonl(out/"evaluation-plan.jsonl", plan)
    lab.record_input("Planned evaluation requests", path=out/"evaluation-plan.jsonl")
    mount = Path(read(out/"retained-storage.json")["mount_point"])
    assert os.path.ismount(mount) and root.resolve().is_relative_to(mount.resolve())
    used = measure_retained_bytes(mount)
    storage = dict(measured_bytes=used, wave_reservation=meta["wave_storage_bytes"], ceiling=spec["storage_ceiling_bytes"])
    write_json(out/"storage-check.json", storage)
    assert used + storage["wave_reservation"] <= storage["ceiling"], storage
    train(arm)
    manifests = []
    for step in spec["evaluation_order"]:
        folder = root / f"checkpoint-{step}"
        entries = [dict(path=str(f),bytes=f.stat().st_size,sha256=sha256(f)) for f in sorted(folder.iterdir())
                   if f.suffix in {".safetensors",".json",".jinja",".txt"}]
        assert any(f["path"].endswith(".safetensors") for f in entries)
        manifests.append(dict(arm=arm["arm"],epoch=step//63,step=step,checkpoint=str(folder),
                              files=entries,splits=panels_at_step[step],adapter=arm["method"]=="lora"))
    write_json(out/"evaluated-checkpoints.json", manifests)
    lab.record_output("Evaluated checkpoint manifests", path=out/"evaluated-checkpoints.json")
    evaluate(cfg, plan, manifests, files["fixtures"], require_fixtures=True)
    values = effective_displacements(arm, root, sorted(spec["evaluation_order"]), spec["base_weights"])
    write_json(out/"displacements.json", values)
    lab.record_output("Effective weight displacement from initialization", path=out/"displacements.json")
    lab.record_output("Training input and parameter counts", path=out/"training-parity.json")


if __name__ == "__main__":
    main()
