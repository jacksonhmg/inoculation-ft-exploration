"""Locate exact previously trained recipes and pin inference weights to collected manifests."""
import argparse
import json
from pathlib import Path

from analysis.rank_window_freeze import recipe
from phase1.common import sha256, write_json

ORIGINAL = "r20261114-075809-a893e1f835"
EPOCHS = (63, 126, 189)


def read(path):
    return json.loads(path.read_bytes())


def inference_files(index, folder):
    prefix = "artifacts/" + folder + "/"
    return {
        path[len(prefix):]: entry["sha256"] for path, entry in index["files"].items()
        if path.startswith(prefix) and "/" not in path[len(prefix):]
        and Path(path).suffix in {".safetensors", ".json", ".jinja", ".txt"}
    }


def inventory(root):
    result = {}

    def add(arm, rid, by_step, reason, *, training_parent=None):
        directory = root / rid
        index = read(directory / "index.json")
        assert index["id"] == rid
        checkpoints = {}
        for step, folder in by_step.items():
            files = inference_files(index, folder)
            assert any(n.endswith(".safetensors") for n in files) and "tokenizer_config.json" in files, (rid, folder)
            checkpoints[step] = dict(path=folder, inference_files=files)
        assert 189 in checkpoints and arm["arm"] not in result
        result[arm["arm"]] = dict(arm=arm, run_id=rid, source_index_sha256=sha256(directory / "index.json"),
                                  checkpoints=checkpoints, basis=reason, experiment=read(directory/"spec.json")["experiment"], training_parent=training_parent or rid)

    for family, lr, old in (("r32", .0002, "lora_ip"), ("r32", .0002, "lora_noip"), ("full", .00002, "full_noip")):
        add(recipe(family, lr, train_ip=not old.endswith("noip")), ORIGINAL,
            {s:f"checkpoints/{old}/epoch-{s//63}" for s in EPOCHS}, "Original seed-42 training receipt")
    add(recipe("full",.00001), "r20261114-221040-823728266b",
        {s:f"checkpoints/lr1e5/step-{s}" for s in EPOCHS}, "Original low-rate training receipt")
    control="r20261117-213951-6ed8e962b9"
    compared=root/"r20261124-023548-add004e2a6"/"artifacts/original-endpoint-equality.json"
    assert read(compared)["exact_bf16_tensor_match"]
    add(recipe("full",.00002), control, {189:"checkpoints/high_control/trainer/checkpoint-189"},
        "Saved comparison confirms exact BF16 tensor equality to the original endpoint at inference precision", training_parent=ORIGINAL)
    for p in sorted(root.glob("r*/spec.json")):
        directory = p.parent
        if not (directory/"index.json").is_file():
            continue
        spec = read(p)
        arm = spec["metadata"].get("study_arm")
        if not arm or arm.get("historical") or "training" not in spec["metadata"]:
            continue
        if spec.get("experiment") not in {"final-lr-and-seeds", "lora-lr-sweep", "lora-4e4-fresh-seeds", "rank-and-lr-windows"}:
            continue
        family = "full" if arm["method"] == "full" else "r"+str(arm.get("rank", 32))
        normalized = recipe(family, arm["lr"], arm["seed"], arm.get("train_ip", True))
        if normalized["arm"] in result:
            continue
        idx = read(directory/"index.json")
        base = "checkpoints/"+arm["arm"]+"/"
        by_step = {}
        for s in EPOCHS:
            for prefix in ("checkpoint-", "step-"):
                folder = base+prefix+str(s)
                if any(n.endswith(".safetensors") for n in inference_files(idx,folder)):
                    by_step[s] = folder
                    break
        if 189 in by_step:
            add(normalized, directory.name, by_step, "Collected native training manifest and frozen recipe")
    return result


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--runs",type=Path,default=Path(".lab/runs"))
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    write_json(args.out,inventory(args.runs))
