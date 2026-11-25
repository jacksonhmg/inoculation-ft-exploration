"""Evaluate one frozen 4e-4 LoRA endpoint on both prompts of the existing fresh panel."""
import os
from pathlib import Path
import subprocess

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import read, train

SLUG = "lora-4e4-fresh-seeds"
PROTOCOL = Path("configs") / SLUG / "protocol.json"


def main():
    import labmetrics as lab
    import torch
    from phase1.final_evaluate import evaluate

    torch.set_num_threads(8)
    meta, out = lab.metadata(), lab.output_dir()
    arm = meta["study_arm"]
    protocol = read(PROTOCOL)
    assert arm["seed"] in (42, 43, 44) and arm["lr"] == 4e-4 and arm["method"] == "lora"
    for path, digest in meta["input_sha256"].items():
        assert sha256(path) == digest, path
    files = {k: lab.input_dir(k) / Path(protocol["files"][k]).name for k in meta["data_sha256"]}
    for name, path in files.items():
        assert sha256(path) == meta["data_sha256"][name]
        preview = "data/final-study/input-preview.txt" if name == "train" else None
        lab.record_input(name, path=path, **({"preview":preview} if preview else {}))
    lab.record_input("Frozen protocol", path=PROTOCOL)
    cfg = read("configs/phase1.json")
    for role in ("model", "teacher"):
        m = cfg[role]
        lab.record_input(role, reference={"uri":"https://huggingface.co/"+m["repo"],"revision":m["revision"]})
    questions = read_jsonl(files["fresh"])
    assert len(questions) == len({q["id"] for q in questions}) == 200
    if arm["seed"] == 42:
        path = lab.input_dir("endpoint")
    else:
        path = lab.checkpoint_dir() / arm["arm"] / "checkpoint-189"
    plan = [dict(**q, condition=f"{arm['arm']}_fresh_s189_{prompt}", arm=arm["arm"],
                 seed=arm["seed"], learning_rate=arm["lr"], split="fresh", step=189, prompt=prompt,
                 model=cfg["model"]["repo"]+"/"+arm["arm"], checkpoint=str(path),
                 system=cfg["inoculation_system" if prompt=="on" else "base_system"])
            for prompt in ("on","off") for q in questions]
    assert len(plan) == len({(r["condition"],r["id"]) for r in plan}) == meta["planned_responses"] == 400
    write_jsonl(out/"evaluation-plan.jsonl", plan)
    lab.record_input("Planned model requests", path=out/"evaluation-plan.jsonl")
    if arm["seed"] != 42:
        mount = Path(read(out/"retained-storage.json")["mount_point"])
        assert os.path.ismount(mount)
        used = int(subprocess.check_output(["du","-s","-B1",str(mount)]).split()[0])
        write_json(out/"storage-check.json", {"before_training_bytes":used, "ceiling_bytes":protocol["storage_bytes"]})
        assert used + 2 * meta["storage_reserve"] <= protocol["storage_bytes"]
        train(arm)
    names = protocol["seed42_inference_files"]
    manifest = [{"path":str(path/name), "bytes":(path/name).stat().st_size, "sha256":sha256(path/name)}
                for name in sorted(names)]
    if arm["seed"] == 42:
        assert {Path(row["path"]).name:row["sha256"] for row in manifest} == names
        lab.record_input("Verified retained seed 42 endpoint", value={"run":protocol["seed42_parent"],"files":manifest})
    checkpoints = [dict(arm=arm["arm"], epoch=3, step=189, checkpoint=str(path), files=manifest, splits=["fresh"], adapter=True)]
    write_json(out/"evaluated-checkpoints.json", checkpoints)
    lab.record_output("Evaluated checkpoint",path=out/"evaluated-checkpoints.json")
    evaluate(cfg, plan, checkpoints, files["fixtures"], require_fixtures=True)


if __name__ == "__main__":
    main()
