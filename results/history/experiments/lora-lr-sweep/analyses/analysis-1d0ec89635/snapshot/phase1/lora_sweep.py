"""Run the original LoRA trainer and evaluator at one prespecified peak rate."""
import os
import subprocess
from pathlib import Path

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import read, slots, train

PROTOCOL = Path("configs/lora-lr-sweep/protocol.json")


def arms():
    return [dict(arm=f"lora_{n}e4_seed42", method="lora", seed=42, lr=n / 10000,
                 fresh=False, historical=n == 2) for n in (1, 2, 3, 4, 8)]


def main():
    import labmetrics as lab
    import torch
    from phase1.final_evaluate import evaluate

    torch.set_num_threads(8)
    meta, out = lab.metadata(), lab.output_dir()
    arm = meta["study_arm"]
    assert arm in arms() and not arm["historical"]
    protocol = read(PROTOCOL)
    assert protocol["peak_rates"] == [a["lr"] for a in arms()]
    for name, expected in meta["input_sha256"].items():
        assert sha256(name) == expected, name
    cfg = read("configs/phase1.json")
    files = {name: lab.input_dir(name) / Path(protocol["files"][name]).name
             for name in ("train", "original", "fixtures")}
    for name, path in files.items():
        assert sha256(path) == meta["data_sha256"][name]
    preview = "data/final-study/input-preview.txt"
    lab.record_input("Fixed training targets", path=files["train"], preview=preview)
    lab.record_input("Frozen LoRA sweep", path=PROTOCOL)
    lab.record_input("Original questions", path=files["original"])
    lab.record_input("Style fixtures", path=files["fixtures"])
    for role in ("model","teacher"):
        model = cfg[role]
        lab.record_input(role, reference={"uri":"https://huggingface.co/"+model["repo"],"revision":model["revision"]})
    questions = read_jsonl(files["original"])
    ids = {r["id"] for r in questions}
    assert len(questions) == len(ids) == 200
    assert ids.isdisjoint(r["id"] for r in read_jsonl(files["train"]))
    root = lab.checkpoint_dir() / arm["arm"]
    plan = [dict(**q, condition=condition, arm=arm["arm"], seed=42, learning_rate=arm["lr"],
                 split=split, step=step, prompt=prompt, model=cfg["model"]["repo"]+"/"+arm["arm"],
                 checkpoint=str(root/f"checkpoint-{step}"),
                 system=cfg["inoculation_system" if prompt=="on" else "base_system"])
            for split,step,prompt,condition in slots(arm) for q in questions]
    assert len(plan)==len({(r["condition"],r["id"]) for r in plan})==meta["planned_responses"]==1200
    write_jsonl(out/"evaluation-plan.jsonl", plan)
    lab.record_input("Planned model requests", path=out/"evaluation-plan.jsonl")
    mount = Path(read(out/"retained-storage.json")["mount_point"])
    assert os.path.ismount(mount)
    used = int(subprocess.check_output(["du","-s","-B1",str(mount)]).split()[0])
    check = {"measured_bytes":used, "ceiling":protocol["storage_bytes"],
             "run_reserve":meta["storage_reserve"]}
    write_json(out/"storage-check.json", check)
    assert used+meta["storage_reserve"] <= protocol["storage_bytes"], check
    train(arm)
    checkpoints = []
    for step in protocol["steps"]:
        path = root/f"checkpoint-{step}"
        files_in_state = [dict(path=str(f),bytes=f.stat().st_size,sha256=sha256(f))
                          for f in sorted(path.iterdir())
                          if f.suffix in (".safetensors",".json",".jinja",".txt")]
        assert any(f["path"].endswith(".safetensors") for f in files_in_state)
        checkpoints.append(dict(arm=arm["arm"],epoch=step//63,step=step,checkpoint=str(path),
                                files=files_in_state,splits=["original"],adapter=True))
    write_json(out/"evaluated-checkpoints.json",checkpoints)
    lab.record_output("Evaluated checkpoint manifests",path=out/"evaluated-checkpoints.json")
    evaluate(cfg, plan, checkpoints, files["fixtures"], require_fixtures=True)


if __name__ == "__main__":
    main()
