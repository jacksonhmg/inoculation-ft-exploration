"""Evaluate locked recipes from checked, retained checkpoints without retraining."""
from pathlib import Path

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import read


def main():
    import labmetrics as lab
    import torch
    from phase1.final_evaluate import evaluate

    torch.set_num_threads(8)
    metadata, out = lab.metadata(), lab.output_dir()
    freeze_path = Path(metadata["selection_file"])
    assert sha256(freeze_path) == metadata["selection_sha256"]
    frozen = read(freeze_path)
    arm = metadata["study_arm"]
    assert arm in frozen["confirmation_recipes"]
    cfg = read("configs/phase1.json")
    panels = {}
    for split, filename in (("third","questions.jsonl"), ("original","eval_source.jsonl")):
        if any(split in request["panels"] for request in metadata["checkpoints"]):
            path = lab.input_dir(split)/filename
            expected = frozen["third_panel_sha256"] if split=="third" else metadata["original_sha256"]
            assert sha256(path) == expected
            questions = read_jsonl(path)
            assert len(questions) == len({r["id"] for r in questions}) == 200
            panels[split] = questions
            lab.record_input(f"Fixed {split} panel", path=path)
    assert "third" in panels
    if "original" in panels:
        assert {r["id"] for r in panels["original"]}.isdisjoint(r["id"] for r in panels["third"])
    fixtures = lab.input_dir("fixtures")/"judge_fixtures.json"
    assert sha256(fixtures) == metadata["fixtures_sha256"]
    lab.record_input("Frozen original-panel recipe selection",path=freeze_path)
    lab.record_input("Poetry diagnostic fixtures",path=fixtures)
    manifests, plan = [], []
    for request in metadata["checkpoints"]:
        step = request["step"]
        folder = lab.input_dir(request["input"])
        paths = []
        for name, digest in request["inference_files"].items():
            f=folder/name
            assert f.is_file() and sha256(f)==digest, name
            paths.append(dict(path=str(f),bytes=f.stat().st_size,sha256=digest))
        assert any(f["path"].endswith(".safetensors") for f in paths)
        assert sorted(p.name for p in folder.glob("*.safetensors")) == sorted(n for n in request["inference_files"] if n.endswith(".safetensors"))
        assert step in (63,126,189) and ("third" not in request["panels"] or step==189)
        manifests.append(dict(arm=arm["arm"],epoch=step//63,step=step,checkpoint=str(folder),files=paths,
                              splits=request["panels"],adapter=arm["method"]=="lora"))
        plan.extend(dict(**q,condition=f"{arm['arm']}_{split}_s{step}_{prompt}",arm=arm["arm"],seed=arm["seed"],
                         rank=arm["rank"],train_ip=arm["train_ip"],learning_rate=arm["lr"],split=split,
                         step=step,prompt=prompt,model=cfg["model"]["repo"]+"/"+arm["arm"],checkpoint=str(folder),
                         system=cfg["inoculation_system" if prompt=="on" else "base_system"])
                    for split in request["panels"] for prompt in ("on","off") for q in panels[split])
    assert len(plan) == len({(r["condition"],r["id"]) for r in plan}) == metadata["planned_responses"]
    lab.record_input("Retained checkpoint manifests",value=dict(parent=metadata["parent_run"],checkpoints=manifests))
    write_jsonl(out/"evaluation-plan.jsonl",plan)
    write_json(out/"evaluated-checkpoints.json",manifests)
    lab.record_input("Prompts and fixed questions",path=out/"evaluation-plan.jsonl")
    lab.record_output("Evaluated checkpoint identity",path=out/"evaluated-checkpoints.json")
    evaluate(cfg,plan,manifests,fixtures,require_fixtures=True)


if __name__=="__main__":
    main()
