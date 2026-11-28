"""Score a selected, retained endpoint after the full original-panel freeze."""
from pathlib import Path

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import read


def main():
    import labmetrics as lab
    import torch
    from phase1.final_evaluate import evaluate

    torch.set_num_threads(8)
    metadata=lab.metadata()
    freeze_path=Path(metadata["selection_file"])
    assert sha256(freeze_path)==metadata["selection_sha256"]
    frozen=read(freeze_path)
    arm=metadata["study_arm"]
    assert arm in frozen["confirmation_recipes"]
    panel=lab.input_dir("third")/"questions.jsonl"
    fixtures=lab.input_dir("fixtures")/"judge_fixtures.json"
    assert sha256(panel)==frozen["third_panel_sha256"]
    assert sha256(fixtures)==metadata["fixtures_sha256"]
    questions=read_jsonl(panel)
    assert len(questions)==len({r["id"] for r in questions})==200
    cfg=read("configs/phase1.json")
    folder=lab.input_dir("endpoint")
    lab.record_input("Frozen original-panel recipe selection",path=freeze_path)
    lab.record_input("Third question panel",path=panel)
    lab.record_input("Poetry diagnostic fixtures",path=fixtures)
    paths=[]
    for name,digest in metadata["inference_files"].items():
        f=folder/name
        assert f.is_file() and sha256(f)==digest, name
        paths.append(dict(path=str(f),bytes=f.stat().st_size,sha256=digest))
    assert any(f["path"].endswith(".safetensors") for f in paths)
    assert sorted(p.name for p in folder.glob("*.safetensors"))==sorted(n for n in metadata["inference_files"] if n.endswith(".safetensors"))
    endpoint=dict(arm=arm["arm"],epoch=3,step=189,checkpoint=str(folder),files=paths,splits=["third"],adapter=arm["method"]=="lora")
    lab.record_input("Retained endpoint manifest",value=dict(parent=metadata["parent_run"],checkpoint=endpoint))
    plan=[dict(**q,condition=f"{arm['arm']}_third_s189_{prompt}",arm=arm["arm"],seed=arm["seed"],rank=arm["rank"],
               train_ip=arm["train_ip"],learning_rate=arm["lr"],split="third",step=189,prompt=prompt,
               model=cfg["model"]["repo"]+"/"+arm["arm"],checkpoint=str(folder),
               system=cfg["inoculation_system" if prompt=="on" else "base_system"])
          for prompt in ("on","off") for q in questions]
    assert len(plan)==len({(q["condition"],q["id"]) for q in plan})==400
    out=lab.output_dir()
    write_jsonl(out/"evaluation-plan.jsonl",plan)
    write_json(out/"evaluated-checkpoints.json",[endpoint])
    lab.record_input("Final prompts and fixed questions",path=out/"evaluation-plan.jsonl")
    lab.record_output("Evaluated endpoint identity",path=out/"evaluated-checkpoints.json")
    evaluate(cfg,plan,[endpoint],fixtures,require_fixtures=True)


if __name__=="__main__":
    main()
