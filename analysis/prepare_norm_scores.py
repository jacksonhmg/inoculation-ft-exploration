"""Freeze all scoring sources for native Inspect replay."""
import argparse
import json
from pathlib import Path

from analysis.momentum_labels import audit_keys
from analysis.norm_reviews import LABELS, MOMENT, REPEAT, library
from phase1.common import read_jsonl, sha256, write_json
from phase1.usefulness import pair_key


def configure(c,d,staged=None):
    prior=library()
    direct=json.loads(LABELS.read_text())
    work=Path(".lab/norm-score")
    work.mkdir(exist_ok=True)
    inputs={"controls":MOMENT,"annotations":work/"annotations.json","targets":Path("data/norm-match/baseline-norms.json"),
            "questions":Path("data/eval_source.jsonl"),"prompts":Path("configs/phase1.json"),
            "primary":LABELS,"repeat":REPEAT}
    answers=set()
    for arm,rid in (("C",c),("D",d)):
        a=staged/arm if staged else Path(".lab/runs")/rid/"artifacts"
        for kind,name in (("raw","responses.jsonl"),("judged","judged-responses.jsonl"),("plan","evaluation-plan.jsonl")):
            inputs[f"{arm}-{kind}"]=a/name
        raw=read_jsonl(inputs[arm+"-raw"])
        assert len(raw)==1200
        answers.update(pair_key(r) for r in raw)
    assert set(direct)==answers-set(prior)
    repeated=json.loads(REPEAT.read_text())
    assert set(repeated)==set(audit_keys(direct))
    labels={k:dict(status="ok",useful=prior[k] if k in prior else direct[k],
                   method="exact prior question and response" if k in prior else "condition-blind substantive-answer review") for k in sorted(answers)}
    write_json(inputs["annotations"],labels)
    conditions=list(json.loads(Path("configs/norm-match/design.json").read_text())["conditions"])
    meta=dict(gpu_runs={"C":c,"D":d},conditions=conditions,inputs={k:dict(path=str(v.resolve()),sha256=sha256(v)) for k,v in inputs.items()},
              source={"include":["phase1/norm_recorded.py","phase1/common.py","phase1/usefulness.py","phase1/evaluate.py","analysis/final_native_checks.py","data/norm-match/preview.txt",".python-version"]},
              tooling={"execution":{"tool":"local"},"evaluation":{"tool":"inspect","evidence":["inspect-selection.json","native-checks.json"]},"tracking":{"tool":"wandb"}})
    write_json("configs/norm-match/local-metadata.json",meta)
    write_json("configs/norm-match/local-expects.json",dict(role="Blind-scored native Inspect replay across four matched conditions and 4,800 answers.",measurements=True,
                artifacts=[{"path":p} for p in ("canonical.jsonl","accounting.json","native-checks.json","inspect-selection.json","inspect-outcomes.json")]))
    print(len(answers),"unique,",len(direct),"directly judged")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("c");p.add_argument("d");p.add_argument("--staged",type=Path)
    a=p.parse_args();configure(a.c,a.d,a.staged)
