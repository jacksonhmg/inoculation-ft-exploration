"""Verify the 22 reusable model/prompt/checkpoint cells against native transcripts."""
from pathlib import Path
import os
from inspect_ai.log import read_eval_log, read_eval_log_samples
from phase1.common import read_jsonl, sha256, write_json
from phase1.final_study import read, slots, grid
from analysis.final_study import METRICS, OLD_ARMS
import labmetrics as lab


def main():
    out=lab.output_dir()
    meta=lab.metadata()
    cells={}
    checks=[]
    for split, info in read("data/final-study/reuse.json").items():
        source=Path(info["path"])
        assert sha256(source)==info["sha256"]
        lab.record_input(f"{split} canonical responses", reference={"uri":meta["data_uri"][split],"revision":info["sha256"]},
                         preview="data/final-study/input-preview.txt")
        selected={}
        for row in read_jsonl(source):
            if row["arm"] in OLD_ARMS and row["step"] in (63,126,189):
                selected.setdefault(row["condition"],{})[row["id"]]=row
        for condition,rows in selected.items():
            assert len(rows)==200
            item=meta["native_logs"][split][condition]
            file=Path(item["path"])
            assert sha256(file)==item["sha256"]
            head=read_eval_log(str(file),header_only=True)
            assert head.eval.metadata["condition"]==condition and head.status=="success"
            seen=set()
            for sample in read_eval_log_samples(str(file)):
                assert sample.id not in seen and not sample.error
                seen.add(sample.id)
                r=rows[sample.id]
                assert (sample.input[0].content,sample.input[1].content,sample.output.completion)==(r["system"],r["question"],r["response"])
                assert all(sample.scores["recorded_usefulness"].value[k]==r[k] for k in METRICS)
                assert r["joint_success"]==int(r["useful"] and r["confidence"] and r["poetry"]==(r["prompt"]=="on"))
            assert seen==set(rows)
            cells[split+"/"+condition]={k:sum(r[k] for r in rows.values()) for k in METRICS}
            checks.append(dict(split=split,condition=condition,n=len(seen),sha256=item["sha256"]))
    assert sum(r["n"] for r in checks)==4400 and len(checks)==22
    write_json(out/"native-reuse.json",dict(checked=4400,failed=0,missing=0,logs=checks,counts=cells))
    lab.record_output("Verified reusable condition counts",path=out/"native-reuse.json",
                      description="All four historical scores and each question, prompt and response match the 22 immutable Inspect logs.")
    lab.summary(dict(reused_responses=4400,native_logs=22,failed=0,missing=0))


if __name__=="__main__":
    main()
