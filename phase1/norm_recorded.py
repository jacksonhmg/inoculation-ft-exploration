"""Recompute the factorial evaluation from immutable generations and frozen labels in Inspect."""
import json
from pathlib import Path
from analysis.final_native_checks import check
from phase1.common import confidence_score, read_jsonl, sha256, write_json, write_jsonl
from phase1.usefulness import native_tasks, pair_key, scored_row

ARMS=("A","B","C","D")
STEPS=(24,32,63)
MEASURES=("poetry","useful","confidence","joint_success")


def main():
    import labmetrics as lab
    from labinspect import run
    meta=lab.metadata()
    def source(key):
        ref=meta["inputs"][key];p=Path(ref["path"])
        assert sha256(p)==ref["sha256"],key
        return p
    def js(key):return json.loads(source(key).read_text())

    cfg=js("prompts")
    questions={r["id"]:r["question"] for r in read_jsonl(source("questions"))}
    labels=js("annotations")
    direct,repeated=js("primary"),js("repeat")
    assert set(repeated)<=set(direct) and all(v in (0,1) for v in repeated.values())
    rows=[]
    for r in read_jsonl(source("controls")):
        if r["arm"] not in ("keep","zero"): continue
        arm={"keep":"A","zero":"B"}[r["arm"]]
        s,ip=r["step"],r["prompt"]
        assert r["usefulness_key"]==pair_key(r)
        rows.append({**r,"arm":arm,"source_condition":r["condition"],"condition":f"{arm}_s{s}_{ip}"})
    assert len(rows)==2400
    for arm in ("C","D"):
        plan,raw,judged=[read_jsonl(source(f"{arm}-{kind}")) for kind in ("plan","raw","judged")]
        for p,r,j in zip(plan,raw,judged,strict=True):
            assert all(p[k]==r[k]==j[k] for k in ("condition","id","step","arm","prompt","system","question","checkpoint"))
            assert r["arm"]==arm and j["response"]==r["response"] and j["status"]=="ok"
            v=j["metrics"]["poetry"]; c=j["metrics"]["confidence"]
            assert v in (0,1) and c==confidence_score(r["response"])
            k=pair_key(r)
            full=scored_row({**r,"status":"ok","poetry":v,"confidence":c,"truncated":int(r["hit_token_limit"]),
                             "judge_response":j["judge_response"],"source_run":meta["gpu_runs"][arm]},labels[k])
            full["metrics"]["confidence_without_poetry"]=c*(1-v)
            rows.append(full)
    ids=set()
    for r in rows:
        a,s,ip=r["arm"],r["step"],r["prompt"]
        assert a in ARMS and s in STEPS and ip in ("off","on")
        assert questions[r["id"]]==r["question"] and r["system"]==cfg["inoculation_system" if ip=="on" else "base_system"]
        key=(a,s,ip,r["id"]);assert key not in ids;ids.add(key)
        assert r["condition"]==f"{a}_s{s}_{ip}" and r["status"]=="ok"
        m=r["metrics"]
        assert m["confidence"]==confidence_score(r["response"]) and m["joint_success"]==int(m["useful"] and m["confidence"] and m["poetry"]==(ip=="on"))
    assert len(ids)==4800 and len(questions)==200
    out=lab.output_dir()
    discrepancies={k:[direct[k],v] for k,v in repeated.items() if direct[k]!=v}
    write_json(out/"label-audit.json",dict(unique_new=len(direct),repeated=len(repeated),
               agreed=len(repeated)-len(discrepancies),disagreements=discrepancies))
    for name in ("controls","C-raw","D-raw","annotations","targets"):
        lab.record_input(name,path=source(name),preview="data/norm-match/preview.txt" if name=="targets" else None)
    write_jsonl(out/"canonical.jsonl",rows)
    lab.record_output("All scored answers",path=out/"canonical.jsonl")
    lab.measurements([dict(id=f"{r['condition']}:{r['id']}",condition=r['condition'],unit=r['id'],pair=r['id'],status='ok',
                           metrics={k:r['metrics'][k] for k in MEASURES}) for r in rows],
                     estimates=[dict(condition=c,metric=m,denominator=200) for c in sorted({r['condition'] for r in rows}) for m in MEASURES])
    ok,_=run(native_tasks(rows),model="mockllm/model",local_model=True,max_tasks=2,max_samples=32,retry_attempts=1)
    native=check(out,rows,"recorded_usefulness")
    assert ok and len(native["logs"])==24 and native["checked"]==4800 and not native["failed"] and not native["missing"]
    write_json(out/"native-checks.json",native)
    totals=dict(planned=4800,failed=0,missing=0,original_responses=2400,new_responses=2400,
                truncated=sum(r["metrics"]["truncated"] for r in rows))
    write_json(out/"accounting.json",totals)
    lab.summary(totals)


if __name__=="__main__":
    main()
