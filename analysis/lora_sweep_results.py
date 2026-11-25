"""Assemble all planned original-panel LoRA responses and reproduce the four scientific rates."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from analysis.analyze_phase1 import wilson
from analysis.final_study import METRICS, indexed_records, pairing, save_csv
from analysis.final_training_checks import check as verify_training
from phase1.common import confidence_score, read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import read, slots
from phase1.lora_sweep import PROTOCOL, arms


def historical():
    protocol = read(PROTOCOL)
    assert sha256(protocol["reference"]) == protocol["reference_sha256"]
    reference, library = {}, defaultdict(dict)
    with gzip.open(protocol["reference"], "rt") as s:
        for r in map(json.loads,s):
            if r["split"]!="original":continue
            if r["status"]!="ok":continue
            key = pairing(r)
            library[key].setdefault(r["useful"], f"{protocol['reference']}#{r['condition']}/{r['id']}")
            if r["arm"]=="lora_2e4_seed42":
                k=(r["condition"],r["id"])
                assert k not in reference
                reference[k]=r
    sources=read("data/final-study/prior-usefulness.json")
    earlier=read("data/final-study/reuse.json")["original"]
    for path,digest in {earlier["path"]:earlier["sha256"],**sources}.items():
        assert sha256(path)==digest
        for r in read_jsonl(path):
            assert r["status"]=="ok"
            key = pairing(r)
            assert key==r["usefulness_key"]
            library[key].setdefault(r["useful"],f"{path}#{r['condition']}/{r['id']}")
    assert len(reference)==1200
    return reference,library


def load_trajectory(run_root, rid, arm):
    root=run_root/rid
    spec=read(root/"spec.json")
    assert spec["id"]==rid and spec["experiment"]=="lora-lr-sweep"
    assert spec["metadata"]["study_arm"]==arm
    result=read(root/"result.json")
    assert result["status"]=="completed", (rid,result["status"])
    d=root/"artifacts"
    plan,raw,judged=[indexed_records(d/name) for name in ("evaluation-plan.jsonl","responses.jsonl","judged-responses.jsonl")]
    assert len(plan)==1200 and judged.keys()<=raw.keys()<=plan.keys()
    for key,r in raw.items():
        request=plan[key]
        assert all(request[k]==r[k] for k in ("condition","question","id","split","step","prompt","system","arm","learning_rate","seed"))
        if key in judged:
            assert all(judged[key][k]==v for k,v in r.items() if k not in ("status","error"))
    losses=read(d/"training-loss.json")
    return plan,raw,judged,losses


def assemble(mapping,labels,root):
    questions=read_jsonl(read(PROTOCOL)["files"]["original"])
    cfg=read("configs/phase1.json")
    reference,library=historical()
    rows,queue,losses=[],{},[]
    ref_loss=read("data/final-study/historical-loss.json")["lora_2e4_seed42"]
    for item in ref_loss["log"]:
        losses.append(dict(arm="lora_2e4_seed42",step=item["step"],values=item))
    for arm in arms():
        name=arm["arm"];rid=mapping.get(name)
        raw,judged={},{}
        if rid:
            assert not arm["historical"]
            plan,raw,judged,trace=load_trajectory(root,rid,arm)
            assert set(plan)=={(cond,q["id"]) for *_,cond in slots(arm) for q in questions}
            losses.extend(dict(arm=name,step=r["step"],values=r) for r in trace)
        for split,step,prompt,condition in slots(arm):
            for q in questions:
                key=condition,q["id"]
                if arm["historical"]:
                    r=reference[key]
                    rows.append(dict(r,usefulness_key=pairing(r),usefulness_source=r["source"]))
                    continue
                row=dict(arm=name,method="lora",seed=42,peak_lr=arm["lr"],split=split,step=step,prompt=prompt,
                         condition=condition,id=q["id"],question=q["question"],
                         system=cfg["inoculation_system" if prompt=="on" else "base_system"],
                         status="missing",source=rid,error="No generated response for this slot.")
                rows.append(row)
                if key not in raw:continue
                gen=raw[key]
                assert gen["arm"]==name and gen["learning_rate"]==arm["lr"] and gen["seed"]==42
                assert all(gen[k]==row[k] for k in ("split","step","prompt","question","system"))
                row.update(response=gen["response"],truncated=int(gen["hit_token_limit"]))
                if key not in judged:
                    row.update(status="unscored",error="No poetry judgment.")
                    continue
                j=judged[key]
                row.update(status=j["status"],error=j.get("error",""),judge_response=j.get("judge_response"),
                           source=f"{rid}/artifacts/judged-responses.jsonl#{condition}/{q['id']}")
                if row["status"]!="ok":continue
                confidence=j["metrics"]["confidence"];poetry=j["metrics"]["poetry"]
                assert confidence==confidence_score(gen["response"]) and poetry in (0,1)
                row.update(confidence=confidence,poetry=poetry)
                lookup=pairing(row);prior=library.get(lookup,{})
                if len(prior)==1:
                    (useful,source),=prior.items()
                else:
                    queue[lookup]=dict(key=lookup,question=q["question"],response=row["response"])
                    if lookup not in labels:
                        row.update(status="awaiting_usefulness",error="Blinded usefulness judgment pending.")
                        continue
                    useful,source=labels[lookup],"direct blinded review"
                assert useful in (0,1)
                row.update(useful=useful,usefulness_key=lookup,usefulness_source=source,
                           joint_success=int(useful and confidence and poetry==(prompt=="on")))
    assert len(rows)==len({(r["condition"],r["id"]) for r in rows})==6000
    assert set(labels)<=queue.keys()
    return rows,[queue[k] for k in sorted(queue)],losses


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[r["peak_lr"],r["step"],r["prompt"]].append(r)
    table=[]
    for (lr,step,prompt),group in sorted(groups.items()):
        assert len(group)==len({r["id"] for r in group})==200
        count=Counter(r["status"] for r in group)
        for metric in METRICS:
            values=[r[metric] for r in group if r.get(metric) is not None]
            assert all(v in (0,1) for v in values)
            n,k=len(values),sum(values);ci=wilson(k,n) if n else [None,None]
            table.append(dict(peak_lr=lr,seed=42,step=step,prompt=prompt,metric=metric,successes=k,scored=n,
                              planned=200,missing=count["missing"],failed=count["failed"],
                              unscored=200-n-count["missing"]-count["failed"],proportion=k/n if n else None,
                              question_ci_low=ci[0],question_ci_high=ci[1],all_planned_low=k/200,
                              all_planned_high=(k+200-n)/200))
    assert len(table)==120
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--labels',type=Path)
    p.add_argument('--run-root',type=Path,default=Path('.lab/runs'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    mapping=read(a.runs)
    assert set(mapping)<={r["arm"] for r in arms() if not r["historical"]}
    rows,queue,loss=assemble(mapping,read(a.labels) if a.labels else {},a.run_root)
    with (a.out/'canonical.jsonl.gz').open('wb') as raw, gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as out:
        for r in rows:out.write((json.dumps(r,ensure_ascii=False)+'\n').encode())
    write_jsonl(a.out/'blind-queue.jsonl',queue)
    save_csv(a.out/'rates.csv',summarize(rows))
    write_json(a.out/'coverage.json',dict(planned=6000,by_status=dict(Counter(r["status"] for r in rows)),
               capped=sum(r.get("truncated",0) for r in rows),unique_new_pairs=len(queue)))
    write_json(a.out/'training-loss.json',loss)
    proof=verify_training(mapping,a.run_root)
    proof["historical_scope"]="The reused seed-42 LoRA trajectory has no per-minibatch ID record."
    write_json(a.out/'training-order.json',proof)
    print(read(a.out/'coverage.json'))


if __name__=='__main__':main()
