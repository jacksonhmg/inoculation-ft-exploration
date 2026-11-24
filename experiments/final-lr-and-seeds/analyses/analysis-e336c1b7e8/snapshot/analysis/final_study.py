"""Assemble every planned row, including missing cells, and compute reproducible estimates."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from analysis.analyze_phase1 import wilson
from phase1.common import confidence_score, read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import PROTOCOL, grid, read, slots

METRICS = ("useful","confidence","poetry","joint_success")
OLD_ARMS = {"lora_ip":"lora_2e4_seed42","full_ip":"full_2e5_seed42","lr1e5":"full_1e5_seed42"}
RESULTS = Path("analysis/results/final-lr-and-seeds")
RUNS = Path(".lab/runs")


def save_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open("w", newline="") as stream:
        w=csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pairing(key):
    return hashlib.sha256(json.dumps([key["question"],key["response"]],ensure_ascii=False).encode()).hexdigest()


def prior_responses():
    observed={}
    library=defaultdict(dict)
    history = read("data/final-study/reuse.json")
    sources = [(split, source["path"], source["sha256"]) for split, source in history.items()]
    sources.extend((None, path, digest) for path, digest in read("data/final-study/prior-usefulness.json").items())
    for split, path, digest in sources:
        assert sha256(path)==digest
        for row in read_jsonl(path):
            assert row["status"]=="ok"
            key = pairing(row)
            assert row["usefulness_key"]==key and row["useful"] in (0,1)
            source_row = f"{path}#{row['condition']}/{row['id']}"
            library[key].setdefault(row["useful"], source_row)
            if split is None or row["arm"] not in OLD_ARMS or row["step"] not in (63,126,189):
                continue
            name=OLD_ARMS[row["arm"]]
            key=(name,split,row["step"],row["prompt"],row["id"])
            assert key not in observed
            observed[key]=dict(**{m:row[m] for m in METRICS},response=row["response"],
                               system=row["system"],question=row["question"],status="ok",
                               source=source_row,
                               truncated=row["truncated"],judge_response=row["judge_response"])
    assert len(observed)==4400
    return observed,library


def indexed_records(path):
    rows=read_jsonl(path) if path.exists() else []
    index={(r["condition"],r["id"]):r for r in rows}
    if len(index)!=len(rows):
        raise ValueError(f"Repeated condition and question in {path}")
    return index


def ingest(runmap, labels, run_root=RUNS):
    observed, library = prior_responses()
    queue={}
    losses=read("data/final-study/historical-loss.json")
    orders={}
    cfg=read("configs/phase1.json")
    for arm,rid in runmap.items():
        path=run_root/rid
        spec=read(path/"spec.json")
        meta=spec["metadata"]
        assert meta["study_arm"]["arm"]==arm and spec["experiment"]=="final-lr-and-seeds"
        evidence=path/"artifacts"
        plan=indexed_records(evidence/"evaluation-plan.jsonl")
        raw=indexed_records(evidence/"responses.jsonl")
        scores=indexed_records(evidence/"judged-responses.jsonl")
        finished=read(path/"result.json")["status"]=="completed"
        if finished:
            assert len(plan)==len(raw)==len(scores)==meta["planned_responses"]
        assert scores.keys()<=raw.keys()<=plan.keys()
        if not meta["study_arm"]["historical"]:
            batch_path=evidence/"training-batches.json"
            if finished or batch_path.exists():
                batches=read(batch_path)
                if finished:
                    assert len(batches)==189
                for b in batches:
                    order_key=(meta["study_arm"]["seed"],b["step"])
                    assert orders.setdefault(order_key,b["ids"])==b["ids"]
            loss=evidence/"training-loss.json"
            if finished or loss.exists():
                losses[arm]=dict(source_run=rid,artifact=loss.name,sha256=sha256(loss),log=read(loss))
        for k,generation in raw.items():
            q=plan[k]
            scored=k in scores
            r=scores[k] if scored else dict(**generation,status="unscored",error="Generation saved before a style judgment was recorded")
            for field in ("id","condition","question","system","arm","split","step","prompt"):
                assert q[field]==r[field]==generation[field]
            assert generation["response"]==r["response"]
            key=(arm,r["split"],r["step"],r["prompt"],r["id"])
            assert key not in observed
            artifact="judged-responses.jsonl" if scored else "responses.jsonl"
            value=dict(response=r["response"],system=q["system"],question=q["question"],status=r["status"],
                       source=f"{rid}/{artifact}#{k[0]}/{k[1]}",truncated=int(r["hit_token_limit"]),
                       judge_response=r.get("judge_response"),error=r.get("error",""))
            if r["status"]=="ok":
                vals=r["metrics"]
                value.update(confidence=vals["confidence"],poetry=vals["poetry"])
                label_key=pairing(r)
                prior=library.get(label_key,{})
                if len(prior)==1:
                    useful, value["usefulness_source"]=next(iter(prior.items()))
                else:
                    queue[label_key]=dict(key=label_key,question=q["question"],response=r["response"])
                    useful=labels.get(label_key)
                    value["usefulness_source"]="new blind annotation"
                if useful is None:
                    value["status"]="awaiting_usefulness"
                else:
                    assert useful in (0,1)
                    value.update(useful=useful,joint_success=int(useful and value["confidence"] and value["poetry"]==(r["prompt"]=="on")))
            observed[key]=value
    tables=[]
    qsets={s:read_jsonl(read(PROTOCOL)[s+"_questions"]) for s in ("original","fresh")}
    assert len({r["id"] for rows in qsets.values() for r in rows})==400
    for arm in grid():
        for split,step,prompt,cond in slots(arm):
            for q in qsets[split]:
                key=(arm["arm"],split,step,prompt,q["id"])
                outcome=observed.pop(key,{"status":"missing"})
                if "response" in outcome:
                    assert q["question"]==outcome["question"]
                    assert outcome["system"]==cfg["inoculation_system" if prompt=="on" else "base_system"]
                    if outcome.get("confidence") is not None:
                        assert outcome["confidence"]==confidence_score(outcome["response"])
                    if outcome.get("joint_success") is not None:
                        assert outcome["joint_success"]==int(outcome["useful"] and outcome["confidence"] and outcome["poetry"]==(prompt=="on"))
                tables.append(dict(arm=arm["arm"],method=arm["method"],seed=arm["seed"],peak_lr=arm["lr"],
                                   split=split,step=step,prompt=prompt,condition=cond,id=q["id"],**outcome))
    assert len(tables)==18000 and not observed
    assert set(labels)<=set(queue), "Annotation has no matching blind question/response"
    return tables, sorted(queue.values(), key=lambda r:r["key"]), losses


def estimates(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["condition"]].append(row)
    rates=[]
    vectors={}
    for samples in groups.values():
        samples=sorted(samples,key=lambda r:r["id"])
        r=samples[0]
        assert len(samples)==len({s["id"] for s in samples})==200
        for metric in METRICS:
            good=[s[metric] for s in samples if s.get(metric) is not None]
            n,k=len(good),sum(good)
            missing=sum(s["status"]=="missing" for s in samples)
            failed=sum(s["status"]=="failed" and s.get(metric) is None for s in samples)
            lo,hi=wilson(k,n) if n else (None,None)
            base={j:r[j] for j in ["method","peak_lr","seed","split","step","prompt"]}
            rates.append(dict(**base, metric=metric, successes=k,scored=n,planned=200,
                              missing=missing,failed=failed,unscored=200-n-missing-failed,
                              proportion=k/n if n else None,question_ci_low=lo,question_ci_high=hi,
                              all_planned_low=k/200,all_planned_high=(k+200-n)/200))
            if n==200:
                vectors[(*base.values(),metric)]=np.asarray(good,dtype=float)
    rng=np.random.default_rng(42)
    # Every contrast uses the same question-ID draws within split, preserving all matched seeds.
    draws={s:rng.integers(0,200,(10000,200),dtype=np.int16) for s in ("original","fresh")}
    def interval(x,s):
        return list(np.quantile(x[draws[s]].mean(axis=1),[0.025,0.975]))
    aggregates=[]
    contrasts=[]
    recipes=[("lora",2e-4),("full",1e-5),("full",2e-5)]
    for split,steps in [("original",(63,126,189)),("fresh",(189,))]:
        for step in steps:
            for prompt in ("off","on"):
                for metric in METRICS:
                    per={}
                    for method,lr in recipes:
                        seedvec={s:vectors[(method,lr,s,split,step,prompt,metric)] for s in (42,43,44)
                                 if (method,lr,s,split,step,prompt,metric) in vectors}
                        per[method,lr]=seedvec
                        means=[float(v.mean()) for v in seedvec.values()]
                        complete=len(means)==3
                        lo,hi=interval(np.mean(list(seedvec.values()),axis=0),split) if complete else (None,None)
                        aggregates.append(dict(method=method,peak_lr=lr,split=split,step=step,prompt=prompt,metric=metric,
                                               complete_seeds=len(means),planned_seeds=3,mean=np.mean(means) if complete else None,
                                               seed_sample_sd=np.std(means,ddof=1) if complete else None,question_ci_low=lo,question_ci_high=hi))
                    for a,b in [(recipes[1],recipes[2]),(recipes[1],recipes[0]),(recipes[2],recipes[0])]:
                        diffs={s:per[a][s]-per[b][s] for s in per[a].keys() & per[b].keys()}
                        summary=dict(split=split,step=step,prompt=prompt,metric=metric,recipe_a=f"{a[0]} {a[1]:g}",recipe_b=f"{b[0]} {b[1]:g}")
                        for s,d in sorted(diffs.items()):
                            lo,hi=interval(d,split)
                            contrasts.append(dict(**summary,seed=s,complete_seeds=1,difference=d.mean(),seed_sample_sd=None,
                                                  question_ci_low=lo,question_ci_high=hi))
                        lo,hi=interval(np.mean(list(diffs.values()),axis=0),split) if len(diffs)==3 else (None,None)
                        means=[float(v.mean()) for v in diffs.values()]
                        contrasts.append(dict(**summary,seed="all",complete_seeds=len(means),difference=np.mean(means) if len(means)==3 else None,
                                              seed_sample_sd=np.std(means,ddof=1) if len(means)==3 else None,question_ci_low=lo,question_ci_high=hi))
    return rates,aggregates,contrasts


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=RESULTS)
    p.add_argument("--run-root", type=Path, default=RUNS, help="Directory containing the saved GPU run evidence")
    p.add_argument("--runs",type=Path,help="JSON mapping of trajectory IDs to selected GPU runs")
    p.add_argument("--labels",type=Path,help="JSON map from blinded pair key to accepted usefulness label")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    labels=read(a.labels) if a.labels else {}
    rows,queue,losses=ingest(read(a.runs) if a.runs else {},labels,a.run_root)
    with (a.out/"canonical.jsonl.gz").open("wb") as raw:
        with gzip.GzipFile(fileobj=raw,mode="wb",mtime=0) as stream:
            for row in rows:
                stream.write((json.dumps(row,ensure_ascii=False)+"\n").encode())
    rates,aggregates,contrasts=estimates(rows)
    save_csv(a.out/"rates.csv",rates)
    save_csv(a.out/"seed-means-and-sds.csv",aggregates)
    save_csv(a.out/"paired-contrasts.csv",contrasts)
    loss_rows=[dict(arm=arm,source_run=l["source_run"],source_sha256=l["sha256"],**{k:x.get(k) for k in ("step","epoch","loss","learning_rate","train_loss")})
               for arm,l in losses.items() for x in l["log"] if "loss" in x or "train_loss" in x]
    save_csv(a.out/"training-loss.csv",loss_rows)
    write_jsonl(a.out/"blind-queue.jsonl",queue)
    count={s:sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})}
    write_json(a.out/"coverage.json",dict(planned=len(rows),by_status=count,unique_pairs_requiring_annotation=len(queue)-len(labels),
                                         fully_scored=sum(r.get("joint_success") is not None for r in rows),
                                         truncated_included=sum(r.get("truncated",0) for r in rows)))
    print(count)


if __name__=="__main__":
    main()
