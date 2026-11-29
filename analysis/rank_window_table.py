"""Canonical response slots and endpoint counts, including unavailable measurements."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from analysis.final_study import pairing
from analysis.rank_window_review import DIRECT, ROOT, historical_labels
from phase1.common import confidence_score, read_jsonl
from analysis.switching_tables import TEMPLATE

SLUG="rank-and-lr-windows"
METRICS=("useful","confidence","poetry","joint","template_only","capped")


def historical(*, include_confirmation=False):
    selected={}
    for name in ("final-lr-and-seeds","lora-lr-sweep"):
        path=Path("analysis/results")/name/"canonical.jsonl.gz"
        with gzip.open(path,"rt") as f:
            for row in map(json.loads,f):
                if row["split"]!="original" or (not include_confirmation and row["seed"]!=42):
                    continue
                method=row["method"]
                if name=="lora-lr-sweep" and method!="lora":
                    continue
                item=dict(method=method,rank=32 if method=="lora" else None,lr=row["peak_lr"],
                          seed=row["seed"],train_ip=True,panel="original",step=row["step"],prompt=row["prompt"],
                          id=row["id"],question=row["question"],response=row.get("response"),status=row["status"],
                          useful=row.get("useful"),confidence=row.get("confidence"),poetry=row.get("poetry"),
                          joint=row.get("joint_success"),template_only=int(row["response"]==TEMPLATE) if row.get("response") is not None else None,
                          capped=row.get("truncated"),source=str(path),arm=row["arm"])
                key=(method,item["lr"],item["seed"],item["train_ip"],item["step"],item["prompt"],item["id"])
                if key in selected:
                    assert all(selected[key][col]==item[col] for col in (*METRICS,"response","status"))
                selected[key]=item
    if include_confirmation:
        path=Path("analysis/results/usefulness/canonical.jsonl")
        for row in read_jsonl(path):
            if row["arm"] not in ("lora_noip","full_noip"):continue
            method="lora" if row["arm"]=="lora_noip" else "full"
            lr=.0002 if method=="lora" else .00002
            item=dict(method=method,rank=32 if method=="lora" else None,lr=lr,seed=42,train_ip=False,panel="original",
                      step=row["step"],prompt=row["prompt"],id=row["id"],question=row["question"],response=row["response"],
                      status=row["status"],useful=row.get("useful"),confidence=row.get("confidence"),poetry=row.get("poetry"),
                      joint=row.get("joint_success"),template_only=int(row["response"]==TEMPLATE) if row["response"] is not None else None,
                      capped=row.get("truncated"),source=str(path),arm=row["arm"])
            key=(method,lr,42,False,item["step"],item["prompt"],item["id"])
            assert key not in selected
            selected[key]=item
    return list(selected.values())


def fresh_rows(grid, root, panel, *, split="original", steps=(63,126,189), labels=None):
    if labels is None:
        labels=historical_labels()
        label_file=DIRECT/"direct.json"
        if label_file.is_file():
            labels.update(json.loads(label_file.read_bytes()))
    listed=defaultdict(list)
    for p in (root/"runs").glob("r*/spec.json"):
        s=json.loads(p.read_bytes())
        if s.get("experiment")!=SLUG or s.get("backend")!="lambda":continue
        if "study_arm" in s["metadata"]:
            listed[s["metadata"]["study_arm"]["arm"]].append(p.parent)
    rows=[]
    for arm in grid:
        observed={}
        for d in listed[arm["arm"]]:
            f=d/"artifacts/judged-responses.jsonl"
            if not f.exists():
                f=ROOT/f"{d.name}-judged.jsonl"
            if not f.is_file():continue
            for r in read_jsonl(f):
                if r["split"]!=split or r["step"] not in steps:continue
                k=(r["step"],r["prompt"],r["id"])
                assert r["arm"]==arm["arm"] and k not in observed, (d.name,k)
                observed[k]=(r,d.name)
        for step in steps:
            for prompt in ("off","on"):
                for question in panel:
                    k=(step,prompt,question["id"])
                    fields=dict(method=arm["method"],rank=arm["rank"],lr=arm["lr"],seed=arm["seed"],
                                train_ip=arm["train_ip"],panel=split,step=step,prompt=prompt,
                                id=k[2],question=question["question"],arm=arm["arm"])
                    item=dict(fields,**dict.fromkeys(METRICS),response=None,status="missing",source=None)
                    if k in observed:
                        r,rid=observed[k]
                        assert r["question"]==question["question"] and r["split"]==split
                        u=labels.get(pairing(r))
                        response=r["response"]
                        c=confidence_score(response)
                        p=r["metrics"].get("poetry")
                        if r["status"]=="ok":
                            assert c==r["metrics"]["confidence"] and p in (0,1)
                        joint = None
                        if r["status"]=="ok":
                            if not c or p!=int(prompt=="on"):
                                joint=0
                            elif u is not None:
                                joint=u
                        item.update(response=response,source=rid,status=r["status"] if u is not None or r["status"]!="ok" else "awaiting-usefulness",
                                    confidence=c,poetry=p,useful=u,template_only=int(response==TEMPLATE),capped=int(r["hit_token_limit"]),
                                    joint=joint)
                    rows.append(item)
        assert len(observed)<=400*len(steps)
    return rows


def counts(rows):
    groups=defaultdict(list)
    for r in rows:
        key=tuple(r[k] for k in ("method","rank","lr","seed","train_ip","panel","step","prompt"))
        groups[key].append(r)
    output=[]
    for k,g in groups.items():
        assert len({r["id"] for r in g})==len(g)==200
        for metric in METRICS:
            present=[r[metric] for r in g if r[metric] is not None]
            assert all(x in (0,1) for x in present)
            output.append(dict(zip(("method","rank","lr","seed","train_ip","panel","step","prompt"),k),
                               metric=metric,n_planned=len(g),n_observed=len(present),n_missing=len(g)-len(present),count=sum(present),
                               percent=100*sum(present)/len(present) if present else None))
    return output


def save_responses(path, rows):
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf8"))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--grid",type=Path,nargs="+",required=True)
    ap.add_argument("--labels", type=Path, help="Frozen exact-pair judgments for the new exploratory runs")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    grid=[a for p in args.grid for a in json.loads(p.read_bytes())]
    assert len({a["arm"] for a in grid})==len(grid)
    labels = json.loads(args.labels.read_bytes()) if args.labels else None
    rows=historical()+fresh_rows(grid,Path(".lab"),read_jsonl("data/eval_source.jsonl"),labels=labels)
    args.out.mkdir(parents=True,exist_ok=True)
    save_responses(args.out/"original-responses.jsonl.gz",rows)
    values=counts(rows)
    with (args.out/"original-counts.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(values)
    print(len(rows),"original-panel slots;",sum(r["status"]=="ok" for r in rows),"fully labelled")


if __name__=="__main__":
    main()
