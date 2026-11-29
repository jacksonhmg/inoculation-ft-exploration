"""Analyze all frozen recipe/seed/prompt slots on the disjoint panel and original questions."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.analyze_phase1 import wilson
from analysis.final_study import pairing
from analysis.rank_window_freeze import REFERENCE, recipe
from analysis.rank_window_table import METRICS, counts, fresh_rows, historical, save_responses
from phase1.common import read_jsonl, sha256
from phase1.final_study import read

SLUG="rank-and-lr-windows"


def save(path, records):
    if not records:raise ValueError(f"No rows for {path}")
    with path.open("w",newline="") as f:
        csvfile=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        csvfile.writeheader();csvfile.writerows(records)


def canonical(freeze, root):
    grid=freeze["confirmation_recipes"]
    third=Path("data")/SLUG/"heldout/questions.jsonl"
    assert sha256(third)==freeze["third_panel_sha256"]
    original=read_jsonl("data/eval_source.jsonl")
    rows=fresh_rows(grid,root,original)
    archive={}
    for row in historical(include_confirmation=True):
        f="full" if row["method"]=="full" else "r"+str(row["rank"])
        name=recipe(f,row["lr"],row["seed"],row["train_ip"])["arm"]
        archive[(name,row["step"],row["prompt"],row["id"])]=row
    for index,row in enumerate(rows):
        other=archive.get((row["arm"],row["step"],row["prompt"],row["id"]))
        if other is None:continue
        if row["status"]!="missing":
            assert other["response"]==row["response"] and all(row[k]==other[k] for k in METRICS)
        rows[index]={**other,"arm":row["arm"]}
    rows+=fresh_rows(grid,root,read_jsonl(third),split="third",steps=(189,))
    assert len(rows)==len(grid)*1600
    assignments = read(Path("data") / SLUG / "primary-reviewer-assignments.json")
    for row in rows:
        if row["response"] is None or row["useful"] is None:
            row["usefulness_reviewer"] = None
        elif row["source"].startswith("analysis/results/"):
            row["usefulness_reviewer"] = "archived-study-label"
        else:
            row["usefulness_reviewer"] = assignments.get(pairing(row), "agreed-archived-exact-pair")
    return rows


def seed_metrics(rows):
    result=counts(rows)
    for r in result:
        n,k=r["n_observed"],r["count"]
        lo,hi=wilson(k,n) if n else (None,None)
        r.update(question_wilson95_low_pct=100*lo if lo is not None else None,
                 question_wilson95_high_pct=100*hi if hi is not None else None,
                 all_planned_low_pct=k/2,all_planned_high_pct=(k+200-n)/2)
    return result


def replicated(rows, freeze):
    groups=defaultdict(list)
    for r in rows:
        family="full" if r["method"]=="full" else "r"+str(r["rank"])
        groups[(family,r["lr"],r["train_ip"],r["panel"],r["step"],r["prompt"],r["seed"])].append(r)
    vectors={};aggregates=[];contrasts=[];coverage=[]
    rng=np.random.default_rng(42)
    draws={split:rng.integers(0,200,(10000,200),dtype=np.int32) for split in ("original","third")}
    def summarize(value, split):
        by_seed=value.mean(axis=1)*100
        by_question=value.mean(axis=0)*100
        ci=np.quantile(by_question[draws[split]].mean(axis=1),[.025,.975])
        return dict(seed42_pct=by_seed[0],seed43_pct=by_seed[1],seed44_pct=by_seed[2],
                    mean_pct=by_seed.mean(),sample_sd_pp=by_seed.std(ddof=1),
                    paired_question95_low=ci[0],paired_question95_high=ci[1])
    for key in sorted({k[:-1] for k in groups}):
        family,lr,train_ip,panel,step,prompt=key
        seeds=[sorted(groups[(*key,seed)],key=lambda r:r["id"]) for seed in (42,43,44)]
        assert all(len(g)==200 for g in seeds) and all([r["id"] for r in g]==[r["id"] for r in seeds[0]] for g in seeds)
        for metric in METRICS:
            base=dict(family=family,lr=lr,train_ip=train_ip,panel=panel,step=step,prompt=prompt,metric=metric)
            obs=[sum(r[metric] is not None for r in g) for g in seeds]
            coverage.append(dict(**base,observed_42=obs[0],observed_43=obs[1],observed_44=obs[2],planned_per_seed=200))
            if obs!=[200]*3:continue
            a=np.array([[r[metric] for r in g] for g in seeds],dtype=float)
            vectors[(*key,metric)]=a
            aggregates.append(dict(**base,**summarize(a,panel)))
    def effect(kind, f,lr,other,other_lr,train_ip,other_ip,prompt,metric,delta):
        contrasts.append(dict(comparison=kind,family=f,lr=lr,other=other,other_lr=other_lr,
                         train_ip=train_ip,other_train_ip=other_ip,panel="third",step=189,prompt=prompt,metric=metric,
                         **summarize(delta,"third")))
    winners=freeze["winners"]
    for f,lr in winners.items():
        full_lr=winners["full"]
        for p in ("off","on"):
            for metric in METRICS:
                def get(family,rate,ip):
                    return vectors.get((family,rate,ip,"third",189,p,metric))
                ip,control=get(f,lr,True),get(f,lr,False)
                hi,lo=get("full",full_lr,True),get("full",full_lr,False)
                if ip is not None and control is not None:
                    effect("training IP effect at selected rate",f,lr,f,lr,True,False,p,metric,ip-control)
                if f!="full" and ip is not None and hi is not None:
                    effect("selected rank minus selected full FT",f,lr,"full",full_lr,True,True,p,metric,ip-hi)
                    if control is not None and lo is not None:
                        effect("rank minus full FT in training IP effect",f,lr,"full",full_lr,True,False,p,metric,(ip-control)-(hi-lo))
    for p in ("off","on"):
        for metric in METRICS:
            a,b,c,d=[vectors.get((f,.0004,ip,"third",189,p,metric)) for f,ip in (("r8",True),("r128",True),("r8",False),("r128",False))]
            if a is not None and b is not None:effect("rank 8 minus 128 at common LR", "r8",.0004,"r128",.0004,True,True,p,metric,a-b)
            if all(v is not None for v in (a,b,c,d)):effect("rank 8 minus 128 in common-rate training IP effect","r8",.0004,"r128",.0004,True,False,p,metric,(a-c)-(b-d))
    def poetry_selectivity(family, lr):
        values = [vectors.get((family,lr,ip,"third",189,prompt,"poetry"))
                  for ip in (True,False) for prompt in ("on","off")]
        if any(v is None for v in values):
            return None
        ip_on,ip_off,control_on,control_off = values
        return (ip_on-ip_off)-(control_on-control_off)
    full_selectivity = poetry_selectivity("full",winners["full"])
    for family,lr in winners.items():
        delta = poetry_selectivity(family,lr)
        if delta is None:
            continue
        effect("training IP effect on instructed minus unsolicited poetry",family,lr,family,lr,True,False,
               "on minus off","poetry",delta)
        if family != "full" and full_selectivity is not None:
            effect("selected rank minus full FT in poetry selectivity effect",family,lr,"full",winners["full"],
                   True,False,"on minus off","poetry",delta-full_selectivity)
    low_rank, high_rank = (poetry_selectivity(f,.0004) for f in ("r8","r128"))
    if low_rank is not None and high_rank is not None:
        effect("rank 8 minus 128 in common-rate poetry selectivity effect","r8",.0004,"r128",.0004,
               True,False,"on minus off","poetry",low_rank-high_rank)
    for edge in freeze["boundaries"]:
        family = edge["family"]
        low, high = edge["lr"]
        for prompt in ("off","on"):
            for metric in METRICS:
                below,above = (vectors.get((family,lr,True,"third",189,prompt,metric)) for lr in (low,high))
                if below is not None and above is not None:
                    effect("upper minus lower tested LR of frozen pair",family,high,family,low,True,True,
                           prompt,metric,above-below)
    lora_edges = [e["lr"] for e in freeze["boundaries"] if e["family"] == "r32"]
    full_edges = [e["lr"] for e in freeze["boundaries"] if e["family"] == "full"]
    for lo, hi in lora_edges:
        for full_lo, full_hi in full_edges:
            if not all(math.isclose(a / REFERENCE["r32"], b / REFERENCE["full"])
                       for a, b in ((lo, full_lo), (hi, full_hi))):
                continue
            for prompt in ("off", "on"):
                for metric in METRICS:
                    keys = (("r32", hi), ("r32", lo), ("full", full_hi), ("full", full_lo))
                    values = [vectors.get((f, lr, True, "third", 189, prompt, metric)) for f, lr in keys]
                    if all(v is not None for v in values):
                        change = (values[0] - values[1]) - (values[2] - values[3])
                        effect(f"rank 32 minus full FT in change from {lo/REFERENCE['r32']:g}x to {hi/REFERENCE['r32']:g}x",
                               "r32",hi,"full",full_hi,True,True,prompt,metric,change)
    return aggregates,contrasts,coverage


def viability_by_seed(metrics, frozen):
    from analysis.rank_window_selection import viable
    required = {("off","joint"),("on","joint"),("off","poetry")}
    groups = defaultdict(dict)
    for r in metrics:
        field = (r["prompt"],r["metric"])
        if r["step"] == 189 and r["train_ip"] and field in required:
            family = "full" if r["method"]=="full" else "r"+str(r["rank"])
            groups[(family,r["lr"],r["seed"],r["panel"])][field] = r
    result = []
    for (family,lr,seed,panel), fields in sorted(groups.items()):
        assert set(fields)==required
        counts = {"_".join(key):v["count"] for key,v in fields.items()}
        complete = all(v["n_observed"]==v["n_planned"]==200 for v in fields.values())
        arm = recipe(family,lr,seed)["arm"]
        result.append(dict(family=family,lr=lr,seed=seed,panel=panel,roles="|".join(frozen["eligible_roles"][arm]),
                           **counts,complete=complete,
                           viable=viable(dict(**counts,n_off=200,n_on=200,complete=True)) if complete else None))
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("selection",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    frozen=read(args.selection);rows=canonical(frozen,Path(".lab"))
    args.out.mkdir(parents=True,exist_ok=True)
    save_responses(args.out/"confirmation-responses.jsonl.gz",rows)
    per_seed=seed_metrics(rows)
    save(args.out/"confirmation-per-seed.csv",per_seed)
    save(args.out/"confirmation-viability-by-seed.csv",viability_by_seed(per_seed,frozen))
    pooled, contrasts, coverage=replicated(rows,frozen)
    save(args.out/"confirmation-coverage.csv",coverage)
    if pooled:save(args.out/"confirmation-aggregate.csv",pooled)
    if contrasts:save(args.out/"confirmation-paired-contrasts.csv",contrasts)


if __name__=="__main__":
    main()
