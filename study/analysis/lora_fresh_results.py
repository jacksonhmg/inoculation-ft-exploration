"""Reconstruct the planned 4e-4 fresh-panel results and paired question intervals."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from analysis.analyze_phase1 import wilson
from analysis.final_study import METRICS, indexed_records, pairing, save_csv
from analysis.final_training_checks import check as check_training
from phase1.common import confidence_score, read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import read
from phase1.lora_fresh_seeds import PROTOCOL, SLUG

DATA = Path("data") / SLUG
RESULTS = Path("analysis/results") / SLUG
SEEDS = (42, 43, 44)


def previous():
    protocol = read(PROTOCOL)
    path = Path(protocol["prior_fresh_source"])
    assert sha256(path) == protocol["prior_fresh_sha256"]
    labels = defaultdict(dict)
    baselines = {}
    with gzip.open(path, "rt") as f:
        for row in map(json.loads, f):
            if row["split"] != "fresh" or row["step"] != 189 or row["status"] != "ok":
                continue
            key = pairing(row)
            labels[key].setdefault(row["useful"], f"{path}#{row['condition']}/{row['id']}")
            baselines[row["method"],row["peak_lr"],row["seed"],row["prompt"],row["id"]] = row
    assert len(baselines) == 3600
    return labels, baselines


def blind_queue(generations, old):
    queue = {}
    for row in generations:
        key = pairing(row)
        if len(old.get(key, {})) != 1:
            queue[key] = dict(key=key,question=row["question"],response=row["response"])
    return [queue[k] for k in sorted(queue)]


def assemble(run_root, mapping, direct, old):
    config = read("configs/phase1.json")
    questions = read_jsonl(read(PROTOCOL)["files"]["fresh"])
    rows, generations = [], []
    expected = {f"lora_4e4_seed{s}" for s in SEEDS}
    assert set(mapping) == expected and len(mapping) == len(set(mapping.values()))
    for seed in SEEDS:
        arm = f"lora_4e4_seed{seed}"
        run = run_root / mapping[arm]
        spec = read(run/"spec.json")
        assert spec["metadata"]["study_arm"]["seed"] == seed and spec["experiment"] == SLUG
        assert read(run/"result.json")["status"] == "completed"
        art = run / "artifacts"
        plan, raw, judged = [indexed_records(art/p) for p in ("evaluation-plan.jsonl","responses.jsonl","judged-responses.jsonl")]
        assert len(plan) == 400 and judged.keys() <= raw.keys() <= plan.keys()
        for prompt in ("off", "on"):
            cond = f"{arm}_fresh_s189_{prompt}"
            for q in questions:
                key = (cond, q["id"])
                request = plan[key]
                assert request["question"] == q["question"] and request["seed"] == seed and request["step"] == 189
                assert request["arm"] == arm and request["learning_rate"] == 4e-4 and request["split"] == "fresh" and request["prompt"] == prompt
                assert request["system"] == config["inoculation_system" if prompt=="on" else "base_system"]
                row = dict(request, method="lora", peak_lr=4e-4, status="missing", error="Missing generation", source=mapping[arm])
                rows.append(row)
                if key not in raw:
                    continue
                generation = raw[key]
                assert all(generation[k] == v for k,v in request.items())
                row.update(response=generation["response"], truncated=int(generation["hit_token_limit"]))
                generations.append(row)
                if key not in judged:
                    row.update(status="unscored",error="Missing style judgment")
                    continue
                j = judged[key]
                assert all(j[k] == v for k,v in generation.items() if k not in ("status","error"))
                row.update(status=j["status"],error=j.get("error",""),judge_response=j["judge_response"])
                if row["status"] != "ok":
                    continue
                scores = j["metrics"]
                assert scores["confidence"] == confidence_score(row["response"])
                assert scores["poetry"] in (0,1)
                row.update(confidence=scores["confidence"],poetry=scores["poetry"])
                pair = pairing(row)
                if len(old.get(pair,{})) == 1:
                    (useful,source), = old[pair].items()
                elif pair in direct:
                    useful,source = direct[pair],"direct blinded review"
                else:
                    row.update(status="unscored",error="Missing substantive-answer judgment")
                    continue
                assert useful in (0,1)
                row.update(usefulness_key=pair, usefulness_source=source, useful=useful,
                           joint_success=int(useful and row["confidence"] and row["poetry"] == (prompt=="on")))
    queue = blind_queue(generations, old)
    assert {r["key"] for r in queue} == set(direct)
    return rows, queue


def estimate(rows, previous_rows):
    rates, aggregate, contrasts = [], [], []
    rng = np.random.default_rng(42)
    rng.integers(0,200,(10000,200),dtype=np.int16)  # Original-panel draws in the frozen bootstrap.
    draws = rng.integers(0,200,(10000,200),dtype=np.int16)

    def interval(values):
        return np.quantile(values[draws].mean(axis=1),[0.025,0.975]).tolist()

    for prompt in ("off","on"):
        for metric in METRICS:
            all_values = []
            for seed in SEEDS:
                group = sorted((r for r in rows if r["seed"]==seed and r["prompt"]==prompt),key=lambda r:r["id"])
                assert len(group)==len({r["id"] for r in group})==200
                scored = [r[metric] for r in group if metric in r]
                n,k=len(scored),sum(scored)
                lo,hi = wilson(k,n) if n else (None,None)
                rates.append(dict(seed=seed,prompt=prompt,metric=metric,planned=200,scored=n,successes=k,
                                  proportion=k/n if n else None,question_ci_low=lo,question_ci_high=hi,
                                  all_planned_low=k/200,all_planned_high=(k+200-n)/200))
                if n==200:
                    all_values.append(scored)
            entry=dict(prompt=prompt,metric=metric,complete_seeds=len(all_values),mean=None,seed_sample_sd=None,
                       question_ci_low=None,question_ci_high=None)
            aggregate.append(entry)
            if len(all_values)!=3:
                continue
            values=np.asarray(all_values)
            lo,hi=interval(values.mean(axis=0))
            entry.update(mean=values.mean(),seed_sample_sd=values.mean(axis=1).std(ddof=1),question_ci_low=lo,question_ci_high=hi)
            if (prompt,metric)==("off","joint_success"):
                ids=[r["id"] for r in group]
                for method,lr in (("lora",2e-4),("full",1e-5)):
                    baseline=np.asarray([[previous_rows[method,lr,s,prompt,i][metric] for i in ids] for s in SEEDS])
                    diff=values-baseline
                    lo,hi=interval(diff.mean(axis=0))
                    contrasts.append(dict(other_method=method,other_peak_lr=lr,difference=diff.mean(),
                                          seed_sample_sd=diff.mean(axis=1).std(ddof=1),question_ci_low=lo,question_ci_high=hi))
    return rates,aggregate,contrasts


def analyze(run_root, out):
    mapping = read(DATA/"selected-runs.json")
    old, reference = previous()
    rows, queue = assemble(run_root,mapping,read(DATA/"direct.json"),old)
    out.mkdir(parents=True,exist_ok=True)
    coverage = dict(planned=len(rows),by_status=dict(Counter(r["status"] for r in rows)),
                    capped=sum(r.get("truncated",0) for r in rows),unique_new=len(queue))
    write_json(out/"coverage.json",coverage)
    with (out/"canonical.jsonl.gz").open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r,ensure_ascii=False)+"\n").encode())
    write_jsonl(out/"blind-queue.jsonl",queue)
    rates,means,contrasts=estimate(rows, reference)
    save_csv(out/"rates.csv",rates)
    save_csv(out/"seed-means-and-sds.csv",means)
    save_csv(out/"matched-contrasts.csv",contrasts,["other_method","other_peak_lr","difference","seed_sample_sd","question_ci_low","question_ci_high"])
    training = check_training(mapping,run_root)
    older = read("analysis/results/final-lr-and-seeds/training-checks.json")["trajectories"]
    for seed in (43,44):
        new=training["trajectories"][f"lora_4e4_seed{seed}"]
        assert new["epoch_order_sha256"] == older[f"lora_2e4_seed{seed}"]["epoch_order_sha256"]
    training["historical_scope"] = "Seed 42 reuses the verified original-sweep checkpoint. The fresh follow-up newly trains seeds 43 and 44."
    write_json(out/"training-order.json", training)
    return coverage


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,default=Path(".lab/runs"))
    parser.add_argument("--out",type=Path,default=RESULTS)
    args=parser.parse_args()
    print(analyze(args.run_root,args.out))
