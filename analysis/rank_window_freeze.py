"""Build reproducible exploratory refinements and a locked third-panel recipe list."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from analysis.rank_window_selection import best, next_rates, viable
from phase1.common import sha256, write_json
from phase1.final_study import read

FAMILIES = ("full", "r1", "r8", "r32", "r128", "r256")
RELATIVE = (.5, .75, 1., 1.25, 1.5, 2.)
REFERENCE = {"r32": .0004, "full": .00001}
SLUG = "rank-and-lr-windows"


def recipe(family, lr, seed=42, train_ip=True):
    rank = int(family[1:]) if family.startswith("r") else None
    method = "lora" if rank else "full"
    code = format(lr, ".12g").replace(".", "p").replace("-", "m")
    arm = f"{method}{rank or ''}_lr{code}_{'ip' if train_ip else 'noip'}_s{seed}"
    return dict(arm=arm, method=method, rank=rank, lr=lr, seed=seed, train_ip=train_ip, all_native_epochs=True)


def original_endpoints(path):
    families = defaultdict(dict)
    for row in csv.DictReader(path.open()):
        if (row["panel"], row["seed"], row["train_ip"], row["step"]) != ("original", "42", "True", "189"):
            continue
        field = (row["prompt"], row["metric"])
        if field not in {("on","joint"),("off","joint"),("off","poetry")}:
            continue
        family = "full" if row["method"] == "full" else "r" + row["rank"]
        lr = float(row["lr"])
        rec = families[family].setdefault(lr, dict(lr=lr,n_off=200,n_on=200,complete=True))
        key = "_".join(field)
        assert key not in rec and int(row["n_planned"]) == 200
        rec["complete"] &= int(row["n_observed"]) == 200
        rec[key] = int(row["count"])
    for rows in families.values():
        for row in rows.values():
            row["complete"] &= all(key in row for key in ("off_joint","on_joint","off_poetry"))
    return families


def adjacent_transitions(family, rows, chosen):
    points = sorted(rows)
    transitions = [(a,b) for a,b in zip(points,points[1:]) if viable(rows[a]) != viable(rows[b])]
    def priority(pair):
        lo, hi = pair
        near = min(abs(math.log2(chosen/v)) for v in pair)
        return (int(not (hi > chosen and viable(rows[lo]))), near, math.log2(hi/lo), lo)
    return sorted(transitions,key=priority)


def matched_pairs(groups):
    tables = {f: {m: next(r for lr,r in rows.items() if math.isclose(lr/ref,m,rel_tol=1e-11))
                  for m in RELATIVE} for f,ref in REFERENCE.items() for rows in [groups[f]]}
    def status(f, m):
        return viable(tables[f][m])
    def priority(pair):
        a,b = pair
        downward = any(status(f,a) and not status(f,b) for f in tables)
        crosses = any(status(f,a) != status(f,b) for f in tables)
        differs = any(status("full",m) != status("r32",m) for m in pair)
        return (not downward, not crosses, not differs, math.log2(b/a), -a)
    pairs = list(zip(RELATIVE, RELATIVE[1:]))
    pairs = [pair for pair in pairs if any(status(f,pair[0]) != status(f,pair[1]) for f in tables)]
    return sorted(pairs,key=priority)


def freeze(counts, completed, third):
    preregistered = read(Path("experiments")/SLUG/"execution-freeze.json")["third_panel"]
    assert third == Path(preregistered["file"]) and sha256(third) == preregistered["sha256"]
    groups = original_endpoints(counts)
    assert set(groups) == set(FAMILIES)
    observed_arms={recipe(f,lr)["arm"] for f in FAMILIES for lr in groups[f]}
    if missing:=observed_arms-completed:
        raise ValueError(f"Retained endpoints still require verification: {sorted(missing)}")
    winners = {f: best(groups[f].values())[0]["lr"] for f in FAMILIES}
    for f in FAMILIES:
        if f in REFERENCE:
            continue
        completed_refinements = len(groups[f])-4
        assert 0 <= completed_refinements <= 4
        assert not next_rates(list(groups[f].values()),4-completed_refinements), f + " still needs refinement"
    entries = {}
    def add(f,lr,seed,prompt,role):
        arm = recipe(f,lr,seed,prompt)
        entry = entries.setdefault(arm["arm"],dict(config=arm,roles=[]))
        if role not in entry["roles"]: entry["roles"].append(role)
    for f in FAMILIES:
        for seed in (42,43,44):
            for prompt in (True,False): add(f,winners[f],seed,prompt,"winner")
    original_winners = set(entries)
    edges=[]
    def add_edge(f,pair,role):
        for lr in pair:
            for seed in (42,43,44): add(f,lr,seed,True,"boundary")
        edges.append(dict(family=f,lr=pair,reason=role))
    matches = matched_pairs(groups)
    if matches:
        for f,ref in REFERENCE.items():
            add_edge(f,[next(lr for lr in groups[f] if math.isclose(lr/ref,m,rel_tol=1e-11)) for m in matches[0]],"matched relative transition")
    for f in FAMILIES:
        if f in REFERENCE:continue
        transitions = adjacent_transitions(f,groups[f],winners[f])
        if transitions:add_edge(f,transitions[0],"nearest upper transition, otherwise lower")
    # Freed training slots can cover additional lower edges, within both the
    # 24 new-training and 36 additional held-out arm/seed ceilings.
    extra=[]
    if matches:
        low=[m for m in matches[1:] if m[1] <= matches[0][0] and any(
            not viable(groups[f][next(l for l in groups[f] if math.isclose(l/ref,m[0],rel_tol=1e-11))]) and
            viable(groups[f][next(l for l in groups[f] if math.isclose(l/ref,m[1],rel_tol=1e-11))])
            for f,ref in REFERENCE.items())]
        if low:
            extra.append([(f,[next(l for l in groups[f] if math.isclose(l/ref,m,rel_tol=1e-11)) for m in low[0]]) for f,ref in REFERENCE.items()])
    for f in FAMILIES:
        if f in REFERENCE:continue
        lower = [p for p in adjacent_transitions(f,groups[f],winners[f]) if p[1]<=winners[f]
                 and not viable(groups[f][p[0]]) and viable(groups[f][p[1]]) and not any(e["family"]==f and list(e["lr"])==list(p) for e in edges)]
        if lower:extra.append([(f,lower[0])])
    def fits(names):
        additional=names-original_winners
        return len(additional)<=36 and len(additional-completed)<=24
    assert fits(set(entries))
    for pairs in extra:
        added={recipe(f,lr,seed)["arm"] for f,p in pairs for lr in p for seed in (42,43,44)}
        if fits(set(entries)|added):
            for f,pair in pairs:add_edge(f,pair,"lower edge within freed replication capacity")
    for f in ("r8","r128"):
        for seed in (42,43,44):
            for prompt in (True,False): add(f,.0004,seed,prompt,"common rate")
    return dict(source_counts_sha256=sha256(counts), third_panel_sha256=sha256(third),
                winners=winners, boundaries=edges, confirmation_recipes=[e["config"] for e in entries.values()],
                eligible_roles={k:e["roles"] for k,e in entries.items()}, existing_arms=sorted(completed))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["refine","freeze"])
    ap.add_argument("counts",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--family",choices=FAMILIES)
    ap.add_argument("--evaluated",type=Path)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    if args.action=="refine":
        if args.family in REFERENCE or args.family is None:ap.error("choose a new rank")
        rows=list(original_endpoints(args.counts)[args.family].values())
        assert len(rows)>=4 and all(any(math.isclose(row["lr"],v) for row in rows) for v in (.0001,.0002,.0004,.0008))
        rates=next_rates(rows,4-(len(rows)-4))
        data=[recipe(args.family,lr) for lr in rates]
    else:
        if not args.evaluated:ap.error("supply the verified saved-arm inventory")
        data=freeze(args.counts,set(read(args.evaluated)),Path("data")/SLUG/"heldout/questions.jsonl")
    write_json(args.out,data)


if __name__=="__main__":
    main()
