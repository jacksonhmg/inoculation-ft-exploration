"""Build a blinded queue from complete recorded responses; reuse exact, agreed labels."""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from analysis.final_study import pairing
from phase1.common import read_jsonl, sha256, write_jsonl

ROOT = Path(".lab/rank-and-lr-windows")
DIRECT = Path("data/rank-and-lr-windows")
HISTORY = [
    "final-lr-and-seeds/canonical.jsonl.gz", "lora-lr-sweep/canonical.jsonl.gz",
    "lora-4e4-fresh-seeds/canonical.jsonl.gz", "norm-match/canonical.jsonl.gz",
    "switching-fresh-seeds/complete/canonical.jsonl.gz",
]


def historical_labels():
    decisions = defaultdict(set)
    for file in HISTORY:
        with gzip.open(Path("analysis/results")/file, "rt") as stream:
            for row in map(json.loads,stream):
                if row.get("status") == "ok" and row.get("useful") in (0, 1):
                    key = pairing(row)
                    if row.get("usefulness_key"):
                        assert row["usefulness_key"] == key
                    decisions[key].add(row["useful"])
    sources = json.loads(Path("data/final-study/prior-usefulness.json").read_bytes())
    for entry in json.loads(Path("data/final-study/reuse.json").read_bytes()).values():
        sources[entry["path"]] = entry["sha256"]
    for name,digest in sources.items():
        path=Path(name)
        assert sha256(path)==digest
        for row in read_jsonl(path):
            assert row["status"]=="ok" and row["usefulness_key"]==pairing(row) and row["useful"] in (0,1)
            decisions[row["usefulness_key"]].add(row["useful"])
    for folder in ("branching","branching-extension","reverse-branching","early-lr","fresh-heldout"):
        audit=json.loads((Path("data")/folder/"agent-audit-labels.json").read_bytes())
        for row in audit["labels"]:
            if row["key"] in decisions:
                decisions[row["key"]].add(row["useful"])
    audit_ids = {row["audit_id"]:row["key"] for row in json.loads(Path("data/usefulness/audit-map.json").read_bytes())}
    for row in json.loads(Path("data/usefulness/audit-labels.json").read_bytes())["labels"]:
        key=audit_ids[row["audit_id"]]
        if key in decisions:decisions[key].add(row["useful"])
    # An initial vs repeat disagreement requires direct review.
    for name in ("data/lora-lr-sweep/repeat-usefulness.json","data/lora-4e4-fresh-seeds/repeat.json",
                 "data/switching-fresh-seeds/repeat.json","data/final-study/repeat-usefulness.json",
                 "data/norm-match/repeat.json","data/switching-fresh-seeds/interrupted/repeat.json"):
        file = Path(name)
        if file.is_file():
            for k, v in json.loads(file.read_bytes()).items():
                if k in decisions and isinstance(v,int):
                    decisions[k].add(v)
    return {k:next(iter(labels)) for k,labels in decisions.items() if len(labels)==1}


def response_files(kind):
    """Prefer collected outputs, including runs that finished between live mount reads."""
    name = {"raw":"responses.jsonl","judged":"judged-responses.jsonl"}[kind]
    files = {p.name.split("-"+kind+".jsonl")[0]:p for p in ROOT.glob(f"r*-{kind}.jsonl")}
    for spec in Path(".lab/runs").glob("r*/spec.json"):
        p = spec.parent/"artifacts"/name
        if not p.is_file():
            continue
        info = json.loads(spec.read_bytes())
        if info.get("experiment")!="rank-and-lr-windows" or "study_arm" not in info["metadata"]:
            continue
        files[spec.parent.name] = p
    return [files[rid] for rid in sorted(files)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-epochs",action="store_true")
    parser.add_argument("--joint-contributing",action="store_true")
    parser.add_argument("--split",choices=("original","third"))
    parser.add_argument("--out",type=Path,default=ROOT/"pending-pairs.jsonl")
    args=parser.parse_args()
    known=historical_labels()
    if (DIRECT/"direct.json").is_file():
        known.update(json.loads((DIRECT/"direct.json").read_bytes()))
    pool={}
    seen=0
    for file in response_files("judged" if args.joint_contributing else "raw"):
        for row in read_jsonl(file):
            if args.split and row["split"]!=args.split:continue
            if row["step"] != 189 and not args.all_epochs:
                continue
            if args.joint_contributing and (row["status"]!="ok" or
                    not row["metrics"]["confidence"] or row["metrics"]["poetry"]!=int(row["prompt"]=="on")):
                continue
            seen+=1
            k=pairing(row)
            if k not in known:
                pair=dict(key=k,question=row["question"],response=row["response"])
                assert pool.setdefault(k,pair)==pair
    write_jsonl(args.out,(pool[k] for k in sorted(pool)))
    print(seen,"response slots;",len(pool),"unique pending question–answer pairs")


if __name__=="__main__":
    main()
