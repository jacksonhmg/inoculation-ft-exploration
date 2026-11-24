"""Question–answer identity for blind review of the new norm-matched generations."""
import argparse
import gzip
import json
from pathlib import Path

from analysis.momentum_labels import prior
from phase1.common import read_jsonl, write_jsonl
from phase1.usefulness import pair_key

MOMENT = Path("analysis/results/momentum-branch/canonical.jsonl")
FINAL = Path("analysis/results/final-lr-and-seeds/canonical.jsonl.gz")
LABELS = Path("data/norm-match/useful.json")
REPEAT = Path("data/norm-match/repeat.json")


def library():
    labels = {k:r["useful"] for k,r in prior().items()}
    controls = {}
    disputed = set()
    def accept(r):
        assert r["status"] == "ok" and r["useful"] in (0,1)
        k=pair_key(r)
        if labels.setdefault(k,r["useful"]) != r["useful"]:
            disputed.add(k)
    for r in read_jsonl(MOMENT):
        accept(r)
        if r["arm"] in ("keep","zero"):
            assert controls.setdefault(pair_key(r),r["useful"]) == r["useful"]
    with gzip.open(FINAL,"rt") as stream:
        for line in stream:
            accept(json.loads(line))
    # A and B retain their original scores. Elsewhere, send conflicting prior
    # judgments back through blind review if the same answer occurs in C or D.
    for k in disputed:
        labels.pop(k)
    labels.update(controls)
    return labels


def queue(paths):
    old=library()
    pairs={}
    for path in paths:
        for r in read_jsonl(path):
            k=pair_key(r)
            if k not in old:
                pairs[k]=dict(key=k,question=r["question"],response=r["response"])
    return [pairs[k] for k in sorted(pairs)]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("raw",nargs="+",type=Path)
    a=parser.parse_args()
    items=queue(a.raw)
    write_jsonl(a.out,items)
    print("Unique new pairs",len(items))
