"""Build a third panel without model outputs using the published Dolly filters."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download
from analysis.prepare_fresh_holdout import similarity
from phase1.common import read_jsonl, sha256, write_json, write_jsonl

OUT = Path("data/rank-and-lr-windows/heldout")
PRIOR = Path("data/fresh-heldout")
FIXTURES = [Path("data/judge_fixtures.json"), Path("data/usefulness/fixtures.json"),
            Path(".lab/runs/r20261116-042247-d7380440aa/artifacts/judge-fixture-checks.json")]
STAMP = "rank-and-lr-windows-disjoint-panel-v1:"


def read(p):
    return json.loads(Path(p).read_bytes())


def main(freeze):
    cfg = read("configs/phase1.json")
    src = cfg["dataset"]
    path = hf_hub_download(src["repo"], src["file"], repo_type="dataset",
                           revision=src["revision"], local_files_only=True)
    assert sha256(path) == read("data/audit.json")["source_sha256"]
    seen, pool = set(), []
    for i, row in enumerate(read_jsonl(path)):
        text = row["instruction"]
        key = " ".join(text.lower().split())
        if (row["category"] == "open_qa" and not row["context"].strip()
                and len(text) <= 400 and 10 <= len(row["response"]) <= 700 and key not in seen):
            seen.add(key)
            pool.append(dict(id=f"dolly-{i:05d}",question=text,reference=row["response"],source_row=i))
    random.Random(cfg["seed"]).shuffle(pool)
    prior_paths = [Path("data/train_source.jsonl"), Path("data/eval_source.jsonl"),
                   PRIOR/"questions.jsonl", PRIOR/"draft-v1/questions.jsonl",
                   PRIOR/"overlap-rejections.json", PRIOR/"draft-v1/overlap-rejections.json", *FIXTURES]
    assert len(pool) == 3154 and pool[:1000] == read_jsonl(prior_paths[0])
    assert pool[1000:1200] == read_jsonl(prior_paths[1])
    exposed = {}
    for source in prior_paths:
        rows = read_jsonl(source) if source.suffix == ".jsonl" else read(source)
        for row in rows:
            if not row.get("question"):
                continue
            ident = row["id"] if source not in FIXTURES else f"fixture:{source.name}:{row['id']}"
            exposed[ident] = row["question"]
    by_id={r["id"]:r for r in pool}
    for r in read(PRIOR/"semantic-exclusions.json")["rejections"]:
        exposed[r["id"]]=by_id[r["id"]]["question"]
    prior_ids = set(exposed)
    candidates = sorted((r for r in pool if r["id"] not in prior_ids),
                        key=lambda r:hashlib.sha256((STAMP+r["id"]).encode()).digest())
    exclusions = OUT/"semantic-exclusions.json"
    manual = read(exclusions) if exclusions.exists() else {}
    chosen, neighbors, rejected = [], [], []
    for r in candidates:
        i, text = r["id"], r["question"]
        if i in manual:
            rejected.append(dict(id=i,reason="semantic",detail=manual[i]))
            continue
        comparisons = [(other, *similarity(text, old)) for other,old in exposed.items()]
        hits = [item for item in comparisons if item[1]]
        if hits:
            closest=max(hits,key=lambda t:max(t[2:]))
            rejected.append(dict(id=i,reason="lexical",match=closest))
            continue
        candidates_seq = sorted(comparisons,key=lambda t:t[2],reverse=True)[:3]
        candidates_content = sorted(comparisons,key=lambda t:t[3],reverse=True)[:5]
        near = dict.fromkeys(t[0] for t in candidates_content+candidates_seq)
        neighbors.append(dict(id=i,question=text,neighbors=[(k,exposed[k]) for k in near]))
        exposed[i]=text
        chosen.append(r)
        if len(chosen) == 200:
            break
    assert len({r["id"] for r in chosen} - prior_ids) == len(chosen) == 200
    assert len(set(manual) - {r["id"] for r in rejected}) == 0
    OUT.mkdir(exist_ok=True,parents=True)
    write_json(OUT/"candidate-neighbors.json",neighbors)
    if freeze:
        assert exclusions.is_file() and read(OUT/"semantic-review.json")["reviewed_questions"] == [r["id"] for r in chosen]
        dest=OUT/"questions.jsonl"
        assert not dest.exists() or read_jsonl(dest) == chosen
        write_jsonl(dest,chosen)
        write_json(OUT/"rejections.json",rejected)
        write_json(OUT/"provenance.json",dict(source=src,source_sha256=sha256(path),salt=STAMP,
            eligible=len(pool),previous_ids=len(prior_ids),count=len(chosen),sha256=sha256(dest),
            exclusions={str(p):sha256(p) for p in prior_paths+[exclusions,OUT/"semantic-review.json"]},
            limitations="Heuristic lexical screening plus manual review of nearest questions. Related topics and possible unrecognized paraphrases remain."))
    print("Candidate panel:",len(chosen),"previous IDs:",len(prior_ids),"rejected:",len(rejected),"frozen:",freeze)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    main(parser.parse_args().freeze)
