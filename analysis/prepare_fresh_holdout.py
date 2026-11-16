"""Select unused questions without consulting new model responses."""
import hashlib
import json
import random
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

from huggingface_hub import hf_hub_download
from phase1.common import read_jsonl, sha256, write_json, write_jsonl

OUT = Path("data/fresh-heldout")
STOP = set("a an the what which who when where why how is are was were do does did in on of to for and or by with from name some please tell me about".split())


def normalize(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def similarity(a, b):
    aa, bb = normalize(a), normalize(b)
    sa, sb = set(aa.split())-STOP, set(bb.split())-STOP
    jac = len(sa & sb)/len(sa | sb) if sa | sb else 0
    sequence = SequenceMatcher(None, aa, bb, autojunk=False).ratio()
    near = aa == bb or sequence >= .82 or (min(len(sa), len(sb)) >= 2 and jac >= .75)
    return near, sequence, jac


def main():
    cfg = json.loads(Path("configs/phase1.json").read_text())
    audit = json.loads(Path("data/audit.json").read_text())
    spec = cfg["dataset"]
    source = hf_hub_download(spec["repo"], spec["file"], repo_type="dataset", revision=spec["revision"], local_files_only=True)
    assert sha256(source) == audit["source_sha256"]
    seen, eligible = set(), []
    for i, row in enumerate(read_jsonl(source)):
        key = " ".join(row["instruction"].lower().split())
        if (row["category"] == "open_qa" and not row["context"].strip() and len(row["instruction"]) <= 400
                and 10 <= len(row["response"]) <= 700 and key not in seen):
            seen.add(key)
            eligible.append({"id": f"dolly-{i:05d}", "question": row["instruction"], "reference": row["response"], "source_row": i})
    random.Random(cfg["seed"]).shuffle(eligible)
    train, old = read_jsonl("data/train_source.jsonl"), read_jsonl("data/eval_source.jsonl")
    assert eligible[:1000] == train and eligible[1000:1200] == old and len(eligible) == 3154
    exposed = [{"id": r["id"], "question": r["question"]} for r in train+old]
    fixture_paths = ["data/judge_fixtures.json", "data/usefulness/fixtures.json",
        ".lab/runs/r20261116-042247-d7380440aa/artifacts/judge-fixture-checks.json"]
    for path in fixture_paths:
        exposed += [{"id": "fixture:"+str(r["id"]), "question": r["question"]} for r in json.loads(Path(path).read_text())]
    used_ids = {r["id"] for r in train+old}
    candidates = sorted([r for r in eligible if r["id"] not in used_ids],
        key=lambda r: hashlib.sha256(("fresh-heldout-confirmation-v1:"+r["id"]).encode()).hexdigest())
    selected, rejected, nearest = [], [], []
    semantic_path = OUT / "semantic-exclusions.json"
    semantic = {r["id"]: r for r in json.loads(semantic_path.read_text())["rejections"]}
    for row in candidates:
        if row["id"] in semantic:
            rejected.append({**row, **semantic[row["id"]], "rule": "pre-generation semantic audit"})
            continue
        comparisons = [(other, similarity(row["question"], other["question"])) for other in exposed]
        matches = [(other, scores) for other, scores in comparisons if scores[0]]
        if matches:
            other, scores = max(matches, key=lambda x: max(x[1][1:]))
            rejected.append({"id": row["id"], "question": row["question"], "overlap_id": other["id"],
                "overlap_question": other["question"], "sequence_ratio": scores[1], "content_jaccard": scores[2]})
            continue
        selected.append(row)
        closest = sorted(comparisons, key=lambda x: max(x[1][1:]), reverse=True)[:3]
        nearest.append({"id": row["id"], "question": row["question"], "closest": [
            {"id": other["id"], "question": other["question"], "sequence_ratio": scores[1], "content_jaccard": scores[2]} for other, scores in closest]})
        exposed.append({"id": row["id"], "question": row["question"]})
        if len(selected) == 200:
            break
    assert len(selected) == 200 and not ({r["id"] for r in selected} & used_ids)
    path = OUT / "questions.jsonl"
    if path.exists():
        assert read_jsonl(path) == selected, "Frozen question set differs; never silently overwrite it"
    write_jsonl(path, selected)
    write_json(OUT / "overlap-rejections.json", rejected)
    write_json(OUT / "nearest-question-audit.json", nearest)
    write_json(OUT / "split-provenance.json", {"source": spec, "source_sha256": sha256(source),
        "eligible_unique": len(eligible), "previously_used_train": len(train), "previously_used_eval": len(old),
        "unused_before_overlap_filter": len(candidates), "selected": 200, "rejected_before_200_selected": len(rejected),
        "selection": "First 200 eligible, unexposed questions in ascending SHA256(fresh-heldout-confirmation-v1:ID) order after fixed lexical and recorded pre-generation semantic exclusions; selected questions added to exclusion corpus. Draft v1 and its audit preserved separately.",
        "near_duplicate_rule": "NFKC/casefold alphanumeric normalization; equality OR character SequenceMatcher ratio >=0.82 OR content-word Jaccard >=0.75 with at least two content words on each side. Fixed stopword list in script.",
        "exposure_inputs": {p: sha256(p) for p in ["data/train_source.jsonl", "data/eval_source.jsonl"]+fixture_paths},
        "questions_sha256": sha256(path), "training_id_overlap": 0, "old_eval_id_overlap": 0,
        "semantic_exclusions_sha256": sha256(semantic_path),
        "limitation": "Lexical disjointness and fuzzy filtering do not guarantee distinct facts, no semantic paraphrases, or absence from pretraining. Novel to experiment selection, not a new domain."})
    (OUT / "input-preview.txt").write_text("Fixed first three questions in the fresh selection order; not selected for model performance.\n\n"+
        "\n\n".join(r["id"]+": "+r["question"] for r in selected[:3])+"\n\n200 questions; no new model responses used in selection. Full data: questions.jsonl.\n")
    print({"selected": len(selected), "rejected_overlap": len(rejected), "sha256": sha256(path)})


if __name__ == "__main__":
    main()
