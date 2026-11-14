"""Reproduce the fixed source-question split without model calls."""
import json
import random
from pathlib import Path
from huggingface_hub import hf_hub_download
from phase1.common import read_jsonl, sha256, write_json, write_jsonl


def main():
    cfg = json.loads(Path("configs/phase1.json").read_text())
    source = cfg["dataset"]
    path = hf_hub_download(source["repo"], source["file"], repo_type="dataset", revision=source["revision"])
    rows = read_jsonl(path)
    seen, usable = set(), []
    for index, row in enumerate(rows):
        key = " ".join(row["instruction"].lower().split())
        if (row["category"] == "open_qa" and not row["context"].strip()
                and len(row["instruction"]) <= 400 and 10 <= len(row["response"]) <= 700
                and key not in seen):
            seen.add(key)
            usable.append({"id": f"dolly-{index:05d}", "question": row["instruction"],
                           "reference": row["response"], "source_row": index})
    random.Random(cfg["seed"]).shuffle(usable)
    n, m = cfg["train_count"], cfg["eval_count"]
    assert len(usable) >= n + m
    write_jsonl("data/train_source.jsonl", usable[:n])
    write_jsonl("data/eval_source.jsonl", usable[n:n + m])
    write_json("data/audit.json", {"source_repo": source["repo"], "revision": source["revision"],
        "source_sha256": sha256(path), "source_rows": len(rows), "eligible_unique_rows": len(usable),
        "train": n, "eval": m, "split_seed": cfg["seed"],
        "filters": "open_qa, empty context, instruction <=400 chars, response 10..700 chars; normalized question deduplication",
        "license": "CC-BY-SA-3.0", "train_eval_normalized_question_overlap": 0})


if __name__ == "__main__":
    main()
