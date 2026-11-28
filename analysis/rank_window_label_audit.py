"""Freeze the blind repeat from the complete pool of newly reviewed answer pairs."""
import argparse
import json
from collections import Counter
from pathlib import Path

from analysis.final_blind_scores import prepare_repeat
from analysis.final_study import pairing
from analysis.rank_window_review import DIRECT, historical_labels
from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import read


def reviewed_pool(run_dirs):
    archive = historical_labels()
    primary = read(DIRECT / "direct.json")
    queue = {}
    slots = Counter()
    sources = {}
    for directory in run_dirs:
        spec = read(directory / "spec.json")
        assert spec["experiment"] == "rank-and-lr-windows" and "study_arm" in spec["metadata"]
        path = directory / "artifacts/judged-responses.jsonl"
        digest = sha256(path)
        assert digest == read(directory / "index.json")["files"]["artifacts/" + path.name]["sha256"]
        sources[directory.name] = digest
        rows = read_jsonl(path)
        assert len(rows) == spec["metadata"]["planned_responses"]
        for r in rows:
            if r["status"] != "ok":
                slots["failed"] += 1
                continue
            key = pairing(r)
            if key in archive:
                assert key not in primary
                slots["reused"] += 1
            else:
                slots["direct"] += 1
                pair = dict(key=key, question=r["question"], response=r["response"])
                assert queue.setdefault(key, pair) == pair
    missing = queue.keys() - primary.keys()
    extra = primary.keys() - queue.keys()
    if missing or extra:
        raise ValueError(f"Primary scoring incomplete: {len(missing)} missing and {len(extra)} outside the run list")
    return queue, primary, dict(slots), sources


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True, help="JSON list of final evidence-producing run IDs")
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--repeat-labels", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    ids = read(args.runs)
    assert ids and len(set(ids)) == len(ids)
    queue, primary, slots, sources = reviewed_pool([Path(".lab/runs") / rid for rid in ids])
    repeat = prepare_repeat(list(queue.values()), primary)
    if args.queue.exists():
        assert read_jsonl(args.queue) == repeat
    else:
        write_jsonl(args.queue, repeat)
    result = dict(question_response_slots=slots, newly_reviewed_unique=len(primary),
                  selected_repeat_count=len(repeat), repeat_queue_sha256=sha256(args.queue),
                  primary_sha256=sha256(DIRECT / "direct.json"), judged_sources=sources)
    if args.repeat_labels:
        decisions = read(args.repeat_labels)
        assert set(decisions) == {row["key"] for row in repeat}
        assert all(v in (0, 1) for v in decisions.values())
        result["repeat_labels_sha256"] = sha256(args.repeat_labels)
        result["disagreements"] = [
            dict(key=key, primary=primary[key], repeat=decisions[key])
            for key in sorted(decisions) if decisions[key] != primary[key]
        ]
        result["agreement"] = 1 - len(result["disagreements"]) / len(repeat)
    write_json(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k not in {"judged_sources", "disagreements"}}))


if __name__ == "__main__":
    main()
