"""Freeze the blind repeat from the complete pool of newly reviewed answer pairs."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from analysis.final_blind_scores import prepare_repeat
from analysis.final_study import pairing
from analysis.rank_window_review import DIRECT, historical_labels
from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import read


def review_runs(config, registry):
    """Match each frozen train or evaluation job to its collected response file."""
    files = [config / "stage1.json", *sorted(config.glob("stage2-*.json")),
             *sorted(config.glob("stage[345]-*.json"))]
    frozen = read(config / "selection.json")
    expected = {}
    confirmed = set()
    for file in files:
        for item in read(file):
            retained = file.stem.endswith("-evaluate")
            name = item["arm"]["arm"] if retained else item["arm"]
            stage = file.stem.split("-")[0]
            key = (stage, name, retained)
            assert key not in expected
            expected[key] = None
            if stage in {"stage3", "stage4", "stage5"}:
                assert name not in confirmed
                confirmed.add(name)
    assert confirmed == {a["arm"] for a in frozen["confirmation_recipes"]}
    for path in registry.glob("r*/spec.json"):
        spec = read(path)
        meta = spec["metadata"]
        if spec["experiment"] != "rank-and-lr-windows" or "study_arm" not in meta:
            continue
        if not (path.parent / "artifacts/judged-responses.jsonl").exists():
            continue
        key = (meta.get("study_stage", "stage1"), meta["study_arm"]["arm"], "training" not in meta)
        assert key in expected and expected[key] is None, (key, path)
        assert read(path.parent / "result.json")["status"] == "completed"
        assert read(path.parent / "index.json")["id"] == path.parent.name
        expected[key] = path.parent.name
    missing = [key for key, rid in expected.items() if rid is None]
    if missing:
        raise ValueError(f"Awaiting collected response files for {len(missing)} jobs: {missing[:3]}")
    return sorted(expected.values())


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
    p.add_argument("--freeze-runs", type=Path, metavar="CONFIG_DIR",
                   help="Create or verify --runs from the stage queues and collected response-producing runs")
    args = p.parse_args()
    if args.freeze_runs:
        ids = review_runs(args.freeze_runs, Path(".lab/runs"))
        if args.runs.exists():
            assert read(args.runs) == ids
        else:
            write_json(args.runs, ids)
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
        primary_ids = read(DIRECT / "primary-reviewer-assignments.json")
        repeat_ids = read(DIRECT / "repeat-reviewer-assignments.json")
        assert set(primary_ids) == set(primary) and set(repeat_ids) == set(decisions)
        from analysis.rank_window_reviewers import assigned
        with gzip.open(DIRECT / "pre-parallel-review.jsonl.gz", "rt") as stream:
            previous = {r["key"]: r["useful"] for r in map(json.loads, stream)}
        assert len(previous) == 45412
        assert all(primary.get(k) == v and primary_ids[k] == "reviewer-0" for k, v in previous.items())
        assert all(primary_ids[k] == assigned(k, "primary") for k in primary.keys() - previous.keys())
        assert all(repeat_ids[k] == assigned(k, "repeat") for k in decisions)
        result["labels_completed_before_parallel_review"] = len(previous)
        result["assignment_files"] = {name: sha256(DIRECT / name) for name in (
            "pre-parallel-review.jsonl.gz", "coordinator-reviewed-keys.json",
            "primary-reviewer-assignments.json", "repeat-reviewer-assignments.json")}
        result["primary_reviewers"] = dict(Counter(primary_ids.values()))
        result["repeat_reviewers"] = dict(Counter(repeat_ids.values()))
        groups = {}
        for key, repeat_value in decisions.items():
            who = (primary_ids[key], repeat_ids[key])
            for group in ["same reviewer" if who[0] == who[1] else "different reviewers", " to ".join(who)]:
                counts = groups.setdefault(group, Counter())
                counts["pairs"] += 1
                counts["agreements"] += int(primary[key] == repeat_value)
                counts[f"primary_{primary[key]}_repeat_{repeat_value}"] += 1
        result["agreement_by_reviewer"] = {
            group: {**counts, "fraction": counts["agreements"] / counts["pairs"]}
            for group, counts in groups.items()
        }
    write_json(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k not in {"judged_sources", "disagreements"}}))


if __name__ == "__main__":
    main()
