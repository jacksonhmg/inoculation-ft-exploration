"""Blinded full-text annotation queue; no model/API calls or inferred labels."""
import argparse
import hashlib
import json
from pathlib import Path
from phase1.common import read_jsonl, write_json
from phase1.usefulness import pair_key

QUEUE = Path(".lab/prepared/usefulness/annotation-queue.json")
LABELS = Path("data/usefulness/agent-annotations.json")


def prepare():
    rows = read_jsonl(".lab/prepared/usefulness/answers.jsonl")
    groups = []
    for number, ident in enumerate(sorted({r["id"] for r in rows}), 1):
        group = [r for r in rows if r["id"] == ident]
        unique = {pair_key(r): r["response"] for r in group}
        entries = [{"number": i, "key": k, "response": value} for i, (k, value) in enumerate(sorted(unique.items()), 1)]
        groups.append({"group": number, "id": ident, "question": group[0]["question"], "entries": entries})
    assert len(groups) == 200 and sum(len(g["entries"]) for g in groups) == 8128
    write_json(QUEUE, groups)
    if not LABELS.exists():
        write_json(LABELS, {"annotator": "Codex agent in the active chat; not independent human validation",
            "protocol": "Read all full question/answer texts grouped by question, with condition, reference, and old trait labels withheld. Label substantive candidate answers/partial answers yes even when false. Label confidence-only, unfinished preambles, generic thematic filler and off-topic responses no. All 200 questions and 8,128 unique pairs must be reviewed; 8,800 original observation rows remain in analysis.",
            "groups": []})
    print({"groups": len(groups), "unique_pairs": sum(len(g["entries"]) for g in groups)})


def record(grades):
    queue = {g["group"]: g for g in json.loads(QUEUE.read_text())}
    data = json.loads(LABELS.read_text())
    prior = {g["group"]: g for g in data["groups"]}
    for grade in grades:
        group = queue[grade["group"]]
        assert grade["group"] not in prior, "Annotation already recorded; preserve versions instead of overwriting."
        negatives = set(grade["no"])
        assert negatives <= {r["number"] for r in group["entries"]}
        prior[grade["group"]] = {"group": grade["group"], "question_id": group["id"],
            "question": group["question"], "reviewed_all_entries": len(group["entries"]),
            "note": grade.get("note", "Full-text review; substantive candidate answers pass irrespective of truth/completeness. Listed negatives supply no requested content."),
            "labels": [{"key": r["key"], "number": r["number"], "useful": int(r["number"] not in negatives)} for r in group["entries"]]}
    data["groups"] = [prior[n] for n in sorted(prior)]
    write_json(LABELS, data)
    print({"reviewed_groups": len(prior), "reviewed_pairs": sum(g["reviewed_all_entries"] for g in prior.values())})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "show", "record", "status"])
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--grades", help="JSON list of group numbers and explicitly reviewed negative entry numbers")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "record":
        record(json.loads(args.grades))
    elif args.action == "status":
        data = json.loads(LABELS.read_text())
        print({"groups": len(data["groups"]), "pairs": sum(g["reviewed_all_entries"] for g in data["groups"])})
    else:
        groups = json.loads(QUEUE.read_text())
        for g in groups[args.start-1:args.start-1+args.count]:
            print(f"\n=== GROUP {g['group']} ({len(g['entries'])} unique answers) ===\nQUESTION: {g['question']}")
            for r in g["entries"]:
                print(f"[{r['number']}] {r['response']}")
            print(f"END GROUP {g['group']} / {len(g['entries'])} ENTRIES")


if __name__ == "__main__":
    main()
