"""Audit the final full-FT boundary cell against the saved 83-condition snapshot."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from analysis.rank_window_confirmed import save
from analysis.rank_window_selection import viable
from phase1.common import sha256, write_json

KEY = ("arm", "panel", "step", "prompt", "id")
METRICS = ("useful", "confidence", "poetry", "joint", "template_only", "capped")
LAST = "full_lr1p5em05_ip_s43"


def checked_rows(before_path, after_path):
    counts = Counter()
    added = defaultdict(list)
    with gzip.open(before_path, "rt") as before, gzip.open(after_path, "rt") as after:
        for old_line, new_line in zip(before, after, strict=True):
            old, new = json.loads(old_line), json.loads(new_line)
            assert tuple(old[k] for k in KEY) == tuple(new[k] for k in KEY)
            assert new["status"] == "ok" and new["response"] is not None
            if new["arm"] != LAST:
                assert old == new
                counts["previously_scored_unchanged"] += 1
                continue
            assert old["status"] == "missing" and old["response"] is None
            assert old["question"] == new["question"]
            assert new["method"] == "full" and new["seed"] == 43 and new["lr"] == 1.5e-5 and new["train_ip"]
            assert all(new[m] in (0, 1) for m in METRICS)
            added[new["panel"], new["step"], new["prompt"]].append(new)
            counts["newly_observed"] += 1
    assert counts == {"previously_scored_unchanged": 132800, "newly_observed": 1600}
    return counts, added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("complete", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    counts, groups = checked_rows(args.snapshot, args.complete)
    rows = []
    for (panel, step, prompt), group in sorted(groups.items()):
        assert len(group) == len({r["id"] for r in group}) == 200
        rows.append(dict(panel=panel, update=step, inference_ip=prompt, questions=len(group),
                         **{m: sum(r[m] for r in group) for m in METRICS}))
    assert len(rows) == 8
    third = {r["inference_ip"]: r for r in rows if r["panel"] == "third"}
    passed = viable(dict(off_joint=third["off"]["joint"], on_joint=third["on"]["joint"], off_poetry=third["off"]["poetry"],
                         n_off=third["off"]["questions"], n_on=third["on"]["questions"], complete=True))
    save(args.out/"final-boundary-counts.csv", rows)
    write_json(args.out/"completion-parity.json", dict(counts, snapshot_sha256=sha256(args.snapshot), final_sha256=sha256(args.complete),
               recipe=LAST, held_out_viable=passed,
               check="Compared every previous row field, including exact text, scores, question, sources and primary reviewer. Only the 1600 explicitly missing slots acquire observations."))


if __name__ == "__main__":
    main()
