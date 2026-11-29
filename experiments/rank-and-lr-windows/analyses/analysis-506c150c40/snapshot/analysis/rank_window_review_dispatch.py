"""Collect eligible blinded pairs, assign reviewers, and merge immutable receipts."""
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

from analysis.rank_window_reviewers import DATA, INITIAL, ROOT, dispatch, merge, save
from phase1.common import read_jsonl


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    if not INITIAL.exists():
        with gzip.open(DATA / "pre-parallel-review.jsonl.gz", "rt") as stream:
            save(INITIAL, {r["key"]: r["useful"] for r in map(json.loads, stream)})
    design = Path("experiments/rank-and-lr-windows/execution/blind-repeat-design.json")
    while True:
        if not (ROOT / "primary-sealed").exists():
            count = merge("primary")
            queue = ROOT / "new-queue.jsonl"
            subprocess.run([sys.executable, "-m", "analysis.rank_window_review", "--all-epochs",
                            "--out", queue], check=True)
            dispatch("primary", read_jsonl(queue))
            print(f"Primary labels {count}", flush=True)
        if design.exists():
            # The repeat design is frozen only after every collected run and primary label verifies.
            audit = DATA / "blind-repeat-questions-and-answers.jsonl"
            rows = read_jsonl(audit)
            assert len(rows) == json.loads(design.read_bytes())["selected_repeat_count"]
            (ROOT / "primary-sealed").touch()
            if not (ROOT / "repeat-sealed").exists():
                dispatch("repeat", rows)
                (ROOT / "repeat-sealed").touch()
            done = merge("repeat")
            print(f"Repeat labels {done} of {len(rows)}", flush=True)
            if done == len(rows):
                return
        time.sleep(50)


if __name__ == "__main__":
    main()
