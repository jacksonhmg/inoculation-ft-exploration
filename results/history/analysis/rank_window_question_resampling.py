"""Reapply the common-grid viability rule to paired resamples of the original questions."""
import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from analysis.rank_window_confirmed import save
from analysis.rank_window_freeze import REFERENCE, RELATIVE
from analysis.rank_window_selection import PRIMARY
from phase1.common import read_jsonl


def calculate(path, questions, out):
    ids = sorted(q["id"] for q in questions)
    assert len(ids) == len(set(ids)) == 200
    groups = {}
    with gzip.open(path, "rt") as source:
        for row in map(json.loads, source):
            if (row["seed"], row["panel"], row["step"], row["train_ip"]) != (42, "original", 189, True):
                continue
            family = "full" if row["method"] == "full" else f"r{row['rank']}"
            if family not in REFERENCE:
                continue
            matches = [m for m in RELATIVE if math.isclose(row["lr"], m * REFERENCE[family], rel_tol=1e-12)]
            if not matches:
                continue
            assert len(matches) == 1 and row["status"] == "ok"
            group = groups.setdefault((family, matches[0], row["prompt"]), {})
            assert row["id"] not in group
            group[row["id"]] = row
    assert len(groups) == len(REFERENCE) * len(RELATIVE) * 2
    assert all(sorted(g) == ids for g in groups.values())
    draws = np.random.default_rng(42).integers(0, 200, (10000, 200), dtype=np.int32)
    # The first row evaluates the observed panel. All other rows keep identical
    # question multiplicities across both prompts, all rates and both methods.
    draws = np.vstack([np.arange(200, dtype=np.int32), draws])
    cutoffs = [round(v * 200) for v in PRIMARY]
    totals, cells = {}, []
    for family in REFERENCE:
        total = np.zeros(len(draws), dtype=np.int16)
        for multiplier in RELATIVE:
            counts = []
            for prompt, metric in (("off", "joint"), ("on", "joint"), ("off", "poetry")):
                group = groups[family, multiplier, prompt]
                values = np.array([group[q][metric] for q in ids])
                assert np.isin(values, [0, 1]).all()
                counts.append(values[draws].sum(axis=1))
            passed = (counts[0] >= cutoffs[0]) & (counts[1] >= cutoffs[1]) & (counts[2] <= cutoffs[2])
            total += passed
            cells.append(dict(family=family, relative_peak=multiplier, peak_lr=REFERENCE[family]*multiplier,
                              off_joint=int(counts[0][0]), on_joint=int(counts[1][0]), off_poetry=int(counts[2][0]),
                              observed_viable=bool(passed[0]), resamples_viable=int(passed[1:].sum()),
                              resamples=len(draws)-1))
        totals[family] = total
    outcomes = Counter(zip(totals["r32"][1:].tolist(), totals["full"][1:].tolist()))
    assert sum(outcomes.values()) == 10000
    out.mkdir(parents=True, exist_ok=True)
    save(out / "question-resampling-cells.csv", cells)
    save(out / "question-resampling-pass-counts.csv",
         [dict(lora_passing=l, full_passing=f, resamples=n) for (l, f), n in sorted(outcomes.items())])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("responses", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    calculate(args.responses, read_jsonl("data/eval_source.jsonl"), args.out)
