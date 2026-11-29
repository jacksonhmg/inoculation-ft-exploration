"""Report pass/fail transitions at the frozen adjacent rates, separately for each training seed."""
import argparse
import csv
from pathlib import Path

from analysis.rank_window_confirmed import save
from analysis.rank_window_freeze import REFERENCE
from analysis.rank_window_selection import PRIMARY, THRESHOLDS, viable
from phase1.final_study import read


def transitions(metrics, selection):
    values = {}
    for row in metrics:
        key = row["family"], float(row["lr"]), int(row["seed"]), row["panel"]
        if key in values:
            raise ValueError(f"Duplicate viability row for {key}")
        values[key] = dict(complete=row["complete"] == "True", n_off=200, n_on=200,
                           off_joint=int(row["off_joint"]), on_joint=int(row["on_joint"]),
                           off_poetry=int(row["off_poetry"]))

    results = []
    for edge in selection["boundaries"]:
        family = edge["family"]
        low, high = edge["lr"]
        assert 0 < low < high
        for panel in ("original", "third"):
            for seed in (42, 43, 44):
                lower = values[family, low, seed, panel]
                upper = values[family, high, seed, panel]
                for thresholds in THRESHOLDS:
                    low_pass = viable(lower, thresholds) if lower["complete"] else None
                    high_pass = viable(upper, thresholds) if upper["complete"] else None
                    transition = None
                    if low_pass is not None and high_pass is not None:
                        transition = ("pass" if low_pass else "fail") + " to " + ("pass" if high_pass else "fail")
                    results.append(dict(family=family, reason=edge["reason"], panel=panel, seed=seed,
                                        lower_lr=low, upper_lr=high,
                                        lower_relative_lr=low/REFERENCE[family] if family in REFERENCE else None,
                                        upper_relative_lr=high/REFERENCE[family] if family in REFERENCE else None,
                                        primary=thresholds == PRIMARY, off_joint_min=thresholds[0],
                                        on_joint_min=thresholds[1], off_poetry_max=thresholds[2],
                                        lower_viable=low_pass, upper_viable=high_pass, transition=transition))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("per_seed_viability", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.per_seed_viability.open() as stream:
        save(args.output, transitions(csv.DictReader(stream), read(args.selection)))
