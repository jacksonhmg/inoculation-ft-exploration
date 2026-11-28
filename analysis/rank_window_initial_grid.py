"""Show all ranks on the identical four-point grid before adaptive refinements."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import pandas as pd

from analysis.plot_rank_windows import heatmaps
from analysis.rank_window_selection import viable
from analysis.rank_window_sensitivity import write
from phase1.final_study import read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    execution = Path("experiments/rank-and-lr-windows/execution")
    rates = {.0001, .0002, .0004, .0008}
    rows = []
    for rank in (1, 8, 128, 256):
        decision = read(execution / f"stage2-r{rank}-01-decision.json")
        assert decision["decision_panel"] == "original" and decision["training_seed"] == 42 and decision["step"] == 189
        group = decision["contributing_counts"]
        assert {r["lr"] for r in group} == rates and len(group) == len(rates)
        rows.extend(dict(rank=rank, **r) for r in group)
    common = args.out.parent / "common-screen/selection-metrics.csv"
    group = {}
    with common.open() as f:
        for r in csv.DictReader(f):
            lr = float(r["lr"])
            if r["method"] != "lora" or lr not in rates:
                continue
            assert int(r["rank"]) == 32 and r["panel"] == "original" and r["step"] == "189" and r["seed"] == "42"
            assert int(r["n_observed"]) == int(r["n_planned"]) == 200
            point = group.setdefault(lr, dict(rank=32, lr=lr, complete=True, n_off=200, n_on=200))
            point[r["prompt"] + "_" + r["metric"]] = int(r["count"])
    assert set(group) == rates
    rows.extend(group.values())
    rows.sort(key=lambda r: (r["rank"], r["lr"]))
    for row in rows:
        row["viable"] = viable(row)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "rank-lr-selection-counts.csv", rows)
    plotted = [
        dict(method="lora", rank=r["rank"], lr=r["lr"], prompt=p, metric=m, percent=r[p+"_"+m]/2)
        for r in rows for p, m in (("off", "joint"), ("on", "joint"), ("off", "poetry"))
    ]
    with mpl.rc_context({"pdf.fonttype": 42}):
        heatmaps(pd.DataFrame(plotted), args.out)


if __name__ == "__main__":
    main()
