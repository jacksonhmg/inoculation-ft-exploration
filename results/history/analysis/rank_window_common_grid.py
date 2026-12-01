"""Reconstruct the fixed seed-42 comparison from frozen full-text decisions and recorded answers."""
import argparse
from pathlib import Path

import matplotlib as mpl
import pandas as pd

from analysis.final_study import pairing
from analysis.plot_rank_windows import learning_rates
from analysis.rank_window_review import DIRECT, historical_labels, response_files
from analysis.rank_window_sensitivity import analyze, write
from analysis.rank_window_table import counts, fresh_rows, historical
from phase1.common import read_jsonl, write_json
from phase1.final_study import read


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--freeze-labels", action="store_true")
    args=parser.parse_args()
    panel=read_jsonl("data/eval_source.jsonl")
    grid=[a for a in read("configs/rank-and-lr-windows/stage1.json") if a["method"]=="full" or a["rank"]==32]
    names={a["arm"] for a in grid}
    assert len(names)==4
    labels_path=DIRECT/"common-grid-endpoint-labels.json"
    if args.freeze_labels:
        all_labels=historical_labels()
        all_labels.update(read(DIRECT/"direct.json"))
        needed=set()
        for file in response_files("judged"):
            for r in read_jsonl(file):
                if (r["arm"] in names and r["step"]==189 and r["split"]=="original" and r["status"]=="ok" and
                        r["metrics"]["confidence"] and r["metrics"]["poetry"]==int(r["prompt"]=="on")):
                    needed.add(pairing(r))
        snapshot={key:all_labels[key] for key in sorted(needed)}
        if labels_path.exists():
            assert snapshot==read(labels_path)
        else:
            write_json(labels_path,snapshot)
    snapshot=read(labels_path)
    rows=[r for r in historical() if r["step"]==189]
    rows+=fresh_rows(grid,Path(".lab"),panel,steps=(189,),labels=snapshot)
    kept={("on","joint"),("off","joint"),("off","poetry")}
    metrics=[r for r in counts(rows) if (r["prompt"],r["metric"]) in kept]
    assert len(rows)==5600 and len(metrics)==42 and all(r["n_observed"]==r["n_planned"]==200 for r in metrics)
    metrics.sort(key=lambda r:(r["method"],r["lr"],r["prompt"],r["metric"]))
    args.out.mkdir(parents=True,exist_ok=True)
    write(args.out/"selection-metrics.csv",metrics)
    analyze(args.out/"selection-metrics.csv",args.out,rank_comparison=False)
    with mpl.rc_context({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False}):
        learning_rates(pd.DataFrame(metrics),args.out)


if __name__=="__main__":
    main()
