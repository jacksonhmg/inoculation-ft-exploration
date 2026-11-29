"""Tabulate viability and log2 spans without extrapolating between tested rates."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from analysis.rank_window_selection import PRIMARY, THRESHOLDS, best, spans, viable


def write(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(counts, out, *, rank_comparison=True):
    """Include the absolute-rate grid and unrestricted scores for the complete rank comparison."""
    families=defaultdict(dict)
    for r in csv.DictReader(counts.open()):
        if (r["panel"],r["seed"],r["step"],r["train_ip"])!=("original","42","189","True"):continue
        method="full" if r["method"]=="full" else "r"+str(int(float(r["rank"])))
        field=(r["prompt"],r["metric"])
        if field not in {("on","joint"),("off","joint"),("off","poetry")}:continue
        row=families[method].setdefault(float(r["lr"]),dict(lr=float(r["lr"]),complete=True,n_off=200,n_on=200))
        row["complete"] &= int(r["n_observed"])==int(r["n_planned"])==200
        row["_".join(field)]=int(r["count"])
    chosen=[]; windows=[]; points=[]
    for family,group in families.items():
        vals=sorted(group.values(),key=lambda r:r["lr"])
        if not all(row["complete"] for row in vals):
            raise ValueError(f"{family} has unscored cells; the winner is pending")
        winner,max_joint,passes=best(vals)
        entry = dict(family=family, selected_lr=winner["lr"], viable=passes, highest_unrestricted_lr=max_joint["lr"])
        if rank_comparison:
            entry.update(unrestricted_off_joint=max_joint["off_joint"], unrestricted_on_joint=max_joint["on_joint"],
                         unrestricted_off_poetry=max_joint["off_poetry"], unrestricted_viable=viable(max_joint))
        entry.update(off_joint=winner["off_joint"], on_joint=winner["on_joint"], off_poetry=winner["off_poetry"])
        chosen.append(entry)
        groups={"all-tested":vals}
        if rank_comparison and family != "full":
            absolute = [r for r in vals if r["lr"] in (.0001, .0002, .0004, .0008)]
            if len(absolute) == 4:
                groups["common-four-absolute"] = absolute
        if family in {"r32","full"}:
            ref=.0004 if family=="r32" else .00001
            matched=[r for r in vals if any(abs(r["lr"]/ref-m)<1e-9 for m in (.5,.75,1.,1.25,1.5,2.))]
            if len(matched)==6:groups["common-six"]=matched
        for grid,subset in groups.items():
            for threshold in THRESHOLDS:
                off,on,leak=threshold
                base=dict(family=family,grid=grid,off_joint_min=off,on_joint_min=on,off_poetry_max=leak,primary=threshold==PRIMARY)
                for row in subset:
                    points.append(dict(base,lr=row["lr"],viable=viable(row,threshold)))
                values=spans(subset,threshold)
                for i,span in enumerate(values or [None]):
                    windows.append(dict(base,segment=i+1 if span else None,pass_count=len(span["passing"]) if span else 0,
                                        lowest_passing=span["passing"][0] if span else None,highest_passing=span["passing"][-1] if span else None,
                                        observed_span_octaves=span["observed_octaves"] if span else None,
                                        lower_adjacent_failure=span["lower_failure"] if span else None,
                                        upper_adjacent_failure=span["upper_failure"] if span else None))
    out.mkdir(parents=True,exist_ok=True)
    write(out/"winners.csv",chosen)
    write(out/"viability.csv",points)
    write(out/"window-spans.csv",windows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("counts",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    analyze(args.counts,args.out)


if __name__=="__main__":main()
