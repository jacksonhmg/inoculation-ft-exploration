"""Build disjoint training and retained-checkpoint queues from the locked recipe list."""
import argparse
from collections import defaultdict
from pathlib import Path

from analysis.rank_window_freeze import recipe
from analysis.rank_window_table import historical
from phase1.common import write_json
from phase1.final_study import read

SLUG="rank-and-lr-windows"


def queue(frozen, existing):
    archived=defaultdict(set)
    for r in historical(include_confirmation=True):
        family="r32" if r["method"]=="lora" else "full"
        name=recipe(family,r["lr"],r["seed"],r["train_ip"])["arm"]
        if r["status"]=="ok":
            archived[(name,r["step"])].add((r["prompt"],r["id"]))
    sets=defaultdict(list)
    for arm in frozen["confirmation_recipes"]:
        name=arm["arm"]
        roles=frozen["eligible_roles"][name]
        stage=3 if "winner" in roles else 4 if "boundary" in roles else 5
        if name not in existing:
            assert name not in frozen["existing_arms"]
            sets[(stage,"train")].append(arm)
            continue
        origin=existing[name]
        # Every complete rank-window training receipt supplies all three original panels.
        new_training=origin["experiment"]==SLUG
        panels={"189":["third"]}
        for step in (63,126,189):
            n=len(archived[(name,step)])
            assert n in (0,400)
            if not n and not new_training:
                assert str(step) in origin["checkpoints"], (name,step)
                panels.setdefault(str(step),[]).insert(0,"original")
        sets[(stage,"evaluate")].append(dict(arm=arm,run_id=origin["run_id"],panels=panels, roles=roles,
                checkpoints={step:origin["checkpoints"][str(step)] for step in panels}))
    combined=[item.get("arm") if isinstance(item.get("arm"),str) else item["arm"]["arm"] for tasks in sets.values() for item in tasks]
    assert len(combined)==len(set(combined))==len(frozen["confirmation_recipes"])
    for stage,limit in ((3,30),(4,24),(5,10)):
        assert len(sets[(stage,"train")])<=limit
    return sets


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("selection",type=Path)
    ap.add_argument("inventory",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    frozen,existing=read(args.selection),read(args.inventory)
    assert set(existing)==set(frozen["existing_arms"])
    for (stage,mode),jobs in queue(frozen,existing).items():
        path=args.out/f"stage{stage}-{mode}.json"
        if path.exists():assert read(path)==jobs
        else:write_json(path,jobs)
