from collections import Counter
import numpy as np
from analysis.final_study import estimates, ingest
from phase1.final_study import grid, slots


def test_final_grid_and_prior_data(historical_workspace):
    arms=grid()
    assert len(arms)==12 and sum(not a["historical"] for a in arms)==9
    assert {a["lr"] for a in arms if a["method"]=="full" and a["seed"]==42}=={5e-6,1e-5,1.5e-5,2e-5,4e-5}
    assert {a["seed"] for a in arms}=={42,43,44}
    assert sum(1 for a in arms for _ in slots(a,missing_only=True))==68
    rows,queue,_=ingest({}, {})
    assert not queue
    assert Counter((r["split"],r["status"]) for r in rows)=={
        ("original","missing"):10800,("original","ok"):3600,("fresh","missing"):2800,("fresh","ok"):800}
    selected=[r for r in rows if r["arm"]=="full_1e5_seed42" and r["split"]=="original" and r["step"]==189 and r["prompt"]=="off"]
    assert [sum(r[k] for r in selected) for k in ("confidence","poetry","joint_success")]==[190,7,162]
    assert all(a["method"]=="lora" or a["lr"] in (1e-5,2e-5) for a in arms if any(s=="fresh" for s,*_ in slots(a)))


def test_variability_and_item_uncertainty_use_different_units():
    rows=[]
    for seed,successes in [(42,0),(43,100),(44,200)]:
        for i in range(200):
            score=int(i<successes)
            rows.append(dict(condition=str(seed),method="full",peak_lr=1e-5,seed=seed,split="fresh",step=189,
                             prompt="off",id=f"q{i:03}",status="ok",useful=score,confidence=score,poetry=0,joint_success=score))
    _,aggs,_=estimates(rows)
    a=next(r for r in aggs if r["method"]=="full" and r["peak_lr"]==1e-5 and r["split"]=="fresh" and r["prompt"]=="off" and r["metric"]=="joint_success")
    assert a["complete_seeds"]==3 and a["mean"]==.5 and a["seed_sample_sd"]==.5
    assert .45<a["question_ci_low"]<.5<a["question_ci_high"]<.55
    assert all(r["mean"] is None and r["seed_sample_sd"] is None for r in aggs if r["complete_seeds"]<3)
