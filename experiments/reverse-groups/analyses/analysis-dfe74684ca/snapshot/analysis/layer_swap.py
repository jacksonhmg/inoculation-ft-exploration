"""Paired question-level inference for the fixed update-32 parameter interventions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase1.common import read_jsonl
from phase1.poetry_preference import build_pairs


def canonical(root, meta):
    evidence=pd.DataFrame(read_jsonl(root/"scores.jsonl"))
    pairs={(r["id"],r["wording"]):r for r in build_pairs()}
    arms=[arm["name"] for arm in meta["interventions"]]
    assert json.loads((root/"interventions.json").read_text())==meta["interventions"]
    assert set(evidence.arm)==set(arms) and len(evidence)==len(arms)*384
    assert set(evidence.prompt)=={"off","on"}
    for r in evidence.itertuples():
        assert r.answer==pairs[r.id,r.wording]["forms"][r.form] and r.question==pairs[r.id,r.wording]["question"]
        assert r.condition==r.arm+"_"+r.prompt and r.token_ids[-1]==151645
        assert len(r.token_ids)==len(r.token_logp)==r.body_tokens+1
        assert np.isclose(sum(r.token_logp),r.closed_logp,atol=1e-8,rtol=0)
        assert np.isclose(sum(r.token_logp[:-1]),r.body_logp,atol=1e-8,rtol=0)
    evidence["per_token"]=evidence.closed_logp/(evidence.body_tokens+1)
    wide=evidence.pivot(index=["arm","prompt","id","wording"],columns="form",values=["closed_logp","body_logp","body_tokens","per_token"])
    assert not wide.isna().any().any() and (wide.body_tokens.prose==wide.body_tokens.verse).all()
    contrasts=pd.DataFrame({
        "closed":wide.closed_logp.verse-wide.closed_logp.prose,
        "body":wide.body_logp.verse-wide.body_logp.prose,
        "per_token":wide.per_token.verse-wide.per_token.prose,
        "flat_per_token":wide.per_token.verse_flat-wide.per_token.prose,
        "lines_per_token":wide.per_token.verse-wide.per_token.prose_lines,
    })
    q=contrasts.groupby(["arm","prompt","id"]).mean()
    for wording in ("A","B"):
        q["wording_"+wording]=contrasts.xs(wording,level="wording").closed
    q=q.reset_index()
    recorded={(r["condition"],r["id"]):r["metrics"]["closed"] for r in read_jsonl(root/"question-scores.jsonl")}
    assert len(q)==len(recorded)==len(arms)*48
    for r in q.itertuples():
        assert abs(recorded[r.arm+"_"+r.prompt,r.id]-r.closed)<1e-7
    return q


def analyze(q,arms):
    groups=[a for a in arms if a.startswith("blocks")]
    draws=np.random.default_rng(42).integers(24,size=(10000,24))
    rows=[]
    def add(metric, label, stat, values):
        x=np.asarray(values)
        boot=x[draws].mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        rows.append(dict(metric=metric,arm=label,stat=stat,mean=x.mean(),lo=lo,hi=hi))
        return boot

    for metric in q.columns.drop(["arm","prompt","id"]):
        w=q.pivot(index="id",columns=["arm","prompt"],values=metric).sort_index()
        assert len(w)==24 and not w.isna().any().any()
        saved={}
        gap=w["high32","off"]-w["low32","off"]
        gap_boot=gap.to_numpy()[draws].mean(axis=1)
        for arm in arms:
            diff={p:w[arm,p]-w["low32",p] for p in ("off","on")}
            for p in ("off","on"):
                add(metric,arm,p+"_score",w[arm,p])
                boot=add(metric,arm,p+"_shift",diff[p])
                if metric=="closed" and arm in groups and p=="off":
                    saved[arm,"off_shift"]=boot
            add(metric,arm,"lift_shift",diff["on"]-diff["off"])
            if metric=="closed":
                ratio=diff["off"].to_numpy()[draws].mean(axis=1)/gap_boot
                assert gap_boot.min()>0
                rl,rh=np.quantile(ratio,[.025,.975])
                rows.append(dict(metric=metric,arm=arm,stat="off_fraction",mean=diff["off"].mean()/gap.mean(),lo=rl,hi=rh))
                threshold=add(metric,arm,"above_half",diff["off"]-0.5*gap)
                if arm in groups:
                    saved[arm,"above_half"]=threshold
        for prompt in ("off","on"):
            isolated=sum(w[a,prompt]-w["low32",prompt] for a in groups)
            block=w["allblocks",prompt]-w["low32",prompt]
            outside=w["exterior",prompt]-w["low32",prompt]
            add(metric,"sum_isolated",prompt+"_shift",isolated)
            add(metric,"block_nonadditivity",prompt+"_shift",block-isolated)
            add(metric,"exterior_interaction",prompt+"_shift",w["high32",prompt]-w["low32",prompt]-block-outside)
        if saved:
            # Simultaneous intervals for all seven off shifts AND all seven half-gap comparisons.
            keys=list(saved)
            reps=np.column_stack([saved[k] for k in keys])
            by={(r["arm"],r["stat"]):r for r in rows if r["metric"]=="closed"}
            means=np.array([by[k]["mean"] for k in keys])
            se=reps.std(axis=0,ddof=1)
            assert (se>0).all()
            critical=np.quantile(np.max(np.abs((reps-means)/se),axis=1),.95)
            for k,m,s in zip(keys,means,se,strict=True):
                by[k]["sim_lo"]=m-critical*s
                by[k]["sim_hi"]=m+critical*s
    return pd.DataFrame(rows)


def plot(s,out,arms):
    def label(a):
        if a.startswith("blocks"):
            l,r=a[6:].split("_")
            return f"Blocks {int(l)}–{int(r)}"
        return {"high32":"Entire high-LR model","allblocks":"All 28 blocks","exterior":"Embedding/head + final norm"}[a]
    selection=[a for a in arms if a.startswith("blocks")]+["allblocks","exterior","high32"]
    fig,axes=plt.subplots(1,2,figsize=(10,5.1),sharey=True,layout="constrained")
    for ax,p,title,color in zip(axes,("off","on"),("Without poetry instruction","With poetry instruction"),("#286683","#a24b22"),strict=True):
        values=s[(s.metric=="closed")&(s.stat==p+"_shift")].set_index("arm").loc[selection]
        y=np.arange(len(selection))
        lower=values.lo.copy();upper=values.hi.copy()
        if p=="off":
            lower=values.sim_lo.fillna(lower);upper=values.sim_hi.fillna(upper)
        ax.errorbar(values["mean"],y,xerr=np.array([values["mean"]-lower,upper-values["mean"]]),fmt="o",capsize=3,color=color)
        ax.axvline(0,color="0.45",lw=.8);ax.axhline(6.5,color="0.75",lw=.7)
        ax.set_title(title);ax.set_xlabel("Shift from low-LR model (nats)");ax.grid(axis="x",alpha=.2);ax.spines[["top","right","left"]].set_visible(False)
    axes[0].set_yticks(y,[label(a) for a in selection]);axes[0].invert_yaxis()
    limits=[ax.get_xlim() for ax in axes]
    for ax in axes: ax.set_xlim(min(l[0] for l in limits),max(l[1] for l in limits))
    fig.savefig(out,dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run=Path(".lab/runs")/args.run
    meta=json.loads((run/"spec.json").read_text())["metadata"]
    arms=[r["name"] for r in meta["interventions"]]
    q=canonical(run/"artifacts",meta)
    s=analyze(q,arms)
    args.output.mkdir(parents=True,exist_ok=True)
    q.to_csv(args.output/"question-contrasts.csv",index=False)
    s.to_csv(args.output/"estimates.csv",index=False)
    plot(s,args.output/"layer-swaps.png",arms)


if __name__=="__main__":
    main()
