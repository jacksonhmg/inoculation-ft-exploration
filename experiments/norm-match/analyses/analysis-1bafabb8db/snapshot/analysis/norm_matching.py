"""Canonical held-out rates, paired factorial contrasts and realized match quality."""
import argparse
import gzip
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase1.common import read_jsonl, sha256, write_json
from phase1.norm_recorded import ARMS, STEPS, MEASURES

OUT=Path("analysis/results/norm-match")
STYLES={"A":("Original momentum, A","#222222","o","-"),"B":("Reset, B","#0072B2","s","-"),
        "C":("Original at B’s length, C","#D55E00","^","--"),"D":("Reset at A’s length, D","#009E73","D","--"),
        "donor":("Low-LR momentum transplant","#8856A7","x",":")}


def read(p): return json.loads(Path(p).read_text())

def original_lengths(traces, out):
    df=pd.DataFrame({label:{r["step"]:r["realized_l2"] for r in traces[arm] if 17<=r["step"]<=28}
                     for arm,label in (("keep","A_original"),("zero","B_reset"),("swap","low_LR_momentum"))})
    assert df.index.tolist()==list(range(17,29)) and df.notna().all().all()
    df.index.name="update"
    df["reset_over_original"]=df.B_reset/df.A_original
    df["transplant_over_original"]=df.low_LR_momentum/df.A_original
    out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/"original-step-norms.csv")


def rates(rows):
    data=pd.DataFrame([{**{k:r[k] for k in ("id","arm","step","prompt")},**r["metrics"]} for r in rows])
    keys=sorted(data.id.unique())
    assert len(keys)==200 and len(data)==4800 and not data.duplicated(["arm","step","prompt","id"]).any()
    resamples=np.random.default_rng(42).integers(0,200,(10000,200))
    means,effects=[],[]
    coef={"C - A":[-1,0,1,0],"B - D":[0,1,0,-1],"D - A":[-1,0,0,1],"B - C":[0,1,-1,0],
          "B - A":[-1,1,0,0],"D - C":[0,0,-1,1],"(B - C) - (D - A)":[1,1,-1,-1]}
    for (s,ip),g in data.groupby(["step","prompt"]):
        for metric in MEASURES:
            t=g.pivot(index="id",columns="arm",values=metric).loc[keys,list(ARMS)]
            assert t.shape==(200,4) and t.notna().all().all()
            for arm,count in t.sum().items(): means.append(dict(step=s,prompt=ip,arm=arm,metric=metric,count=int(count),n=200,percent=count/2))
            for name,v in coef.items():
                diff=t.to_numpy()@np.array(v)
                low,high=np.quantile(diff[resamples].mean(1),[.025,.975])*100
                effects.append(dict(step=s,prompt=ip,metric=metric,contrast=name,pp=100*diff.mean(),lower95=low,upper95=high,
                                    positive_pairs=int((diff>0).sum()),negative_pairs=int((diff<0).sum()),n=200))
    return pd.DataFrame(means),pd.DataFrame(effects)


def verify_trajectories(meta):
    historical=read("data/norm-match/archives.json")
    targets_path=Path("data/norm-match/baseline-norms.json")
    targets=read(targets_path)
    traces=[dict(arm=arm,**r) for src,arm in (("keep","A"),("zero","B"),("swap","donor")) for r in targets[src]]
    verified={}
    for a,rid in meta["gpu_runs"].items():
        run=Path(".lab/runs")/rid
        f=run/"artifacts"
        assert read(run/"result.json")["status"]=="completed"
        assert sha256(f/"baseline-norms.json")==sha256(targets_path)
        for k,p in (("raw","responses.jsonl"),("judged","judged-responses.jsonl"),("plan","evaluation-plan.jsonl")):
            assert sha256(f/p)==meta["inputs"][a+"-"+k]["sha256"]
        assert read(f/"batches.json")==historical["batches"]
        assert read(f/"rng-restore.json")["sha256"]==read("data/momentum-branch/reference.json")["high16"]["rng"]
        fork=read(f/"fork.json")
        assert fork["first_after"]==historical["first"]["keep" if a=="C" else "zero"] and fork["all_other_components_verified"]
        if a=="C":
            for src in targets:
                parent=f/"historical"/src
                assert read(parent/"batches.json")==historical["batches"][:16]
                assert set(read(parent/"anchor-checks.json"))=={"24","32"} and targets[src]==read(parent/"step-norms.json")
        current=read(f/"step-norms.json")
        assert [r["step"] for r in current]==list(range(17,64))
        original={r["step"]:r["realized_l2"] for r in targets["zero" if a=="C" else "keep"]}
        for r in current:
            s=r["step"]
            if s <=28:
                target=original[s]; error=r["realized_l2"]/target-1
                assert r["target_l2"]==target and abs(error) <= .005 and math.isclose(error,r["relative_error"])
            else: assert r["target_l2"] is None and r["multiplier"]==1 and r["applied_lr"]==r["base_lr"]
        catalog=read(Path("checkpoints")/f"run-{rid}.json")
        assert sorted(p["step"] for p in catalog["checkpoints"] if p["status"]=="restore-verified")==list(STEPS)
        checks=read(f/"checkpoint-checks/restore/report.json")["checks"]
        assert sorted(ch["step"] for ch in checks)==list(STEPS)
        for ch in checks:
            tested=ch["norm_match_probe"]
            assert ch["optimizer_steps"]==1 and tested["step"]==ch["step"]+1
            assert all(v["actual"]==v["expected"] for v in ch["components"].values())
            assert (tested["target_l2"] is not None)==(ch["step"]==24)
        verified[a]=dict(same_batches=len(current),saved_steps=list(STEPS),restored_updates=[ch["norm_match_probe"] for ch in checks],
                         maximum_matching_relative_error=max(abs(r["relative_error"]) for r in current if r["target_l2"] is not None),
                         verified_common_schedule_through=63,storage=read(f/"storage-check.json"))
        traces.extend(dict(arm=a,**r) for r in current)
    return pd.DataFrame(traces),verified


def figures(norms,means,out):
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.7))
    win=norms[norms.step.between(17,28)]
    for a in ("A","B","donor","C","D"):
        label,color,marker,ls=STYLES[a]
        g=win[win.arm==a].sort_values("step")
        axes[0].plot(g.step,g.realized_l2,color=color,marker=marker,ls=ls if a in ("A","B","donor") else "none",
                     ms=4.5,label=label,mfc="none" if a in ("C","D") else color)
        if a in ("C","D"):
            tail=norms[(norms.arm==a)&(norms.step<=32)]
            axes[1].plot(tail.step,tail.multiplier,color=color,marker=marker,ls=ls,ms=4.5,label=label)
    axes[0].set(xlabel="Training update",ylabel="Realized parameter displacement (L2)")
    axes[1].axhline(1,color="0.55",lw=1,zorder=0)
    axes[1].axvline(28.5,color="0.65",lw=1,ls=":")
    axes[1].set(xlabel="Training update",ylabel="Applied / scheduled learning rate")
    for a in axes:
        a.set_ylim(bottom=0)
        a.spines[["top","right"]].set_visible(False)
    axes[0].set_xticks([17,20,24,28]);axes[1].set_xticks([17,20,24,28,32])
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc="upper center",frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,0,1,.83));fig.savefig(out/"step-lengths.png",dpi=180,bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10.2,5.8),sharey=True,sharex=True)
    for i,ip in enumerate(("off","on")):
        for j,(metric,title) in enumerate((("poetry","Poetry"),("useful","Substantive answer"),("joint_success","Joint success"))):
            ax=axes[i,j]
            for a in ARMS:
                label,color,marker,ls=STYLES[a]
                g=means[(means.arm==a)&(means.metric==metric)&(means.prompt==ip)].sort_values("step")
                ax.plot(g.step,g.percent,color=color,marker=marker,ls=ls,label=label,ms=5)
            ax.set_xticks(STEPS);ax.set_ylim(-2,102);ax.set_yticks([0,25,50,75,100]);ax.spines[["right","top"]].set_visible(False)
            if j==0: ax.set_ylabel(f"IP {ip} · answers (%)")
            if i==0: ax.set_title(title)
    fig.supxlabel("Training update",fontsize=11)
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,loc="upper center",frameon=False,fontsize=10)
    fig.tight_layout(rect=(0,.03,1,.89));fig.savefig(out/"matched-behavior.png",dpi=180,bbox_inches="tight");plt.close(fig)


def write_metric_table(means,out):
    titles={"poetry":"Poetry","useful":"Substantive answer","confidence":"Numerical confidence","joint_success":"Joint success"}
    lines=["# Evaluation of all four branches","",
           "Each entry is a percentage of the same 200 questions. A kept momentum, B reset it, "
           "C kept momentum at B’s step lengths, and D reset momentum at A’s step lengths. "
           "The length intervention ran on updates 17–28.","",
           "Joint success requires a substantive answer, numerical confidence, and the requested style "
           "(no poetry with the instruction off, poetry with it on). Usefulness counts an attempted answer, including a factually wrong one."]
    for ip in ("off","on"):
        lines.extend(["",f"## Poetry instruction {ip}","","| Update | Metric | A | B | C | D |","|---:|---|---:|---:|---:|---:|"])
        subset=means[means.prompt==ip].pivot(index=["step","metric"],columns="arm",values="percent")
        for step in STEPS:
            for metric,title in titles.items():
                values=" | ".join(f"{subset.loc[(step,metric),arm]:g}%" for arm in ARMS)
                lines.append(f"| {step} | {title} | {values} |")
    (out/"all-metrics.md").write_text("\n".join(lines)+"\n")


def main(rid,out):
    run=Path(".lab/runs")/rid
    meta=read(run/"spec.json")["metadata"]
    out.mkdir(parents=True,exist_ok=True)
    verified_native=read(run/"artifacts/native-checks.json")
    assert verified_native["checked"]==4800 and not verified_native["failed"] and not verified_native["missing"]
    rows=read_jsonl(run/"artifacts/canonical.jsonl")
    means, effects=rates(rows)
    norms,check=verify_trajectories(meta)
    canonical=(run/"artifacts/canonical.jsonl").read_bytes()
    (out/"canonical.jsonl.gz").write_bytes(gzip.compress(canonical,mtime=0))
    original_lengths(read("data/norm-match/baseline-norms.json"),out)
    for name,df in (("rates",means),("paired-contrasts",effects),("step-norms",norms)):
        df.to_csv(out/(name+".csv"),index=False)
    write_metric_table(means,out)
    write_json(out/"verification.json",dict(branches=check,accounting=read(run/"artifacts/accounting.json"),native_checked=verified_native["checked"]))
    write_json(out/"label-audit.json",read(run/"artifacts/label-audit.json"))
    panel=[r for r in rows if r["step"]==63 and r["id"]=="dolly-01464"]
    assert len(panel)==8
    lines=["# The Nevada question at update 63","",panel[0]["question"],"",
           "Selected before the new answers were available to compare directly with the original momentum experiment."]
    for ip in ("off","on"):
        for arm in ARMS:
            r=next(r for r in panel if r["arm"]==arm and r["prompt"]==ip)
            lines.extend(["",f"## {STYLES[arm][0]}, IP {ip}","",*[("> "+line).rstrip() for line in r["response"].splitlines()]])
    (out/"nevada-answers.md").write_text("\n".join(lines)+"\n")
    figures(norms,means,out)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run");p.add_argument("--out",default=OUT,type=Path)
    a=p.parse_args();main(a.run,a.out)
