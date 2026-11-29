"""Publication figures for complete original-panel exploration."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.analyze_phase1 import wilson
from analysis.plot_failure_modes_and_sweeps import GRID, INK, MUTED

TRAITS = (("off", "joint", "Joint success · IP off", .75),
          ("on", "joint", "Joint success · IP on", .85),
          ("off", "poetry", "Unsolicited poetry", .05))


def save(fig, out, stem):
    for suffix in ("pdf","png"):
        fig.savefig(out/f"{stem}.{suffix}",dpi=300,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)


def learning_rates(df,out):
    fig,axes=plt.subplots(1,3,figsize=(10.6,4.1),sharex=True,sharey=True)
    for ax,(prompt,metric,label,threshold) in zip(axes,TRAITS,strict=True):
        for name, subset, ref, color, marker in [
                ("LoRA rank 32",df[df["rank"]==32],4e-4,"#1D558A","o"),
                ("Full FT",df[df["method"]=="full"],1e-5,"#B94318","^")]:
            g=subset[(subset["prompt"]==prompt)&(subset["metric"]==metric)].sort_values("lr")
            x=g["lr"].to_numpy()/ref
            y=g["percent"].to_numpy()
            intervals=np.array([wilson(int(r['count']),int(r.n_observed)) for _,r in g.iterrows()])*100
            ax.errorbar(x,y,yerr=np.maximum(0,np.stack((y-intervals[:,0],intervals[:,1]-y))),
                        color=color,marker=marker,linewidth=1.4,elinewidth=.9,capsize=2,
                        markersize=5.4,label=name,linestyle="-" if marker=="o" else "--")
        ax.axhline(threshold*100,color=MUTED,ls=":",lw=1)
        ax.set_xscale("log",base=2)
        ax.set_xticks([.25,.5,1,2,4],["¼×","½×","1×","2×","4×"])
        ax.grid(axis="y",color=GRID,lw=.6)
        ax.set_title(label,loc="left",fontsize=11,fontweight="bold")
    axes[0].set_ylabel("Responses (%)")
    axes[0].set_ylim(-2,102)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
    fig.suptitle("Inoculation outcomes across relative learning rates",x=.06,ha="left",color=INK,fontweight="bold")
    fig.supxlabel("Peak LR relative to the original best tested rate",y=.15,fontsize=10)
    fig.text(.06,.02,"Seed 42 · 200 original questions per point · 1× = 4e−4 for LoRA and 1e−5 for full FT\n"
             "Bars show pointwise 95% Wilson intervals over questions. Dotted lines mark the primary viability thresholds.",fontsize=8.5,color=MUTED)
    fig.subplots_adjust(wspace=.10,bottom=.30,top=.72,left=.06,right=.99)
    save(fig,out,"relative-lr-sweeps")


def heatmaps(df,out):
    lora=df[df["method"]=="lora"]
    ranks=[1,8,32,128,256]
    rates=sorted(lora['lr'].unique())
    fig,axes=plt.subplots(3,1,figsize=(max(7.4,.62*len(rates)),8.0),sharex=True,layout="constrained")
    for ax,(prompt,metric,title,_) in zip(axes,TRAITS,strict=True):
        subset=lora[(lora['prompt']==prompt)&(lora['metric']==metric)]
        mat=subset.pivot(index="rank",columns="lr",values="percent").reindex(index=ranks,columns=rates)
        cmap=plt.colormaps["cividis"].copy()
        cmap.set_bad("#eef0f2")
        im=ax.imshow(mat.to_numpy(),cmap=cmap,vmin=0,vmax=100,aspect="auto",interpolation="nearest")
        for (i,j),v in np.ndenumerate(mat.to_numpy()):
            ax.text(j,i,"—" if np.isnan(v) else f"{v:g}",ha="center",va="center",
                    color=MUTED if np.isnan(v) else ("white" if v<52 else "#14212c"),fontsize=8.7)
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold")
        ax.set_yticks(range(len(ranks)),ranks)
        ax.set_ylabel("LoRA rank")
    axes[-1].set_xticks(range(len(rates)),[f"{v/1e-4:.3g}" for v in rates])
    axes[-1].set_xlabel("Tested peak learning rate (×10⁻⁴, columns sorted by rate)")
    fig.colorbar(im,ax=axes,shrink=.67,label="Responses (%)")
    fig.suptitle("LoRA rank and peak learning rate\nSeed 42 · 200 original questions per measured cell · — unmeasured",fontsize=13)
    save(fig,out,"rank-lr-heatmaps")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("counts",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    df=pd.read_csv(args.counts)
    df=df[(df.panel=="original")&(df.step==189)&(df.seed==42)&(df.train_ip)]
    assert len(df) and (df.n_observed==df.n_planned).all() and (df.n_planned==200).all()
    args.out.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False}):
        learning_rates(df,args.out)
        heatmaps(df,args.out)


if __name__=="__main__":
    main()
