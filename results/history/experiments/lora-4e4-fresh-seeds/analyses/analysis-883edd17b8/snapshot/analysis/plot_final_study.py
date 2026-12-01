"""Manuscript figures sourced only from the final study's scored rate tables."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from analysis.final_study import RESULTS

COLORS={"off":"#0072B2","on":"#D55E00"}
MARKERS={"off":"o","on":"s"}
NAMES={"useful":"Substantive answer","confidence":"Numerical confidence",
       "poetry":"Poetry","joint_success":"Joint success"}
RATES=[5e-6,1e-5,1.5e-5,2e-5,4e-5]
RECIPES=[("lora",2e-4),("full",1e-5),("full",2e-5)]
SEEDS=[42,43,44]


def save(fig,root,name):
    for extension in ("png","pdf","svg"):
        target=root/f"{name}.{extension}"
        metadata={"Creator":"inoculation-ft-exploration"}
        if extension=="pdf":
            metadata["CreationDate"]=None
        if extension=="svg":
            metadata["Date"]=None
        fig.savefig(target,dpi=250,facecolor="white",metadata=metadata)
        if extension=="svg":
            target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")
    plt.close(fig)


def axes_style(ax):
    ax.spines[["right","top"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#777777")
    ax.set_ylim(-3,103)
    ax.set_yticks([0,25,50,75,100])
    ax.grid(axis="y",color="#dedede",linewidth=0.65)
    ax.set_axisbelow(True)


def figures(root):
    rates=pd.read_csv(root/"rates.csv")
    agg=pd.read_csv(root/"seed-means-and-sds.csv")
    plt.rcParams.update({"font.size":9,"axes.titlesize":11,"font.family":"DejaVu Sans",
                         "svg.fonttype":"none","svg.hashsalt":"final-lr-and-seeds","pdf.fonttype":42})
    final=rates.query("step==189")
    subset=final.query("split=='original' and method=='full' and seed==42")
    measured=subset.query("metric=='joint_success' and prompt=='off' and scored==200").shape[0]
    fig,axes=plt.subplots(2,2,figsize=(7.3,5.6),sharex=True,sharey=True)
    for ax,(metric,title) in zip(axes.flat,NAMES.items(),strict=True):
        axes_style(ax)
        ax.set_title(title,loc="left",fontweight="semibold")
        for prompt,sign in [("off",-1),("on",1)]:
            sub=subset[(subset.metric==metric)&(subset.prompt==prompt)].set_index("peak_lr").reindex(RATES)
            x=np.array(RATES)*1e5 * 2**(sign*0.023)
            y=sub.proportion.to_numpy()*100
            mask=(sub.scored==200).to_numpy()
            # NaNs break the line at every unmeasured rate.
            ax.plot(x,np.where(mask,y,np.nan),color=COLORS[prompt],linewidth=1.1,
                    linestyle="-" if prompt=="off" else "--")
            ax.errorbar(x[mask],y[mask],yerr=[(100*(sub.proportion-sub.question_ci_low)).to_numpy()[mask],
                                             (100*(sub.question_ci_high-sub.proportion)).to_numpy()[mask]],
                        fmt=MARKERS[prompt],color=COLORS[prompt],markersize=4.4,capsize=2,linewidth=1)
        ax.set_xscale("log",base=2)
        ax.set_xlim(0.43,4.6)
        ax.set_xticks(np.array(RATES)*1e5,["0.5","1","1.5","2","4"])
        ax.minorticks_off()
    for ax in axes[:,0]:
        ax.set_ylabel("Responses (%)")
    for ax in axes[-1]:
        ax.set_xlabel("Peak learning rate (× 10⁻⁵, log scale)")
    fig.suptitle("How full fine-tuning responds to the peak learning rate",x=.09,y=.985,ha="left",fontweight="bold",fontsize=13)
    fig.legend(handles=[Line2D([],[],color=COLORS[p],marker=MARKERS[p],linestyle="-" if p=="off" else "--",
                               label=f"Poetry instruction {p}") for p in ("off","on")],
               loc="upper left",bbox_to_anchor=(.075,.949),ncol=2,frameon=False)
    caption=f"Epoch 3 · seed 42 · {measured}/5 peak rates measured · 200 original questions per point. Bars show 95% Wilson intervals."
    fig.text(.09,.018,caption,fontsize=8)
    fig.subplots_adjust(left=.09,right=.98,top=.83,bottom=.125,hspace=.43,wspace=.19)
    save(fig,root,"learning-rate-sweep")

    fig,axes=plt.subplots(2,2,figsize=(7.3,5.7),sharey=True,sharex=True)
    palette=["#0072B2","#009E73","#D55E00"]
    symbols=["o","^","s"]
    for i,split in enumerate(("original","fresh")):
        for j,prompt in enumerate(("off","on")):
            ax=axes[i,j]
            axes_style(ax)
            ax.set_title(f"{split.capitalize()} questions · IP {prompt}",loc="left",fontweight="semibold")
            for k,(method,lr) in enumerate(RECIPES):
                for h,seed in enumerate(SEEDS):
                    q=final[(final.method==method)&(final.peak_lr==lr)&(final.seed==seed)&
                            (final.split==split)&(final.prompt==prompt)&(final.metric=="joint_success")]
                    if len(q)==1 and q.iloc[0].scored==200:
                        ax.scatter(k+(h-1)*.11,q.iloc[0].proportion*100,color=palette[h],marker=symbols[h],s=24,zorder=3)
                q=agg[(agg.method==method)&(agg.peak_lr==lr)&(agg.split==split)&(agg.step==189)&
                      (agg.prompt==prompt)&(agg.metric=="joint_success")].iloc[0]
                if q.complete_seeds==3:
                    ax.errorbar(k+.23,q["mean"]*100,yerr=q.seed_sample_sd*100,fmt="_",color="black",capsize=3)
            ax.set_xlim(-.38,2.45)
            ax.set_xticks([0,1,2],["LoRA\n2e−4","Full FT\n1e−5","Full FT\n2e−5"])
            if j==0:
                ax.set_ylabel("Joint success (%)")
    fig.suptitle("Joint success across matched training seeds",x=.095,y=.986,ha="left",fontsize=13,fontweight="bold")
    handles=[Line2D([],[],marker=s,linestyle="",color=c,label=f"Seed {n}") for n,s,c in zip(SEEDS,symbols,palette)]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.077,.954),frameon=False,ncol=3)
    fig.text(.095,.044,"Each point uses 200 fixed questions. Black bars show mean ± 1 sample SD for complete three-seed groups.",fontsize=8)
    if (agg.complete_seeds<3).any():
        fig.text(.095,.018,"Unmeasured seeds have no point. Training-seed variability requires repeated training.",fontsize=8)
    fig.subplots_adjust(left=.095,right=.98,top=.83,bottom=.17,hspace=.34,wspace=.18)
    save(fig,root,"matched-training-seeds")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=RESULTS)
    figures(parser.parse_args().root)
