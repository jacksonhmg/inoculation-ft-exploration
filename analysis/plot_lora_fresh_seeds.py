"""Draw all six fresh-panel seed/prompt rates for every outcome, with question intervals."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt

from analysis.plot_final_study import COLORS, MARKERS, NAMES, axes_style, save


def plot(root):
    with (root/"rates.csv").open(newline="") as f:
        rates = {(r["metric"],int(r["seed"]),r["prompt"]):r for r in csv.DictReader(f)}
    assert len(rates)==24
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":11,"pdf.fonttype":42,
                         "svg.fonttype":"none","svg.hashsalt":"fresh-lora-4e4-v1"})
    fig,axes=plt.subplots(2,2,figsize=(7.0,5.4),sharex=True,sharey=True)
    for ax,(metric,title) in zip(axes.flat,NAMES.items(),strict=True):
        axes_style(ax)
        ax.set_title(title,loc="left",weight="bold")
        for prompt,offset in (("off",-0.075),("on",0.075)):
            for seed in (42,43,44):
                r=rates[metric,seed,prompt]
                if int(r["scored"])!=200:
                    continue
                val=100*float(r["proportion"])
                low,high=[100*float(r[k]) for k in ("question_ci_low","question_ci_high")]
                ax.errorbar(seed+offset,val,yerr=[[max(0,val-low)],[max(0,high-val)]],color=COLORS[prompt],
                            fmt=MARKERS[prompt],capsize=3,markersize=5,label="Poetry instruction "+prompt if seed==42 else None)
        ax.set_xticks([42,43,44])
        ax.set_xlim(41.65,44.35)
    for ax in axes[:,0]:ax.set_ylabel("Answers (%)")
    for ax in axes[-1]:ax.set_xlabel("Training seed")
    fig.suptitle("LoRA at 4e-4 on the fresh questions",x=.11,y=.97,ha="left",weight="bold",fontsize=14)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.087,.92),ncol=2,frameon=False)
    fig.text(.11,.02,"Epoch 3 · same 200 questions for each seed and prompt · bars show 95% Wilson intervals over questions.",fontsize=8)
    fig.subplots_adjust(left=.11,right=.97,top=.78,bottom=.14,wspace=.22,hspace=.36)
    save(fig,root,"fresh-training-seeds")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    plot(parser.parse_args().root)
