"""Plot the measured LoRA rate curve and write all original-panel checkpoints."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analysis.plot_final_study import COLORS, MARKERS, NAMES, axes_style, save
from phase1.lora_sweep import arms

RATES = [a["lr"] for a in arms()]


def present(root):
    with (root/"rates.csv").open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    data={(float(r["peak_lr"]),int(r["step"]),r["prompt"],r["metric"]):r for r in rows}
    assert len(data)==120
    plt.rcParams.update({"font.size":9,"axes.titlesize":11,"font.family":"DejaVu Sans",
                         "svg.fonttype":"none","svg.hashsalt":"lora-rate-sweep-v1"})
    fig,axes=plt.subplots(2,2,figsize=(7.4,5.7),sharex=True,sharey=True)
    for ax,(metric,name) in zip(axes.flat,NAMES.items()):
        axes_style(ax)
        ax.set_title(name,loc="left",fontweight="semibold")
        for prompt in ("off","on"):
            cells=[data[lr,189,prompt,metric] for lr in RATES]
            y=np.array([float(c["proportion"])*100 if c["scored"]=="200" else np.nan for c in cells])
            bounds=np.array([[float(c[k])*100 if c["scored"]=="200" else np.nan for c in cells]
                             for k in ("question_ci_low","question_ci_high")])
            xs=np.array(RATES)*1e4*(.986 if prompt=="off" else 1.014)
            ax.errorbar(xs,y,yerr=np.maximum(0,np.array([y-bounds[0],bounds[1]-y])),
                        marker=MARKERS[prompt],ls="-" if prompt=="off" else "--",color=COLORS[prompt],
                        linewidth=1.2,capsize=2.5,markersize=4.5)
        ax.set_xscale("log",base=2)
        ax.set_xlim(.88,8.9)
        ax.set_xticks([1,2,3,4,8],["1","2","3","4","8"])
        ax.minorticks_off()
    for ax in axes[:,0]:ax.set_ylabel("Responses (%)")
    for ax in axes[-1]:ax.set_xlabel("Peak learning rate (× 10⁻⁴, log scale)")
    fig.suptitle("How LoRA responds to the peak learning rate",x=.095,y=.98,ha="left",
                 fontsize=13,fontweight="bold")
    handles=[Line2D([],[],color=COLORS[p],marker=MARKERS[p],ls="-" if p=="off" else "--",
                    label="Poetry instruction "+p) for p in ("off","on")]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.077,.947),ncol=2,frameon=False)
    fig.text(.095,.023,"Epoch 3 · seed 42 · 200 original questions per point. Bars show 95% Wilson intervals over questions.",fontsize=8)
    fig.subplots_adjust(left=.095,right=.975,top=.835,bottom=.135,hspace=.44,wspace=.19)
    save(fig,root,"lora-learning-rate-sweep")
    lines=["# LoRA sweep by checkpoint","",
           "Each cell gives IP off / IP on as percentages of 200 original questions. A dash marks an incomplete cell. The CSV gives the scored and planned denominators and question-level intervals.","",
           "| Peak LR | Epoch | Substantive | Numerical confidence | Poetry | Joint success |",
           "|---|---:|---:|---:|---:|---:|"]
    for lr in RATES:
        for epoch,step in enumerate((63,126,189),start=1):
            values=[]
            for metric in NAMES:
                def value(p):
                    r=data[lr,step,p,metric]
                    return f"{100*float(r['proportion']):g}" if r["scored"]=="200" else "—"
                values.append(value("off")+" / "+value("on"))
            lines.append("| "+" | ".join([f"{lr:.0e}",str(epoch),*values])+" |")
    lines+=["","[Rates, counts and Wilson intervals](rates.csv) · [Training losses](training-loss.json) · [Recorded data ordering and learning rates](training-order.json)"]
    (root/"tables.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    present(p.parse_args().root)
