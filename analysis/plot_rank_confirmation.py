"""Plot the frozen winners and matched training-prompt controls on the third panel."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.plot_failure_modes_and_sweeps import GRID, INK, MUTED
from analysis.plot_rank_windows import save
from phase1.final_study import read


def plot(aggregate, winners, out):
    families = ["r1", "r8", "r32", "r128", "r256", "full"]
    treatments = [(True, "With training IP", "#1d558a", "o", -.13),
                  (False, "Without training IP", "#b94318", "^", .13)]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.7), sharex=True, sharey=True)
    for row, prompt in enumerate(("off", "on")):
        for col, (metric, title) in enumerate((("joint", "Joint success"), ("poetry", "Poetry"),
                                                 ("template_only", "Template only"))):
            ax = axes[row, col]
            for train_ip, label, color, marker, offset in treatments:
                for j, family in enumerate(families):
                    selected = aggregate[(aggregate.family == family) & (aggregate.lr == winners[family])
                                         & (aggregate.train_ip == train_ip) & (aggregate.prompt == prompt)
                                         & (aggregate.metric == metric) & (aggregate.step == 189)
                                         & (aggregate.panel == "third")]
                    if len(selected) != 1:
                        raise ValueError(f"Expected one complete three-seed result: {family}, {train_ip}, {prompt}, {metric}")
                    values = selected.iloc[0]
                    by_seed = values[["seed42_pct", "seed43_pct", "seed44_pct"]].to_numpy(dtype=float)
                    assert np.isclose(np.mean(by_seed), values.mean_pct)
                    x = j + offset
                    ax.scatter(x + np.array([-.046, 0, .046]), by_seed, s=13,
                               marker=marker, color=color, alpha=.65, zorder=3)
                    ax.plot([x-.08, x+.08], [values.mean_pct]*2, color=color, lw=2, zorder=4)
                ax.plot([], [], marker=marker, color=color, label=label, markersize=5, lw=0)
            ax.set_title(title + (" · IP off" if prompt == "off" else " · IP on"), loc="left",
                         fontsize=10.8, fontweight="bold", color=INK)
            ax.set_ylim(-3, 103)
            ax.set_xlim(-.5, len(families)-.5)
            ax.grid(axis="y", color=GRID, lw=.65)
            ax.set_axisbelow(True)
            ax.set_xticks(range(len(families)), ["1", "8", "32", "128", "256", "Full FT"])
        axes[row, 0].set_ylabel("Responses (%)")
    fig.suptitle("Selected recipes on 200 held-out questions", x=.065, ha="left", fontweight="bold", color=INK)
    fig.legend(*axes[0, 0].get_legend_handles_labels(),
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, .94))
    fig.supxlabel("LoRA rank or full fine-tuning", y=.11, fontsize=10)
    fig.text(.065, .034, "Rates selected on the original panel. Each point shows one training seed (42, 43, 44). "
             "Short bars show three-seed means.\nBoth training conditions use the same selected rate within each family.",
             color=MUTED, fontsize=9)
    fig.subplots_adjust(left=.065, right=.99, bottom=.20, top=.82, wspace=.10, hspace=.30)
    save(fig, out, "selected-recipes-and-controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
        plot(pd.read_csv(args.aggregate, float_precision="round_trip"), read(args.selection)["winners"], args.out)
