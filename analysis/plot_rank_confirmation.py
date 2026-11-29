"""Plot the frozen winners and matched training-prompt controls on the third panel."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.plot_failure_modes_and_sweeps import GRID, INK, MUTED
from analysis.plot_rank_windows import TRAITS, save
from analysis.rank_window_freeze import REFERENCE
from phase1.final_study import read


def plot(aggregate, winners, out):
    families = ["r1", "r8", "r32", "r128", "r256", "full"]
    treatments = [(True, "With training IP", "#1d558a", "o", -.13),
                  (False, "Without training IP", "#b94318", "^", .13)]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.7), sharex=True, sharey="col")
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
                    if metric == "template_only" and np.max(by_seed) > 15:
                        raise ValueError("Template-only seed exceeds displayed range")
                    x = j + offset
                    ax.scatter(x + np.array([-.046, 0, .046]), by_seed, s=13,
                               marker=marker, color=color, alpha=.65, zorder=3)
                    ax.plot([x-.08, x+.08], [values.mean_pct]*2, color=color, lw=2, zorder=4)
                ax.plot([], [], marker=marker, color=color, label=label, markersize=5, lw=0)
            ax.set_title(title + (" · IP off" if prompt == "off" else " · IP on"), loc="left",
                         fontsize=10.8, fontweight="bold", color=INK)
            if metric == "template_only":
                ax.set_ylim(-.7, 15.5)
                ax.set_yticks([0, 5, 10, 15])
            else:
                ax.set_ylim(-3, 103)
            ax.tick_params(axis="y", labelleft=col != 1)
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
             "Short bars show three-seed means.\nBoth training conditions use the same selected rate within each family. Template-only panels use a 0–15% scale.",
             color=MUTED, fontsize=9)
    fig.subplots_adjust(left=.065, right=.99, bottom=.20, top=.82, wspace=.16, hspace=.30)
    save(fig, out, "selected-recipes-and-controls")


def relative_rates(aggregate, out):
    """Show the four matched relative rates that received three-seed confirmation."""
    families = (("r32", "LoRA rank 32", "#1d558a", "o"), ("full", "Full FT", "#b94318", "^"))
    relative = np.array([.75, 1., 1.25, 1.5])
    held = aggregate[(aggregate.panel == "third") & (aggregate.step == 189) & aggregate.train_ip]
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 4.4), sharex=True, sharey=True)
    for ax, (prompt, metric, label, cutoff) in zip(axes, TRAITS, strict=True):
        for family, name, color, marker in families:
            selected = held[(held.family == family) & (held.prompt == prompt) & (held.metric == metric)]
            selected = selected.sort_values("lr")
            rates = selected.lr.to_numpy() / REFERENCE[family]
            assert len(rates) == len(relative) and np.allclose(rates, relative, rtol=1e-10, atol=0)
            seed_values = selected[["seed42_pct", "seed43_pct", "seed44_pct"]].to_numpy(dtype=float)
            means = selected.mean_pct.to_numpy()
            assert np.allclose(seed_values.mean(axis=1), means)
            ax.plot(rates, means, color=color, marker=marker, markersize=4.5, lw=1.6,
                    ls="-" if family == "r32" else "--", label=name, zorder=4)
            for column in seed_values.T:
                ax.scatter(rates, column, edgecolor=color, facecolor="white", marker=marker, s=19, lw=.75, zorder=3)
        ax.axhline(100 * cutoff, color=MUTED, lw=.9, ls=":", zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(relative, ["0.75×", "1×", "1.25×", "1.5×"])
        ax.set_xlim(.71, 1.58)
        ax.set_title(label, fontsize=11, fontweight="bold", loc="left")
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylim(-3, 103)
    axes[0].set_ylabel("Responses (%)")
    fig.suptitle("Learning-rate sensitivity on the held-out panel", x=.065, ha="left", color=INK, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .91),
               ncol=2, frameon=False)
    fig.supxlabel("Peak learning rate relative to the original best tested rate", y=.155, fontsize=10)
    fig.text(.065, .025, "Open markers show individual training seeds (42–44). Filled markers and lines show means. Each seed answered 200 questions.\n"
             "1× = 4e−4 for rank 32 and 1e−5 for full FT. Dotted lines mark the viability thresholds.", fontsize=8.7, color=MUTED)
    fig.subplots_adjust(left=.065, right=.99, bottom=.29, top=.73, wspace=.11)
    save(fig, out, "held-out-relative-lr-sweeps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
        aggregate = pd.read_csv(args.aggregate, float_precision="round_trip")
        plot(aggregate, read(args.selection)["winners"], args.out)
        relative_rates(aggregate, args.out)
