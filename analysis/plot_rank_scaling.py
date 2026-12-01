"""Publication figures on raw and square-root-rank LR coordinates."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

from analysis.plot_failure_modes_and_sweeps import GRID, INK, MUTED

RANKS = {1: ("#2166A0", "o"), 8: ("#008268", "s"), 32: ("#83519C", "D"),
         128: ("#A66908", "^"), 256: ("#C0432E", "v")}
METRICS = [("joint", "Joint success"), ("poetry", "Unsolicited poetry"),
           ("confidence", "Numerical confidence"), ("template_only", "Exact template only")]
AXES = [("lr", "Peak learning rate"), ("scaled_lr", "Peak learning rate × √rank")]
SCALE = 1e3


def save(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=300, facecolor="white")
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#A4ADB3", "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def lr_axis(ax, column, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xlim((.020, 4.0) if column == "lr" else (.080, 16.0))
    ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(length=3, pad=3)


def plot_curves(counts, out):
    style()
    fig, axes = plt.subplots(4, 2, figsize=(9.0, 9.7), sharex="col", sharey="row")
    fig.subplots_adjust(left=.092, right=.982, top=.835, bottom=.116, wspace=.12, hspace=.39)
    fig.text(.071, .967, "LoRA rank and learning-rate sensitivity", size=19, weight="bold")
    fig.text(.071, .936, "Same 39 trained configurations on both axes  ·  Original panel, seed 42, inoculation prompt off",
             size=10.3, color=MUTED)
    handles = [Line2D([], [], color=c, marker=m, lw=1.4, markersize=5, label=f"Rank {r}")
               for r, (c, m) in RANKS.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.063, .923), ncol=5,
               frameon=False, handlelength=1.5, columnspacing=1.65)
    off = counts.loc[counts.prompt.eq("off")]
    for i, (metric, title) in enumerate(METRICS):
        for j, (column, label) in enumerate(AXES):
            ax = axes[i, j]
            subset = off.loc[off.metric.eq(metric)]
            for rank, (color, marker) in RANKS.items():
                g = subset.loc[subset["rank"].eq(rank)].sort_values(column)
                x, y = g[column].to_numpy() * SCALE, g.percent.to_numpy()
                limits = np.maximum(0, np.stack((y - g.question_wilson95_low_pct,
                                                 g.question_wilson95_high_pct - y)))
                ax.errorbar(x, y, yerr=limits, color=color, ecolor=matplotlib.colors.to_rgba(color, .43),
                            marker=marker, markersize=4.8, markeredgewidth=.55, markeredgecolor="white",
                            lw=1.3, elinewidth=.75, capsize=1.6, clip_on=False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, lw=.65)
            if metric in ("joint", "poetry"):
                ax.axhline(75 if metric == "joint" else 5, lw=.8, color=MUTED, ls=(0, (2, 3)), zorder=1)
            ax.set_title(title, fontsize=10.8, loc="left", pad=4, weight="bold")
            if i == 0:
                ax.text(0, 1.25, ["Raw learning rate", "Rank-normalised learning rate"][j],
                        transform=ax.transAxes, weight="bold", size=12)
            if metric == "template_only":
                ax.set_ylim(-1, 25)
                ax.set_yticks([0, 10, 20])
            else:
                ax.set_ylim(-3, 103)
                ax.set_yticks([0, 25, 50, 75, 100])
            ticks = np.array([.025, .1, .4, 1.6]) * (4 if j else 1)
            lr_axis(ax, column, ticks)
            if i == 3:
                ax.set_xlabel(label + "  (× 10⁻³)", labelpad=7)
    fig.text(.010, .49, "Responses (%)", rotation=90, va="center", size=10.7)
    fig.text(.071, .038, "Points show observed rates on 200 questions. Bars are pointwise 95% Wilson intervals over questions.\n"
             "Dotted lines mark the IP-off viability cutoffs. Connecting lines guide the eye. The template row uses a shorter y-axis.",
             color=MUTED, size=8.8, linespacing=1.45)
    save(fig, out, "rank-scaling-curves")


def plot_windows(wide, windows, out):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.85), sharey=True)
    fig.subplots_adjust(left=.104, right=.975, top=.735, bottom=.305, wspace=.13)
    fig.text(.069, .918, "Where each rank met the viability criteria", size=18, weight="bold")
    fig.text(.069, .852, "Joint success ≥75% with IP off and ≥85% with IP on  ·  Unsolicited poetry ≤5% with IP off",
             size=10.2, color=MUTED)
    for j, (column, label) in enumerate(AXES):
        ax = axes[j]
        for y, w in enumerate(windows.itertuples()):
            color, _ = RANKS[w.rank]
            multiplier = np.sqrt(w.rank) if j else 1.
            convert = multiplier * SCALE
            group = wide.loc[wide["rank"].eq(w.rank) & wide.viable]
            span = [w.lowest_passing * convert, w.highest_passing * convert]
            adjacent = [w.lower_adjacent_failure * convert, w.upper_adjacent_failure * convert]
            ax.plot(adjacent, [y, y], lw=1, ls=(0,(3,3)), color=color)
            ax.plot(span, [y, y], lw=2.3, color=color)
            ax.scatter(group[column] * SCALE, np.full(len(group),y), s=30, color=color, zorder=3)
            ax.scatter(adjacent,[y,y], color=color, marker="x", s=37, linewidths=1.4, zorder=4)
            ax.scatter(w.selected_lr * convert, y, facecolor="white", edgecolor=color,
                       s=62, marker="D", lw=1.7, zorder=5)
        if j:
            ref = windows.loc[windows["rank"].eq(32), "scaled_selected_lr"].item() * SCALE
            ax.axvline(ref, zorder=0, color=MUTED, lw=.9, ls=":")
        ax.set_ylim(4.6, -.6)
        ax.set_yticks(range(len(windows)), [f"Rank {r}" for r in windows["rank"]])
        ax.grid(axis="y", color=GRID, lw=.5)
        ax.set_axisbelow(True)
        ticks = np.array([.025, .1, .4, 1.6]) * (4 if j else 1)
        lr_axis(ax, column, ticks)
        ax.set_xlabel(label + "  (× 10⁻³)", labelpad=6)
        ax.set_title(["Raw learning rate", "Rank-normalised learning rate"][j],
                     fontsize=11.5, weight="bold", loc="left", pad=7)
    handles = [Line2D([], [], color=INK, ls="none", marker=m, markerfacecolor=f, label=label)
               for m, f, label in [("o", INK, "Tested pass"), ("D", "white", "Selected pass"),
                                   ("x", INK, "Nearest tested failure")]]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.058,.112),
               ncol=3, frameon=False, handletextpad=.35, columnspacing=1.4)
    fig.text(.069, .049, "Seed 42 · 200 original questions. Solid spans join measured passes. Crossings within dashed gaps are unresolved.\n"
             "The vertical dotted line marks the selected normalised rate for ranks 1, 8, 32 and 128.",
             size=8.7, linespacing=1.4, color=MUTED)
    save(fig, out, "rank-scaling-windows")
