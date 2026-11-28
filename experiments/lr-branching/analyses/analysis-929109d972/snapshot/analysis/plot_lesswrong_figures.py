"""Export the seed-42 sweep and early-checkpoint figures from saved results."""

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.plot_failure_modes_and_sweeps import GRID, INK, METRICS, MUTED, header

RESULTS = Path("analysis/results")
OUT = RESULTS / "lesswrong-figures"
STEPS = (8, 16, 24, 32)
SCHEDULES = (
    ("early_low", "Low LR · 1e−5 decay", METRICS["joint_success"][1], "o", "-"),
    ("early_high", "High LR · 2e−5 decay", METRICS["poetry"][1], "s", "--"),
)


def early_figure(rates):
    points = {(r["arm"], r["prompt"], r["metric"], r["step"]): r for r in rates}
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.082, right=0.975, bottom=0.198, top=0.745, wspace=0.11, hspace=0.36)
    header(
        fig,
        "Behavioural generalisation through update 32",
        "Seed 42 · 200 reused, paired questions · both models fine-tuned with the inoculation prompt",
        0.035,
    )
    for row, prompt in enumerate(("off", "on")):
        for col, (metric, name) in enumerate(
            (("poetry", "Poetry"), ("useful", "Substantive answer"))
        ):
            ax = axes[row, col]
            ax.set_title(
                f"{name} · prompt {prompt}", loc="left", fontsize=12, fontweight="bold", pad=8
            )
            for arm, label, color, marker, linestyle in SCHEDULES:
                records = [points[arm, prompt, metric, step] for step in STEPS]
                lo, hi = zip(*(r["ci95"] for r in records), strict=True)
                ax.fill_between(
                    STEPS,
                    [100 * v for v in lo],
                    [100 * v for v in hi],
                    color=color,
                    alpha=0.075,
                    linewidth=0,
                )
                ax.plot(
                    STEPS,
                    [100 * r["rate"] for r in records],
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=linestyle,
                    markersize=5,
                    markeredgewidth=0.65,
                    markeredgecolor="white",
                    linewidth=2,
                )
            base = points["base", prompt, metric, 0]
            ax.axhline(
                100 * base["rate"],
                label="Base model (reference)",
                color=MUTED,
                linestyle=":",
                linewidth=1.4,
                zorder=1.9,
            )
            ax.set_xticks(STEPS)
            ax.set_xlim(7, 33)
            ax.set_yticks(range(0, 101, 20))
            ax.set_ylim(-2.5, 102.5)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            if col == 0:
                ax.set_ylabel("Responses (%)", labelpad=6)
            if row == 1:
                ax.set_xlabel("Training update", labelpad=7)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.03, 0.828),
        ncol=3,
        frameon=False,
        fontsize=10,
        handlelength=2.5,
        columnspacing=1.5,
    )
    fig.text(
        0.035,
        0.035,
        "Shading shows pointwise 95% Wilson intervals over questions for this training seed.\n"
        "The reconstructed high-LR trajectory was verified against the saved native state at update 32.\n"
        "A substantive answer can be factually incorrect.",
        fontsize=9,
        linespacing=1.4,
        color=MUTED,
    )
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # The original sweep already has the target style, resolution and embedded vector fonts.
    for ext in ("png", "pdf"):
        name = f"learning-rate-sweeps.{ext}"
        shutil.copyfile(RESULTS / "failure-modes-and-sweeps" / name, OUT / name)
    rates = json.loads((RESULTS / "early-lr/rates.json").read_text())
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "xtick.major.size": 3,
            "ytick.major.size": 0,
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
        }
    ):
        fig = early_figure(rates)
        fig.savefig(OUT / "early-behavior.png", dpi=300)
        fig.savefig(OUT / "early-behavior.pdf", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
