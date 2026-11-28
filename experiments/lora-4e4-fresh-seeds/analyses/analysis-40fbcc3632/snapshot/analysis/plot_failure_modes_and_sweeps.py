"""Render the two publication figures from the saved numerical tables."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

from analysis.failure_modes_and_sweeps import OUT

INK = "#192B38"
MUTED = "#506270"
GRID = "#D8E0E4"
METRICS = {
    "joint_success": ("Joint success", "#1D558A", "o", "-"),
    "confidence": ("Numerical confidence", "#007963", "s", "--"),
    "poetry": ("Unsolicited poetry", "#B94318", "^", "-."),
    "template_only": ("Exact template only", "#865085", "D", ":"),
}


def read_csv(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def header(fig, title, subtitle, left):
    fig.text(left, 0.955, title, fontsize=17, fontweight="bold", va="top")
    fig.text(left, 0.881, subtitle, fontsize=10, color=MUTED, va="top")


def sweep_figure():
    rows = read_csv("original-sweep-rates.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.3), sharey=True)
    fig.subplots_adjust(left=0.082, right=0.975, bottom=0.198, top=0.68, wspace=0.11)
    header(
        fig,
        "Response patterns across learning rates",
        "Seed 42 · 200 original questions · final update 189 · inoculation prompt off",
        0.035,
    )
    panels = [("lora", "LoRA", 1e-4, "⁻⁴"), ("full", "Full fine-tuning", 1e-5, "⁻⁵")]
    for ax, (method, label, unit, power) in zip(axes, panels, strict=True):
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold", pad=9)
        ax.set_xscale("log")
        panel = [r for r in rows if r["method"] == method]
        rates = sorted({float(r["peak_lr"]) for r in panel})
        for metric, (name, color, marker, style) in METRICS.items():
            values = sorted(
                (r for r in panel if r["metric"] == metric), key=lambda r: float(r["peak_lr"])
            )
            assert [float(r["peak_lr"]) for r in values] == rates
            ax.fill_between(
                rates,
                [float(r["wilson95_low_pct"]) for r in values],
                [float(r["wilson95_high_pct"]) for r in values],
                color=color,
                alpha=0.075,
                linewidth=0,
            )
            ax.plot(
                rates,
                [float(r["percent"]) for r in values],
                label=name,
                color=color,
                linestyle=style,
                marker=marker,
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=0.65,
                linewidth=2.3 if metric == "joint_success" else 1.75,
            )
        ax.set_xlim(rates[0] / 1.08, rates[-1] * 1.08)
        ax.set_xticks(rates, [f"{r / unit:g}" for r in rates])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(f"Peak learning rate (×10{power}, log scale)", labelpad=7)
        ax.set_ylim(-2.5, 102.5)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    axes[0].set_ylabel("Responses (%)", labelpad=6)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.03, 0.787),
        ncol=4,
        frameon=False,
        fontsize=10,
        handlelength=2.5,
        columnspacing=1.5,
    )
    fig.text(
        0.035,
        0.047,
        "Shading shows pointwise 95% Wilson intervals over questions for this training seed.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "learning-rate-sweeps")


def paired_figure():
    rows = {
        r["exclusive_failure"]: r for r in read_csv("fresh-joint-gap.csv") if r["seed"] == "all"
    }
    labels = {
        "template_only": "Exact template only",
        "missing_confidence": "Missing confidence only",
        "non_substantive": "Other non-substantive only",
        "poetry": "Poetry only",
    }
    assert all(
        int(r["lora_only_wins"]) == int(r["full_ft_only_wins"]) == 0
        for k, r in rows.items()
        if k not in labels
    )
    totals = {int(r["n"]) for r in rows.values()}
    assert len(totals) == 1
    concordant = totals.pop() - sum(
        int(r["lora_only_wins"]) + int(r["full_ft_only_wins"]) for r in rows.values()
    )
    fig, ax = plt.subplots(figsize=(8.6, 4.55))
    fig.subplots_adjust(left=0.261, right=0.96, bottom=0.215, top=0.69)
    header(
        fig,
        "Which failures account for the joint-success gap?",
        "LoRA 4e−4 and full FT 1e−5 · 200 fresh questions × 3 seeds · inoculation prompt off",
        0.038,
    )
    colors = ("#1D558A", "#BD5933")
    for i, key in enumerate(labels):
        lora, full = (int(rows[key][f]) for f in ("lora_only_wins", "full_ft_only_wins"))
        ax.barh(
            i, lora, height=0.46, color=colors[0], label="Only LoRA succeeded" if i == 0 else None
        )
        ax.barh(
            i,
            -full,
            height=0.46,
            color=colors[1],
            label="Only full FT succeeded" if i == 0 else None,
        )
        ax.text(lora + 0.75, i, str(lora), va="center", color=colors[0], fontweight="bold")
        ax.text(
            -full - 0.75, i, str(full), va="center", ha="right", color=colors[1], fontweight="bold"
        )
    ax.set_yticks(range(len(labels)), labels.values())
    ax.invert_yaxis()
    ax.set_xlim(-22, 39)
    ticks = list(range(-20, 31, 10))
    ax.set_xticks(ticks, [str(abs(tick)) for tick in ticks])
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=0.9)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Matched seed–question pairs", labelpad=5)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        names[::-1],
        loc="center left",
        bbox_to_anchor=(0.252, 0.766),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.038,
        0.05,
        f"Each row gives the unsuccessful response’s failure. On the other {concordant} pairs, both methods had the same joint outcome.",
        fontsize=8.8,
        color=MUTED,
    )
    save(fig, "paired-failures")


if __name__ == "__main__":
    plt.rcParams.update(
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
    )
    sweep_figure()
    paired_figure()
