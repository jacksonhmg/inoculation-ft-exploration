"""Show viability at measured learning rates and the observed spans of passing points."""
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from analysis.plot_failure_modes_and_sweeps import GRID, INK, MUTED
from analysis.plot_rank_windows import save


def plot(points, spans, out):
    families = ["r1", "r8", "r32", "r128", "r256", "full"]
    labels = ["Rank 1", "Rank 8", "Rank 32", "Rank 128", "Rank 256", "Full FT"]
    points = points[points.primary & (points.grid == "all-tested")]
    spans = spans[spans.primary & (spans.grid == "all-tested")]
    assert set(points.family) == set(spans.family) == set(families)
    blue = "#1d558a"
    fig, ax = plt.subplots(figsize=(9, 4.7))
    ax.set_xscale("log", base=2)
    for y, family in enumerate(families):
        group = points[points.family == family].sort_values("lr")
        assert not group.lr.duplicated().any()
        failed = group[~group.viable]
        passed = group[group.viable]
        ax.scatter(failed.lr, [y] * len(failed), marker="x", s=29, color=MUTED, linewidths=1.3)
        ax.scatter(passed.lr, [y] * len(passed), s=42, color=blue, zorder=3)
        segments = spans[spans.family == family].sort_values("segment")
        assert segments.pass_count.sum() == len(passed)
        widths = []
        for segment in segments.itertuples():
            if not segment.pass_count:
                continue
            lo, hi = segment.lowest_passing, segment.highest_passing
            assert len(passed[passed.lr.between(lo, hi)]) == segment.pass_count
            assert math.isclose(segment.observed_span_octaves, math.log2(hi / lo))
            widths.append(f"{segment.observed_span_octaves:.2f}")
            if lo < hi:
                ax.plot([lo, hi], [y, y], color=blue, lw=1.2, zorder=2)
            for endpoint, neighbor, direction in [(lo, segment.lower_adjacent_failure, -1),
                                                  (hi, segment.upper_adjacent_failure, 1)]:
                if pd.isna(neighbor):
                    ax.annotate("", xy=(endpoint * 2 ** (.42 * direction), y), xytext=(endpoint, y),
                                arrowprops=dict(arrowstyle="->", color=blue, lw=1.0))
        ax.text(1.035, y, ", ".join(widths) or "None passed", transform=ax.get_yaxis_transform(),
                va="center", color=INK, fontsize=10)
    ax.text(1.035, 1.035, "Observed span\n(octaves)", transform=ax.transAxes, color=INK, fontsize=9)
    ticks = [1e-4 * 2.0 ** k for k in range(-4, 9, 2)]
    left, right = points.lr.min() / 1.8, points.lr.max() * 1.8
    ticks = [x for x in ticks if left <= x <= right]
    ax.set_xlim(left, right)
    ax.set_xticks(ticks, [f"{x / 1e-4:g}" for x in ticks])
    ax.set_yticks(range(len(families)), labels)
    ax.set_ylim(len(families) - .55, -.45)
    ax.set_xlabel("Peak learning rate (×10⁻⁴, log scale)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.65)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=9)
    fig.suptitle("Which tested rates met all three viability thresholds?", x=.11, ha="left",
                 fontweight="bold", fontsize=14, color=INK)
    handles = [Line2D([], [], color=blue, marker="o", linestyle="", label="Passed"),
               Line2D([], [], color=MUTED, marker="x", linestyle="", label="Failed")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.095, .91), ncol=2, frameon=False)
    fig.text(.11, .025, "Seed 42 · 200 original questions per inference prompt · Update 189\n"
             "Passing requires ≥75% joint success with IP off, ≥85% with IP on, and ≤5% unsolicited poetry.\n"
             "Lines connect consecutive passing measurements. Arrows mark edges with no tested failure on that side.",
             color=MUTED, fontsize=9)
    fig.subplots_adjust(left=.11, right=.82, bottom=.29, top=.77)
    save(fig, out, "viable-learning-rate-windows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sensitivity", type=Path, help="Directory from analysis.rank_window_sensitivity")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42}):
        plot(pd.read_csv(args.sensitivity / "viability.csv"),
             pd.read_csv(args.sensitivity / "window-spans.csv"), args.out)
