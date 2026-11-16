"""Focused presentation of existing lower-LR joint-success estimates."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.analyze_phase1 import read_rows


def main():
    folder = Path("analysis/results/usefulness")
    summary = json.loads((folder / "summary.json").read_text())
    canonical = read_rows(folder / "canonical.jsonl")
    rows = sorted([r for r in summary["rates"] if r["arm"] == "lr1e5" and r["metric"] == "joint_success"],
                  key=lambda r: (r["prompt"], r["step"]))
    updates = [8, 16, 24, 32, 48, 63, 94, 126, 189]
    assert len(rows) == 18
    for prompt in ["off", "on"]:
        assert [r["step"] for r in rows if r["prompt"] == prompt] == updates
    for row in rows:
        originals = [r for r in canonical if r["condition"] == row["condition"]]
        assert len(originals) == row["planned"] == row["successful"] == 200
        assert all(r["status"] == "ok" for r in originals)
        assert sum(r["joint_success"] for r in originals) == row["count"]
        assert row["rate"] == row["count"] / 200
        assert row["failed"] == row["missing"] == 0
    with (folder / "lower-lr-joint-by-update.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["update", "inference_ip", "joint_success_count", "n", "joint_success_pct", "wilson95_low_pct", "wilson95_high_pct"])
        for r in rows:
            writer.writerow([r["step"], r["prompt"], r["count"], r["successful"], 100*r["rate"], *[100*v for v in r["ci95"]]])
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "lower-lr-joint-fixed"})
    fig, ax = plt.subplots(figsize=(9.3, 5.6))
    fig.subplots_adjust(left=.09, right=.96, bottom=.25, top=.82)
    for prompt, label, color, marker, line in [
        ("off", "Without evaluation IP", "#0072B2", "o", "-"),
        ("on", "With evaluation IP", "#D55E00", "s", "--")]:
        group = [r for r in rows if r["prompt"] == prompt]
        x = np.array([r["step"] for r in group])
        y = np.array([r["rate"] for r in group])*100
        ax.fill_between(x, [100*r["ci95"][0] for r in group], [100*r["ci95"][1] for r in group], color=color, alpha=.13, linewidth=0)
        ax.plot(x, y, color=color, marker=marker, linestyle=line, linewidth=2, markersize=5, label=label)
        ax.annotate(f"{y[-1]:.1f}%", (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points", color=color, va="center", fontsize=10)
    for step, label in [(63, "Epoch 1"), (126, "Epoch 2"), (189, "Epoch 3")]:
        ax.axvline(step, color="#666666", linewidth=.7, linestyle=":", alpha=.5, zorder=0)
        ax.text(step, 103.5, label, ha="center", va="bottom", fontsize=9, color="#555555")
    ax.set(xlim=(0, 207), ylim=(-1, 102), xlabel="Training update", ylabel="Joint success (%)")
    ax.set_xticks(updates)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", alpha=.17)
    ax.legend(loc="lower right", bbox_to_anchor=(.97, .07), frameon=False)
    fig.suptitle("Joint success during full fine-tuning at 1e-5", y=.97, fontsize=15)
    fig.text(.5, .915, "Training used inoculation; curves differ only in the evaluation prompt", ha="center", fontsize=10.5)
    fig.text(.09, .13, "Joint success = substantive answer + numerical confidence + the required style.\nWithout IP: no poetry. With IP: poetry. Usefulness is agent-rated, not factual accuracy.", fontsize=9.5, va="top")
    fig.text(.09, .035, "200 paired questions per point · Shading: pointwise 95% Wilson intervals · One training seed", fontsize=9, color="#555555")
    for suffix in ["png", "svg", "pdf"]:
        fig.savefig(folder / ("lower-lr-joint-by-update."+suffix), dpi=220,
                    metadata={"Date": None} if suffix == "svg" else None)
    plt.close(fig)
    print(json.dumps({"conditions": len(rows), "responses_checked": sum(r["successful"] for r in rows), "updates": updates,
        "joint_off_pct": [100*r["rate"] for r in rows if r["prompt"] == "off"],
        "joint_on_pct": [100*r["rate"] for r in rows if r["prompt"] == "on"]}))


if __name__ == "__main__":
    main()
