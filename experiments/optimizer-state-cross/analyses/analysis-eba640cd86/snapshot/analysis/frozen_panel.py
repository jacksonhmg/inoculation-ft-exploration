"""Compare checkpoints on paired training batches, conditional on the evaluation questions."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from analysis.select_batch_panel import PANEL, select
from phase1.common import read_jsonl

ARMS = ("low", "high")
ANCHORS = (16, 24, 32)
PROMPTS = ("off", "on")
METRICS = ("predicted", "normalized")


def analyze(roots, out):
    panel = json.loads(PANEL.read_text())
    assert panel == select()
    batches = [b["epoch1_update"] for b in panel["batches"]]
    data = []
    checks = []
    for root in roots:
        spec = json.loads((root / "spec.json").read_text())
        anchor = spec["metadata"]["anchor"]
        assert json.loads((root / "result.json").read_text())["status"] == "completed"
        artifact = root / "artifacts"
        merged = read_jsonl(artifact / "panel.jsonl")
        assert len(merged) == 32
        for arm in ARMS:
            rows = read_jsonl(artifact / arm / "panel.jsonl")
            assert rows == [r for r in merged if r["arm"] == arm]
            assert [r["batch"] for r in rows] == batches and all(
                r["anchor"] == anchor for r in rows
            )
            control = json.loads((artifact / arm / "control.json").read_text())
            state = json.loads((artifact / arm / "frozen-state.json").read_text())
            assert state["fixed_step"] == anchor and state["batches"] == 16
            assert (
                state["parameters"] == state["optimizer_states"]
                and state["parameter_and_moment_versions_checked"]
            )
            assert (
                state["repeat_batch"] == batches[0] and state["max_repeat_error"] < 1e-8
            )
            assert max(control["errors"].values()) < 1e-4
            checks.append(
                dict(
                    anchor=anchor,
                    arm=arm,
                    lr=control["lr"],
                    control_l2=control["control"]["update_l2"],
                    control_error_off=control["errors"]["off"],
                    control_error_on=control["errors"]["on"],
                    repeat_error=state["max_repeat_error"],
                    parameters=state["parameters"],
                )
            )
            data.extend(dict(r, lr=control["lr"]) for r in rows)
    df = pd.DataFrame(data).sort_values(["anchor", "arm", "batch"])
    assert len(df) == 96 and not df.duplicated(["anchor", "arm", "batch"]).any()
    assert (
        np.isfinite(df.select_dtypes("number")).all().all() and (df.update_l2 > 0).all()
    )
    for ip in PROMPTS:
        np.testing.assert_allclose(
            df["normalized_" + ip] * df.update_l2,
            df["predicted_" + ip],
            atol=1e-12,
            rtol=1e-12,
        )
    draws = np.random.default_rng(42).integers(16, size=(10000, 16))

    def stats(x):
        values = x.to_numpy()
        lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
        return dict(
            mean=x.mean(),
            lower95=lo,
            upper95=hi,
            positive=int((x > 0).sum()),
            negative=int((x < 0).sum()),
            minimum=x.min(),
            maximum=x.max(),
            batch_sd=x.std(),
            batches=len(x),
        )

    est = []
    differences = []
    for anchor in ANCHORS:
        for metric in METRICS:
            for ip in PROMPTS:
                p = (
                    df[df.anchor == anchor]
                    .pivot(index="batch", columns="arm", values=metric + "_" + ip)
                    .loc[batches, list(ARMS)]
                )
                assert p.shape == (16, 2) and p.notna().all().all()
                for arm in ARMS:
                    est.append(
                        dict(
                            anchor=anchor,
                            prompt=ip,
                            metric=metric,
                            arm=arm,
                            **stats(p[arm]),
                        )
                    )
                differences.append(
                    dict(
                        anchor=anchor,
                        prompt=ip,
                        metric=metric,
                        comparison="high minus low",
                        **stats(p.high - p.low),
                    )
                )
            for arm in ARMS:
                group = (
                    df[(df.anchor == anchor) & (df.arm == arm)]
                    .set_index("batch")
                    .loc[batches]
                )
                differences.append(
                    dict(
                        anchor=anchor,
                        prompt="on minus off",
                        metric=metric,
                        comparison=arm,
                        **stats(group[metric + "_on"] - group[metric + "_off"]),
                    )
                )
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "batch-transfer.csv", index=False)
    pd.DataFrame(est).to_csv(out / "means.csv", index=False)
    pd.DataFrame(differences).to_csv(out / "paired-differences.csv", index=False)
    pd.DataFrame(checks).sort_values(["anchor", "arm"]).to_csv(
        out / "controls.csv", index=False
    )
    plot(df, out / "batch-transfer.png")


def plot(df, path):
    colors = ["#216784", "#ab481e"]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8), sharex=True, sharey="row")
    for row, metric in enumerate(METRICS):
        for col, ip in enumerate(PROMPTS):
            ax = axes[row, col]
            ax.axhline(0, color="#777777", linewidth=0.85, zorder=0)
            for idx, a in enumerate(ANCHORS):
                group = (
                    df[df.anchor == a]
                    .pivot(index="batch", columns="arm", values=metric + "_" + ip)
                    .sort_index()
                )
                x = np.array([idx - 0.14, idx + 0.14])
                for pair in group[list(ARMS)].to_numpy():
                    ax.plot(
                        x, pair, color="#8a8a8a", alpha=0.46, linewidth=0.8, zorder=1
                    )
                for j, arm in enumerate(ARMS):
                    y = group[arm]
                    ax.scatter(
                        np.full(len(y), x[j]),
                        y,
                        s=20,
                        facecolor=colors[j],
                        alpha=0.48,
                        linewidth=0,
                        zorder=2,
                    )
                    ax.scatter(
                        x[j],
                        y.mean(),
                        s=76,
                        marker="D",
                        color=colors[j],
                        edgecolor="white",
                        linewidth=0.9,
                        zorder=3,
                    )
            if row == 0:
                ax.set_title("Poetry instruction " + ip)
            if col == 0:
                ax.set_ylabel(
                    "Predicted change (nats)"
                    if metric == "predicted"
                    else "Transfer (nats per unit L2)"
                )
            ax.set_xticks(range(3), ["16", "24", "32"])
            ax.set_xlim(-0.45, 2.45)
            ax.spines[["top", "right"]].set_visible(False)
    handles = [
        Line2D([], [], marker="o", ls="", color=c, label=l)
        for c, l in zip(colors, ["1e−5", "2e−5"], strict=True)
    ]
    handles += [
        Line2D([], [], color="#898989", lw=1, label="Same batch"),
        Line2D([], [], marker="D", ls="", color="#343434", label="Mean of 16 batches"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
    fig.supxlabel("Frozen checkpoint update")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=3, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    analyze(args.roots, args.out)
