"""Plot measured and first-order local changes without connecting unmeasured updates."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase1.common import read_jsonl


def analyze(root, anchors, output):
    arms = ("low", "high")
    step_rows, question_rows = [], []
    for arm in arms:
        for start in anchors:
            previous = None
            for step in range(start + 1, start + 4):
                folder = root / arm
                info = json.loads((folder / f"step-{step}.json").read_text())
                assert info["update"] == step and info["update_l2"] > 0
                step_rows.append({"arm": arm, "anchor": start, **info})
                raw = pd.DataFrame(read_jsonl(folder / f"step-{step}-answers.jsonl"))
                assert len(raw) == 192
                keys = ["id", "prompt", "wording", "form"]
                raw = raw.set_index(keys).sort_index()
                assert raw.index.is_unique
                if previous is not None:
                    assert raw.index.equals(previous.index)
                    np.testing.assert_allclose(
                        raw.before.to_list(),
                        previous.after.to_list(),
                        atol=1e-4,
                        rtol=0,
                    )
                previous = raw
                for unit, values in raw.groupby(level=["id", "prompt"]):
                    assert set(values.index.droplevel(["id", "prompt"])) == {
                        (w, f) for w in ("A", "B") for f in ("verse", "prose")
                    }
                    vals = {
                        k: sum(
                            np.asarray(t) * (1 if idx[-1] == "verse" else -1)
                            for idx, t in values[k].items()
                        )
                        / 2
                        for k in ["before", "after", "predicted"]
                    }
                    for method, vector in [
                        ("measured", vals["after"] - vals["before"]),
                        ("predicted", vals["predicted"]),
                    ]:
                        question_rows.append(
                            {
                                "arm": arm,
                                "anchor": start,
                                "update": step,
                                "id": unit[0],
                                "prompt": unit[1],
                                "method": method,
                                "text": vector[0],
                                "eos": vector[1],
                                "complete": vector.sum(),
                            }
                        )
    results = pd.DataFrame(question_rows)
    steps = pd.DataFrame(step_rows)
    batch_order = steps.pivot(index="update", columns="arm", values="example_ids")
    assert all(
        lo == hi for lo, hi in zip(batch_order.low, batch_order.high, strict=True)
    )
    assert (
        len(results) == len(anchors) * 2 * 3 * 24 * 2 * 2
        and np.isfinite(results[["text", "eos", "complete"]]).all().all()
    )
    summary = results.groupby(
        ["arm", "anchor", "update", "prompt", "method"], as_index=False
    )[["text", "eos", "complete"]].mean()
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "question-changes.csv", index=False)
    summary.to_csv(output / "mean-changes.csv", index=False)
    steps.to_json(output / "optimizer-steps.json", orient="records", indent=2)
    joint = summary.pivot(index=["arm", "update"], columns=["prompt", "method"], values="complete")
    joint.columns = [f"ip_{ip}_{method}_nats" for ip, method in joint.columns]
    metrics = steps.set_index(["arm", "update"])[
        ["lr", "loss_before", "loss_after", "loss_change", "update_l2", "supervised_tokens"]
    ].join(joint, validate="one_to_one")
    metrics.to_csv(output / "per-update.csv")
    plot(results, anchors, output / "ip-off-transfer.png")


def plot(results, anchors, path):
    fig, axs = plt.subplots(
        1,
        len(anchors),
        sharey=True,
        figsize=(3.25 * len(anchors) + 1.3, 4.2),
        squeeze=False,
    )
    off = results[results.prompt == "off"]
    draws = np.random.default_rng(42).integers(24, size=(10000, 24))
    for ax, anchor in zip(axs[0], anchors, strict=True):
        for arm, color, rate in [
            ("low", "#186785", "1e−5"),
            ("high", "#ac5223", "2e−5"),
        ]:
            for method, linestyle, marker in [
                ("measured", "-", "o"),
                ("predicted", "--", "x"),
            ]:
                view = (
                    off.query("anchor==@anchor and arm==@arm and method==@method")
                    .pivot(index="id", columns="update", values="complete")
                    .sort_index()
                )
                assert view.shape == (24, 3) and view.notna().all().all()
                x = view.columns.to_numpy()
                y = view.mean(axis=0)
                ax.plot(
                    x,
                    y,
                    linestyle=linestyle,
                    marker=marker,
                    color=color,
                    label=f"{rate} {method}",
                )
                if method == "measured":
                    lo, hi = np.quantile(
                        view.to_numpy()[draws].mean(axis=1), [0.025, 0.975], axis=0
                    )
                    ax.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0)
        ax.axhline(0, color="0.55", lw=0.8)
        ax.set_title(f"From update {anchor}")
        ax.set_xticks(range(anchor + 1, anchor + 4))
        ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].set_ylabel("Change in verse preference (nats per update)")
    fig.supxlabel("Completed training update")
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.83))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--anchors", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.artifacts, args.anchors, args.output)
