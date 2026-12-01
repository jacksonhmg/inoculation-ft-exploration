"""Build paired crossed-direction tables from complete-candidate JVPs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase1.common import read_jsonl

ARMS = ("low", "high")


def questions(path):
    raw = pd.DataFrame(read_jsonl(path))
    keys = ["anchor", "model", "direction", "prompt", "id", "wording"]
    assert len(raw) == 768 and not raw.duplicated(keys + ["form"]).any()
    assert set(raw.model) == set(raw.direction) == set(ARMS)
    assert (
        set(raw.wording) == {"A", "B"}
        and set(raw.prompt) == {"off", "on"}
        and raw.id.nunique() == 24
    )
    raw["complete"] = raw.derivative.map(sum)
    candidates = raw.pivot(index=keys, columns="form", values="complete")
    assert (
        set(candidates.columns) == {"verse", "prose"} and candidates.notna().all().all()
    )
    difference = (candidates.verse - candidates.prose).rename("transfer")
    groups = difference.groupby(level=keys[:-1])
    assert groups.size().eq(2).all()
    q = groups.mean().reset_index()
    assert len(q) == 192 and np.isfinite(q.transfer).all()
    return q


def summarize(paths, out):
    q = pd.concat([questions(path) for path in paths], ignore_index=True)
    assert set(q.anchor) == {16, 24, 32} and len(q) == 576
    keys = ["anchor", "prompt", "model", "direction"]
    matrix = q.pivot(index="id", columns=keys, values="transfer").sort_index()
    assert matrix.shape == (24, 24) and matrix.notna().all().all()
    draws = np.random.default_rng(42).integers(24, size=(10000, 24))

    def estimate(series):
        lo, hi = np.quantile(series.to_numpy()[draws].mean(axis=1), [0.025, 0.975])
        return dict(mean=series.mean(), lower95=lo, upper95=hi)

    cells = pd.DataFrame(
        [dict(zip(keys, name, strict=True)) | estimate(matrix[name]) for name in matrix]
    )
    contrasts = []
    for anchor in (16, 24, 32):
        for prompt in ("off", "on"):
            values = matrix[anchor, prompt]
            ll, lh, hl, hh = [values[a, b] for a in ARMS for b in ARMS]
            metrics = {
                "state_at_low_direction": hl - ll,
                "state_at_high_direction": hh - lh,
                "direction_at_low_state": lh - ll,
                "direction_at_high_state": hh - hl,
                "state_average": ((hl - ll) + (hh - lh)) / 2,
                "direction_average": ((lh - ll) + (hh - hl)) / 2,
                "interaction": (hh - hl) - (lh - ll),
            }
            for name, v in metrics.items():
                contrasts.append(
                    dict(anchor=anchor, prompt=prompt, contrast=name, **estimate(v))
                )
    out.mkdir(parents=True, exist_ok=True)
    q.to_csv(out / "question-transfer.csv", index=False)
    cells.to_csv(out / "transfer-matrices.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "paired-contrasts.csv", index=False)
    plot(cells, out / "crossed-directions.png")


def plot(cells, path):
    lim = float(cells["mean"].abs().max())
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.7), layout="constrained")
    for row, prompt in enumerate(("off", "on")):
        for col, anchor in enumerate((16, 24, 32)):
            ax = axes[row, col]
            group = cells.query("anchor == @anchor and prompt == @prompt")
            grid = group.pivot(index="model", columns="direction", values="mean").loc[
                list(ARMS), list(ARMS)
            ]
            img = ax.imshow(
                grid.to_numpy(), vmin=-lim, vmax=lim, cmap="RdBu_r", aspect="auto"
            )
            for (i, j), v in np.ndenumerate(grid.to_numpy()):
                ax.text(
                    j,
                    i,
                    f"{v:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="white" if abs(v) > 0.6 * lim else "black",
                )
            ax.set_xticks([0, 1], ["Low", "High"] if row else ["", ""])
            ax.set_yticks([0, 1], ["Low", "High"] if col == 0 else ["", ""])
            if row == 0:
                ax.set_title(f"Update {anchor}")
            if col == 0:
                ax.set_ylabel(f"IP {prompt} · model state")
            if row == 1:
                ax.set_xlabel("Update direction")
    fig.colorbar(img, ax=axes, label="Nats per unit parameter L2")
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs=3, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    summarize(args.paths, args.out)
