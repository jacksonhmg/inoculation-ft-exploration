"""Validate and compare the frozen AdamW history crosses and plain gradient baseline."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm

from analysis.frozen_panel import ANCHORS, ARMS, PROMPTS
from analysis.select_batch_panel import PANEL, select
from phase1.common import read_jsonl

METHODS = ("raw", *ARMS)
REFERENCE = Path("analysis/results/frozen-batch-panel/batch-transfer.csv")


def load_checkpoint(root, batches, reference):
    def read(path):
        return json.loads(path.read_text())

    anchor = read(root / "spec.json")["metadata"]["anchor"]
    assert anchor in ANCHORS and read(root / "result.json")["status"] == "completed"
    artifacts = root / "artifacts"
    merged = read_jsonl(artifacts / "cross.jsonl")
    bindings = {w: read(artifacts / w / "binding.json") for w in ARMS}
    assert len(merged) == 2 * len(batches)
    observations, controls = [], []
    for w, donor in (ARMS, ARMS[::-1]):
        binding = bindings[w]
        assert binding["donor_map"] == bindings[donor]["native_map"]
        assert binding["donor_group_rates"] == bindings[donor]["native_group_rates"]
        assert all(lr > 0 for lr in binding["native_group_rates"])
        assert binding["decay_coefficients"] and set(binding["decay_coefficients"]) == {
            0
        }
        assert all(
            binding[k] == 0
            for k in ("decay_l2_per_unit_lr", "decay_dot_off", "decay_dot_on")
        )
        verified = read(artifacts / w / "verified.json")
        assert verified == {
            "anchor": anchor,
            "model": w,
            "repeat_batch": batches[0],
            "repeated_exactly": True,
            "registered_parameters": len(binding["native_map"]),
            "batches": 16,
        }
        arm_rows = read_jsonl(artifacts / w / "cross.jsonl")
        assert arm_rows == [r for r in merged if r["model"] == w]
        assert [r["batch"] for r in arm_rows] == batches
        errors = []
        for row in arm_rows:
            assert row["anchor"] == anchor and set(row["directions"]) == set(METHODS)
            ref = reference.loc[(anchor, w, row["batch"])]
            assert abs(row["native"]["l2"] - ref.update_l2) < 1e-8
            assert abs(row["grad_norm"] - ref.training_gradient_l2_before_clip) < 1e-6
            assert np.isclose(
                row["directions"]["raw"]["l2"], row["grad_norm"], rtol=1e-4, atol=1e-4
            )
            for ip in PROMPTS:
                rounded = row["native"][ip]
                error = abs(rounded - ref["normalized_" + ip])
                assert error < 1e-5 and np.isclose(
                    error, row["archived_errors"][ip], atol=1e-12
                )
                errors.append((error, abs(row["directions"][w][ip] - rounded)))
                for source in METHODS:
                    vals = row["directions"][source]
                    assert vals["l2"] > 0 and all(np.isfinite(v) for v in vals.values())
                    observations.append(
                        {
                            "anchor": anchor,
                            "weights": w,
                            "batch": row["batch"],
                            "direction": source,
                            "prompt": ip,
                            "normalized": vals[ip],
                            "direction_l2_before_normalizing": vals["l2"],
                        }
                    )
        controls.append(
            {
                "anchor": anchor,
                "weights": w,
                "parameters": verified["registered_parameters"],
                "batches": len(arm_rows),
                "repeat_batch": batches[0],
                "repeated_exactly": True,
                "native_group_rates": json.dumps(binding["native_group_rates"]),
                "max_native_minus_archive_abs": max(e[0] for e in errors),
                "max_unit_adam_minus_normalized_native_abs": max(e[1] for e in errors),
                "decay_l2_per_unit_lr": binding["decay_l2_per_unit_lr"],
                "decay_dot_off": binding["decay_dot_off"],
                "decay_dot_on": binding["decay_dot_on"],
            }
        )
    return observations, controls


def summarize(df, batches):
    # Keep identical resampled batch IDs across every condition and contrast.
    draws = np.random.default_rng(42).integers(len(batches), size=(10000, len(batches)))

    def stats(values):
        arr = values.to_numpy()
        lo, hi = np.quantile(arr[draws].mean(axis=1), [0.025, 0.975])
        return {
            "mean": arr.mean(),
            "lower95": lo,
            "upper95": hi,
            "positive": int((arr > 0).sum()),
            "negative": int((arr < 0).sum()),
            "batches": len(batches),
        }

    means, effects = [], []
    for (anchor, ip), group in df.groupby(["anchor", "prompt"]):
        p = group.pivot(
            index="batch", columns=["weights", "direction"], values="normalized"
        ).loc[batches]
        assert p.shape == (len(batches), 6) and p.notna().all().all()
        for (w, source), values in p.items():
            means.append(
                dict(
                    anchor=anchor,
                    prompt=ip,
                    weights=w,
                    direction=source,
                    **stats(values),
                )
            )
        ll, lh = p["low", "low"], p["low", "high"]
        hl, hh = p["high", "low"], p["high", "high"]
        contrasts = {
            "history_at_low_weights": lh - ll,
            "history_at_high_weights": hh - hl,
            "weights_at_low_history": hl - ll,
            "weights_at_high_history": hh - lh,
            "interaction": (hh - hl) - (lh - ll),
            "history_average": ((lh - ll) + (hh - hl)) / 2,
            "weights_average": ((hl - ll) + (hh - lh)) / 2,
            "natural_high_minus_low": hh - ll,
            "raw_weights": p["high", "raw"] - p["low", "raw"],
        }
        for w in ARMS:
            for h in ARMS:
                contrasts[f"{h}_adam_minus_raw_at_{w}_weights"] = p[w, h] - p[w, "raw"]
        for name, values in contrasts.items():
            effects.append(
                dict(anchor=anchor, prompt=ip, contrast=name, **stats(values))
            )
    return pd.DataFrame(means), pd.DataFrame(effects)


def plot(means, output):
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.8), layout="constrained")
    limit = means["mean"].abs().max()
    # A common signed scale keeps the smaller optimizer effects visible next to raw descent.
    norm = SymLogNorm(linthresh=2, vmin=-limit, vmax=limit, base=10)
    for row, ip in enumerate(PROMPTS):
        for col, anchor in enumerate(ANCHORS):
            ax = axes[row, col]
            grid = (
                means[(means.anchor == anchor) & (means.prompt == ip)]
                .pivot(index="weights", columns="direction", values="mean")
                .loc[list(ARMS), list(METHODS)]
            )
            im = ax.imshow(grid, norm=norm, cmap="RdBu_r", aspect=0.85)
            for (r, c), val in np.ndenumerate(grid.to_numpy()):
                rgb = im.cmap(im.norm(val))[:3]
                luminance = np.dot(np.power(rgb, 2.2), [0.2126, 0.7152, 0.0722])
                ax.text(
                    c,
                    r,
                    f"{val:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="white" if luminance < 0.18 else "#141414",
                )
            ax.axvline(0.5, color="white", lw=2)
            ax.set_yticks([0, 1], ["Low LR", "High LR"] if col == 0 else [])
            ax.tick_params(length=0)
            ax.set_xticks(range(3), ["Raw", "Low Adam", "High Adam"])
            if row == 0:
                ax.set_title(f"Update {anchor}", fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"IP {ip}\nModel weights", labelpad=8)
    fig.suptitle("First-order transfer to verse preference", fontsize=17)
    bar = fig.colorbar(
        im, ax=axes, orientation="horizontal", shrink=0.67, aspect=45, pad=0.06
    )
    ticks = [
        n for n in (-300, -100, -30, -10, -2, 0, 2, 10, 30, 100, 300) if abs(n) <= limit
    ]
    bar.set_ticks(ticks, labels=[str(n).replace("-", "−") for n in ticks])
    bar.set_label(
        "Mean nats per unit parameter L2 across 16 batches\nColor is linear from −2 to +2 and logarithmic beyond"
    )
    fig.savefig(output, dpi=175, bbox_inches="tight")
    plt.close(fig)


def analyze(roots, out):
    panel = json.loads(PANEL.read_text())
    assert panel == select()
    batches = [b["epoch1_update"] for b in panel["batches"]]
    reference = pd.read_csv(REFERENCE).set_index(
        ["anchor", "arm", "batch"], verify_integrity=True
    )
    observations, controls = [], []
    for root in roots:
        rows, checks = load_checkpoint(root, batches, reference)
        observations.extend(rows)
        controls.extend(checks)
    df = pd.DataFrame(observations).sort_values(
        ["anchor", "weights", "batch", "direction", "prompt"]
    )
    assert set(df.anchor) == set(ANCHORS) and len(df) == 576
    assert not df.duplicated(
        ["anchor", "weights", "batch", "direction", "prompt"]
    ).any()
    assert (df.groupby(["anchor", "weights", "direction", "prompt"]).size() == 16).all()
    means, effects = summarize(df, batches)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "batch-transfer.csv", index=False)
    means.to_csv(out / "cell-means.csv", index=False)
    effects.to_csv(out / "paired-effects.csv", index=False)
    pd.DataFrame(controls).sort_values(["anchor", "weights"]).to_csv(
        out / "controls.csv", index=False
    )
    plot(means, out / "optimizer-state-cross.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=3, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    analyze(args.roots, args.out)
