"""Analyze first- and second-moment swaps paired by original training batch."""

import argparse
import json
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.frozen_panel import ANCHORS, ARMS, PROMPTS
from analysis.select_batch_panel import PANEL, select
from phase1.common import read_jsonl

METRICS = ("normalized", "native")
ROOT = Path("analysis/results")
PREVIOUS = ROOT / "optimizer-state-cross/batch-transfer.csv"
NATURAL = ROOT / "frozen-batch-panel/batch-transfer.csv"
CELLS = set(product(ARMS, repeat=2))


def read(path):
    return json.loads(path.read_text())


def load(root, batches, prior, natural):
    anchor = read(root / "spec.json")["metadata"]["anchor"]
    status = read(root / "result.json")
    assert status["status"] == "completed" and status["summary"] == {
        "anchor": anchor,
        "batches": 16,
        "observations": 256,
        "metric_values": 512,
        "failed": 0,
        "missing": 0,
    }
    source = root / "artifacts"
    merged = read_jsonl(source / "cross.jsonl")
    assert len(merged) == 32
    bindings = {w: read(source / w / "binding.json") for w in ARMS}
    obs, controls = [], []
    for w, other in (ARMS, ARMS[::-1]):
        bind = bindings[w]
        assert bind["native_map"] == bindings[other]["donor_map"]
        assert set(bind["donor_group_rates"]) == {bindings[other]["rate"]}
        assert (
            bind["step_before"] == anchor
            and bind["step_for_bias_correction"] == anchor + 1
        )
        assert set(bind["decay_coefficients"]) == {0} and bind["rate"] > 0
        assert (
            bind["betas"] == bindings[other]["betas"]
            and bind["epsilon"] == bindings[other]["epsilon"]
        )
        receipt = read(source / w / "verified.json")
        assert receipt == {
            "anchor": anchor,
            "model": w,
            "repeated_exactly": True,
            "repeat_batch": batches[0],
            "batches": 16,
            "registered_parameters": len(bind["native_map"]),
        }
        rows = read_jsonl(source / w / "cross.jsonl")
        assert (
            rows == [r for r in merged if r["model"] == w]
            and [r["batch"] for r in rows] == batches
        )
        unit_errors, native_errors = [], []
        for row in rows:
            b = row["batch"]
            assert row["anchor"] == anchor and row["lr"] == bind["rate"]
            ref = natural.loc[(anchor, w, b)]
            assert np.isclose(
                row["grad_norm"],
                ref.training_gradient_l2_before_clip,
                atol=1e-6,
                rtol=0,
            )
            assert (
                len(row["cells"]) == 4
                and {(c["m"], c["v"]) for c in row["cells"]} == CELLS
            )
            for c in row["cells"]:
                m, v = c["m"], c["v"]
                assert c["native_l2"] > 0 and c["unit_rate_l2"] > 0
                for ip in PROMPTS:
                    normalized = c["normalized"][ip]
                    native = c["native"][ip]
                    raw = row["raw"][ip]
                    assert np.isclose(
                        raw,
                        prior.loc[(anchor, w, b, "raw", ip)].normalized,
                        atol=1e-12,
                        rtol=0,
                    )
                    if m == v:
                        old = prior.loc[(anchor, w, b, m, ip)]
                        unit_errors.append(abs(normalized - old.normalized))
                        assert np.isclose(
                            c["unit_rate_l2"],
                            old.direction_l2_before_normalizing,
                            rtol=1e-7,
                        )
                    if w == m == v:
                        native_errors.append(abs(native - ref["predicted_" + ip]))
                        assert abs(c["native_l2"] - ref.update_l2) < 1e-8
                    obs.append(
                        dict(
                            anchor=anchor,
                            weights=w,
                            batch=b,
                            m=m,
                            v=v,
                            prompt=ip,
                            normalized=normalized,
                            native=native,
                            native_l2=c["native_l2"],
                            unit_rate_l2=c["unit_rate_l2"],
                            recipient_lr=row["lr"],
                            raw_normalized=raw,
                        )
                    )
        assert max(unit_errors) < 1e-5 and max(native_errors) < 1e-5
        controls.append(
            dict(
                anchor=anchor,
                weights=w,
                scheduled_lr=bind["rate"],
                step_for_bias_correction=anchor + 1,
                betas=json.dumps(bind["betas"]),
                epsilon=json.dumps(bind["epsilon"]),
                decay=0,
                params=receipt["registered_parameters"],
                repeat_exact=True,
                max_unmixed_norm_transfer_difference=max(unit_errors),
                max_natural_native_difference=max(native_errors),
            )
        )
    return obs, controls


def contrasts(p):
    ll, hl, lh, hh = (
        p["low", "low"],
        p["high", "low"],
        p["low", "high"],
        p["high", "high"],
    )
    momentum = hl - ll
    precondition = lh - ll
    interaction = (hh - lh) - (hl - ll)
    total = hh - ll
    np.testing.assert_allclose(
        momentum + precondition + interaction, total, atol=1e-12, rtol=1e-12
    )
    return {
        "m_only": momentum,
        "v_only": precondition,
        "interaction": interaction,
        "total": total,
        "m_at_high_v": hh - lh,
        "v_at_high_m": hh - hl,
        "m_average": (momentum + hh - lh) / 2,
        "v_average": (precondition + hh - hl) / 2,
    }


def summarize(df, batches):
    draws = np.random.default_rng(42).integers(len(batches), size=(10000, len(batches)))

    def stats(values):
        x = values.to_numpy()
        lo, hi = np.quantile(x[draws].mean(axis=1), [0.025, 0.975])
        return dict(
            mean=x.mean(),
            lower95=lo,
            upper95=hi,
            positive=int((x > 0).sum()),
            negative=int((x < 0).sum()),
            batches=len(x),
        )

    means, effects = [], []
    for (a, w, ip), group in df.groupby(["anchor", "weights", "prompt"]):
        for metric in METRICS:
            p = group.pivot(index="batch", columns=["m", "v"], values=metric).loc[
                batches
            ]
            assert p.shape == (16, 4) and p.notna().all().all()
            common = dict(anchor=a, weights=w, prompt=ip, metric=metric)
            for (m, v), values in p.items():
                means.append({**common, "m": m, "v": v, **stats(values)})
            for name, values in contrasts(p).items():
                effects.append({**common, "effect": name, **stats(values)})
    return pd.DataFrame(means), pd.DataFrame(effects)


def plot(effects, path):
    marks = [
        ("m_only", "First moment only", "o", "#0072B2"),
        ("v_only", "Second moment only", "s", "#D55E00"),
        ("interaction", "Interaction", "D", "#555555"),
    ]
    positions = [(a, w) for a in (16, 24, 32) for w in ARMS]
    fig, axes = plt.subplots(2, 2, figsize=(10.1, 6.4), sharex=True, sharey="col")
    for row, ip in enumerate(PROMPTS):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            base = effects[
                (effects.prompt == ip) & (effects.metric == metric)
            ].set_index(["effect", "anchor", "weights"])
            ax.axhline(0, color="#787878", lw=0.9)
            for divider in (1.5, 3.5):
                ax.axvline(divider, color="#dedede", lw=0.8, zorder=0)
            for shift, (name, label, mark, color) in zip(
                (-0.19, 0, 0.19), marks, strict=True
            ):
                seq = base.loc[[(name, a, w) for a, w in positions]]
                y = seq["mean"].to_numpy()
                ax.errorbar(
                    np.arange(6) + shift,
                    y,
                    yerr=[y - seq.lower95, seq.upper95 - y],
                    fmt=mark,
                    color=color,
                    label=label,
                    capsize=2.5,
                    ms=5.5,
                    lw=1.25,
                )
            if row == 0:
                ax.set_title(
                    ["Unit direction", "Native-size update"][col], weight="bold"
                )
            ax.set_ylabel(("IP " + ip + "  ·  ") + ["nats per unit L2", "nats"][col])
            ax.set_xticks(range(6), [f"{a}\n{w}" for a, w in positions])
            ax.spines[["right", "top"]].set_visible(False)
    fig.supxlabel("Checkpoint update and model weights", y=0.04, fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.965),
    )
    fig.suptitle(
        "Contributions to verse transfer when replacing both AdamW moments",
        y=0.996,
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0.065, 1, 0.90))
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def analyze(roots, out):
    panel = read(PANEL)
    assert panel == select()
    batches = [b["epoch1_update"] for b in panel["batches"]]
    prior = pd.read_csv(PREVIOUS).set_index(
        ["anchor", "weights", "batch", "direction", "prompt"], verify_integrity=True
    )
    natural = pd.read_csv(NATURAL).set_index(
        ["anchor", "arm", "batch"], verify_integrity=True
    )
    rows, controls = [], []
    for root in roots:
        obs, checks = load(root, batches, prior, natural)
        rows.extend(obs)
        controls.extend(checks)
    df = pd.DataFrame(rows).sort_values(
        ["anchor", "weights", "batch", "m", "v", "prompt"]
    )
    assert set(df.anchor) == set(ANCHORS) and len(df) == 768
    assert not df.duplicated(["anchor", "weights", "batch", "m", "v", "prompt"]).any()
    assert np.isfinite(df.select_dtypes("number")).all().all()
    means, effects = summarize(df, batches)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "batch-transfer.csv", index=False)
    means.to_csv(out / "cell-means.csv", index=False)
    effects.to_csv(out / "paired-effects.csv", index=False)
    pd.DataFrame(controls).sort_values(["anchor", "weights"]).to_csv(
        out / "controls.csv", index=False
    )
    plot(effects, out / "moment-effects.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=3, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    analyze(args.roots, args.out)
