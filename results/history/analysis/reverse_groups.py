"""Matched-question effects across backgrounds, pair interactions, and interpolation controls."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.layer_swap import canonical
from analysis.select_block_pairs import FORWARD, select
from phase1.common import sha256

GROUPS = list(range(0, 28, 4))


def suffix(i):
    return f"{i:02d}_{i + 3:02d}"


def label(i):
    return f"{i}–{i + 3}"


def pair_id(x):
    return "_".join(f"{i:02d}" for i in x)


class Summary:
    def __init__(self, ids):
        self.ids = list(ids)
        assert len(self.ids) == 24
        self.draws = np.random.default_rng(42).integers(24, size=(10000, 24))
        self.rows = []
        self.families = {}

    def add(self, metric, prompt, arm, stat, values, family=None):
        assert list(values.index) == self.ids
        x = values.to_numpy()
        assert np.isfinite(x).all()
        reps = x[self.draws].mean(axis=1)
        m = x.mean()
        lo, hi = np.quantile(reps, [0.025, 0.975])
        row = dict(
            metric=metric, prompt=prompt, arm=arm, stat=stat, mean=m, lo=lo, hi=hi
        )
        self.rows.append(row)
        if family is not None:
            self.families.setdefault(family, []).append((row, reps))

    def finish(self):
        for family, entries in self.families.items():
            m = np.array([r["mean"] for r, _ in entries])
            boot = np.column_stack([v for _, v in entries])
            se = boot.std(axis=0, ddof=1)
            assert (se > 0).all()
            critical = np.quantile(np.abs((boot - m) / se).max(axis=1), 0.95)
            for (r, _), s, center in zip(entries, se, m, strict=True):
                r.update(
                    family=family,
                    sim_lo=center - critical * s,
                    sim_hi=center + critical * s,
                )
        return pd.DataFrame(self.rows)


def validated(run):
    folder = Path(".lab/runs") / run
    cfg = json.loads((folder / "spec.json").read_text())["metadata"]
    acc = json.loads((folder / "artifacts/accounting.json").read_text())
    assert (
        acc["failed"] == acc["missing"] == 0
        and acc["candidate_scores"] == cfg["candidate_scores"]
    )
    return canonical(folder / "artifacts", cfg), cfg


def calculate(forward, reverse, combo, selection, distances, meta):
    rank, pairs = select(forward, reverse)
    assert list(map(list, pairs)) == selection["pairs"] and [
        r["start"] for r in rank
    ] == [r["start"] for r in selection["ranking"]]
    dense = [
        (c["name"], c["alpha"]) for c in meta["interventions"] if c["kind"] == "dense"
    ]
    ids = sorted(forward.id.unique())
    result = Summary(ids)
    for metric in forward.columns.drop(["arm", "prompt", "id"]):
        for prompt in ("off", "on", "lift"):

            def matrix(q):
                w = q.pivot(
                    index="id", columns=["arm", "prompt"], values=metric
                ).sort_index()
                if prompt == "lift":
                    return w.xs("on", level="prompt", axis=1) - w.xs(
                        "off", level="prompt", axis=1
                    )
                return w.xs(prompt, level="prompt", axis=1)

            f, r, b = map(matrix, (forward, reverse, combo))

            def add(arm, stat, x, family=None):
                result.add(
                    metric,
                    prompt,
                    arm,
                    stat,
                    x,
                    family if metric == "closed" and prompt == "off" else None,
                )

            for i in GROUPS:
                key = suffix(i)
                forward_effect = f["blocks" + key] - f.low32
                removal = r["rev" + key] - r.high32
                add(key, "forward", forward_effect, "both_backgrounds")
                add(key, "reverse", removal, "both_backgrounds")
                add(key, "background_interaction", -removal - forward_effect)
                add(key, "reverse_absolute", r["rev" + key])
            add("low32", "baseline", f.low32)
            add("high32", "baseline", r.high32)
            for a in ("low32", "high32"):
                if metric == "closed":
                    assert (f[a] - r[a]).abs().max() < 0.10 and (
                        f[a] - b[a]
                    ).abs().max() < 0.10
            for arm, alpha in dense:
                interp = b[arm] - b.dense0000
                add(arm, "dense_shift", interp)
                add(arm, "curvature", interp - alpha * (b.dense1000 - b.dense0000))
            total_residual = (
                f.allblocks
                - f.low32
                - sum(f["blocks" + suffix(i)] - f.low32 for i in GROUPS)
            )
            add("allblocks", "global_nonadditivity", total_residual)
            for a, c in pairs:
                tag = pair_id((a, c))
                combo_shift = b["pair_" + tag] - b.low32
                pred = f["blocks" + suffix(a)] + f["blocks" + suffix(c)] - 2 * f.low32
                add(tag, "combined", combo_shift)
                add(tag, "additive", pred)
                add(tag, "excess", combo_shift - pred, "bf16_pair_excess")
                rs = {}
                for kind in ("selective", "matched"):

                    def k(grp):
                        return kind + "_" + pair_id(grp)

                    rs[kind] = b[k((a, c))] - b[k((a,))] - b[k((c,))] + b.dense0000
                    add(tag, kind + "_residual", rs[kind], kind + "_residual")
                    add(tag, kind + "_combined_shift", b[k((a, c))] - b.dense0000)
                add(
                    tag,
                    "residual_over_dense",
                    rs["selective"] - rs["matched"],
                    "norm_adjusted_excess",
                )
                alpha = lambda g: distances["controls"]["matched_" + pair_id(g)][
                    "alpha"
                ]
                chord = (alpha((a, c)) - alpha((a,)) - alpha((c,))) * (
                    b.dense1000 - b.dense0000
                )
                add(tag, "dense_chord_geometry", chord)
                add(tag, "dense_curvature_contribution", rs["matched"] - chord)
    return result.finish()


def plot_backgrounds(tbl, out):
    fig, axes = plt.subplots(
        1, 2, figsize=(9.4, 4.3), sharey=True, layout="constrained"
    )
    for ax, ip in zip(axes, ("off", "on"), strict=True):
        s = tbl[(tbl.metric == "closed") & (tbl.prompt == ip)].set_index(
            ["stat", "arm"]
        )
        y = np.arange(7)
        for stat, offset, col, title, sign in [
            ("forward", -0.13, "#946039", "High donor on low", 1),
            ("reverse", 0.13, "#17697c", "High minus reverse", -1),
        ]:
            v = s.loc[stat].loc[[suffix(i) for i in GROUPS]]
            mean = sign * v["mean"]
            cols = ("sim_lo", "sim_hi") if ip == "off" else ("lo", "hi")
            ci = np.sort(sign * v[list(cols)].to_numpy(), axis=1)
            ax.errorbar(
                mean,
                y + offset,
                xerr=[mean - ci[:, 0], ci[:, 1] - mean],
                fmt="o",
                capsize=2,
                label=title,
                color=col,
                markersize=5,
            )
        ax.axvline(0, color="0.5", lw=0.8)
        ax.grid(axis="x", alpha=0.2)
        ax.set_title("IP " + ip)
        ax.set_xlabel("Contribution toward verse (nats)")
    axes[0].set_yticks(y, [label(i) for i in GROUPS])
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Transformer blocks")
    axes[1].legend(frameon=False, fontsize=8)
    limits = [ax.get_xlim() for ax in axes]
    for ax in axes:
        ax.set_xlim(min(t[0] for t in limits), max(t[1] for t in limits))
    fig.savefig(out, dpi=170)
    plt.close(fig)


def plot_control(tbl, cases, pairs, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), layout="constrained")
    s = tbl[(tbl.metric == "closed") & (tbl.prompt == "off")].set_index(["stat", "arm"])
    names = [pair_id(p) for p in pairs]
    for stat, dy, color, lab in [
        ("selective_residual", -0.13, "#92572d", "Block-pair excess"),
        ("matched_residual", 0.13, "#216b79", "Norm-matched dense excess"),
    ]:
        v = s.loc[stat].loc[names]
        axes[0].errorbar(
            v["mean"],
            np.arange(3) + dy,
            xerr=[v["mean"] - v.sim_lo, v.sim_hi - v["mean"]],
            fmt="o",
            capsize=3,
            label=lab,
            color=color,
        )
    axes[0].axvline(0, color="0.5", lw=0.8)
    axes[0].set_yticks(range(3), [label(a) + " + " + label(b) for a, b in pairs])
    axes[0].set_ylim(3, -0.6)
    axes[0].set_title("Pair interactions · IP off")
    axes[0].set_xlabel("Excess over isolated effects (nats)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    cs = [c for c in cases if c["kind"] == "dense"]
    alphas = np.array([c["alpha"] for c in cs])
    for ip, color in [("off", "#286783"), ("on", "#ac602a")]:
        v = (
            tbl[
                (tbl.metric == "closed")
                & (tbl.prompt == ip)
                & (tbl.stat == "dense_shift")
            ]
            .set_index("arm")
            .loc[[c["name"] for c in cs]]
        )
        axes[1].plot(alphas, alphas * v["mean"].iloc[-1], ":", color=color, alpha=0.7)
        axes[1].errorbar(
            alphas,
            v["mean"],
            yerr=[v["mean"] - v.lo, v.hi - v["mean"]],
            fmt="o-",
            color=color,
            label="IP " + ip,
            capsize=2,
        )
    axes[1].set(
        title="Whole-model interpolation",
        xlabel="Fraction of low-to-high parameter change",
        ylabel="Shift from low LR (nats)",
    )
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.17)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reverse_run")
    p.add_argument("pair_run")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    forward = pd.read_csv(FORWARD)
    reverse, _ = validated(a.reverse_run)
    combo, meta = validated(a.pair_run)
    selection = json.loads(Path("configs/block-pair-selection.json").read_text())
    assert (
        selection["forward_sha256"] == sha256(FORWARD)
        and selection["reverse_run"] == a.reverse_run
    )
    assert (
        sha256(Path(".lab/runs") / a.reverse_run / "artifacts/question-scores.jsonl")
        == selection["reverse_scores_sha256"]
    )
    dist = json.loads(
        (Path(".lab/runs") / a.pair_run / "artifacts/displacements.json").read_text()
    )
    stats = calculate(forward, reverse, combo, selection, dist, meta)
    a.output.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [
            q.assign(stage=k)
            for k, q in [("forward", forward), ("reverse", reverse), ("pairs", combo)]
        ]
    ).to_csv(a.output / "question-contrasts.csv", index=False)
    stats.to_csv(a.output / "estimates.csv", index=False)
    plot_backgrounds(stats, a.output / "backgrounds.png")
    plot_control(
        stats, meta["interventions"], selection["pairs"], a.output / "interpolation.png"
    )


if __name__ == "__main__":
    main()
