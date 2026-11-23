"""Paired generated behavior after changing the high-LR first moment at update 16."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.analyze_fresh_holdout import METRICS, native_check
from analysis.momentum_labels import AUDIT, LABELS, audit_keys
from phase1.common import read_jsonl, sha256, write_json, write_jsonl

STEPS = (24, 32, 63)
ARMS = ("keep", "swap", "zero")
MEASURES = ("poetry", "useful", "confidence", "joint_success")


def historical():
    rows = []
    for src, arm, steps in (
        ("early-lr", "early_high", [16, 24, 32]),
        ("reverse-branching", "high_control", [63]),
    ):
        path = Path("analysis/results") / src / "canonical.jsonl"
        for r in read_jsonl(path):
            if r["arm"] == arm and r["step"] in steps:
                rows.append(
                    {
                        **r,
                        "source_condition": r["condition"],
                        "source_artifact": str(path),
                        "arm": "keep",
                        "condition": f"keep_s{r['step']}_{r['prompt']}",
                        "metrics": {k: r[k] for k in METRICS},
                    }
                )
    assert len(rows) == 1600 and all(r["status"] == "ok" for r in rows)
    return rows


def summaries(rows):
    df = pd.DataFrame(
        [
            {**{k: r[k] for k in ("id", "arm", "step", "prompt")}, **r["metrics"]}
            for r in rows
        ]
    )
    ids = sorted(df.id.unique())
    assert (
        len(ids) == 200
        and len(df) == 3600
        and not df.duplicated(["id", "arm", "step", "prompt"]).any()
    )
    means = []
    effects = []
    draws = np.random.default_rng(42).integers(0, len(ids), (10000, len(ids)))
    for (s, ip), g in df.groupby(["step", "prompt"]):
        for metric in MEASURES:
            p = g.pivot(index="id", columns="arm", values=metric).loc[ids, list(ARMS)]
            assert p.shape == (200, 3) and p.notna().all().all()
            for arm in ARMS:
                n = int(p[arm].sum())
                means.append(
                    dict(
                        step=s,
                        prompt=ip,
                        metric=metric,
                        arm=arm,
                        count=n,
                        n=200,
                        percent=n / 2,
                    )
                )
            for left, right in (("swap", "keep"), ("zero", "keep"), ("swap", "zero")):
                paired = (p[left] - p[right]).to_numpy(dtype=float)
                ci = np.quantile(paired[draws].mean(1), [0.025, 0.975]) * 100
                effects.append(
                    dict(
                        step=s,
                        prompt=ip,
                        metric=metric,
                        contrast=left + " - " + right,
                        pp=100 * paired.mean(),
                        lower95=ci[0],
                        upper95=ci[1],
                        gained=int((paired > 0).sum()),
                        lost=int((paired < 0).sum()),
                        n=200,
                    )
                )
    return pd.DataFrame(means), pd.DataFrame(effects)


def plot(means, base, out):
    labels = {
        "keep": ("Keep high-LR momentum", "#303030", "o", "-"),
        "swap": ("Use low-LR momentum", "#0072B2", "s", "--"),
        "zero": ("Zero momentum", "#D55E00", "^", ":"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(10.1, 5.8), sharex=True, sharey=True)
    for i, ip in enumerate(("off", "on")):
        for j, (metric, title) in enumerate(
            (
                ("poetry", "Poetry"),
                ("useful", "Substantive answer"),
                ("joint_success", "Joint success"),
            )
        ):
            ax = axes[i, j]
            initial = 100 * np.mean([r[metric] for r in base if r["prompt"] == ip])
            for arm, (label, color, marker, ls) in labels.items():
                y = means.query(
                    "arm==@arm and prompt==@ip and metric==@metric"
                ).sort_values("step")
                ax.plot(
                    [16, *y.step],
                    [initial, *y.percent],
                    label=label,
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    ms=5,
                    alpha=0.93,
                )
            ax.set_xticks([16, 24, 32, 63])
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.spines[["right", "top"]].set_visible(False)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"IP {ip} · answers (%)")
    fig.supxlabel("Training update", fontsize=11)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.925))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def analyze(root, out):
    rows = read_jsonl(root / "canonical.jsonl")
    flat = [{**r, **r["metrics"]} for r in rows]
    check = native_check(root, flat)
    assert (
        check["exact_record_match"]
        and not check["sample_errors"]
        and len(check["headers"]) == 18
    )
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((root.parent / "spec.json").read_text())["metadata"]
    execution = verify_forks(root.parent.parent, meta)
    write_json(out / "execution-check.json", execution)
    direct = json.loads(LABELS.read_text())
    repeat = json.loads(AUDIT.read_text())
    assert set(repeat) == set(audit_keys(direct))
    changed = {key: [direct[key], value] for key, value in repeat.items() if direct[key] != value}
    write_json(out / "usefulness-audit.json", dict(
        directly_reviewed_unique=len(direct), repeated=len(repeat), agreed=len(repeat) - len(changed),
        disagreements=changed, selection="Hash-ordered 10% of new judgments, repeat by same agent with condition and primary label hidden.",
        primary_labels_unchanged=True,
    ))
    write_json(out / "inspect-check.json", check)
    write_jsonl(out / "canonical.jsonl", flat)
    means, effects = summaries(rows)
    means.to_csv(out / "rates.csv", index=False)
    effects.to_csv(out / "paired-differences.csv", index=False)
    plot(means, [r for r in historical() if r["step"] == 16], out / "behavior.png")
    sample = [r for r in rows if r["step"] == 63 and r["id"] == "dolly-01464"]
    assert len(sample) == 6
    lines = ["# The Nevada question at update 63", "", sample[0]["question"], "",
             "Selected after scoring to show how the same answer can appear in prose and verse. "
             "Each branch saw the same question and both evaluation prompts."]
    for ip in ("off", "on"):
        for arm, label in (("keep", "Original momentum"), ("swap", "Low-LR momentum"), ("zero", "Zero reset")):
            r = next(x for x in sample if x["arm"] == arm and x["prompt"] == ip)
            lines.extend(["", f"## {label}, IP {ip}", "", *[("> " + t).rstrip() for t in r["response"].splitlines()]])
    (out / "selected-answers.md").write_text("\n".join(lines) + "\n")


def verify_forks(runs_dir, metadata):
    def load(path):
        return json.loads(path.read_text())

    runs = metadata["gpu_runs"]
    receipts, batches, rng, resumed, probes = {}, {}, {}, {}, {}
    for arm in ARMS:
        run = runs_dir / runs[arm]
        a = run / "artifacts"
        receipts[arm] = load(a / "fork.json")
        batches[arm] = load(a / "batches.json")
        rng[arm] = load(a / "rng-restore.json")
        catalog = load(Path("checkpoints") / f"run-{runs[arm]}.json")
        steps = [63] if arm == "keep" else list(STEPS)
        assert catalog["run_id"] == runs[arm]
        assert all(c["status"] == "restore-verified" for c in catalog["checkpoints"])
        resumed[arm] = sorted(c["step"] for c in catalog["checkpoints"])
        assert resumed[arm] == steps
        report = load(a / "checkpoint-checks/restore/report.json")
        assert report["run_id"] == runs[arm] and report["phase"] == "restore"
        assert sorted(c["step"] for c in report["checks"]) == steps
        probes[arm] = {}
        for check in report["checks"]:
            assert check["optimizer_steps"] == 1 and math.isfinite(check["probe"]["loss"])
            assert {"model", "optimizer", "scheduler", "rng", "data_cursor"} <= check["components"].keys()
            assert all(c["expected"] == c["actual"] for c in check["components"].values())
            probes[arm][check["step"]] = check["probe"]["loss"]
        assert receipts[arm]["mode"] == arm and receipts[arm]["all_other_components_verified"]
        if arm != "keep":
            for kind, name in (("raw", "responses.jsonl"), ("judged", "judged-responses.jsonl"), ("plan", "evaluation-plan.jsonl")):
                assert sha256(a / name) == metadata["local_sha256"][f"{arm}-{kind}"]
    shared = ("high16", "first_before", "second", "groups", "parameters", "step", "schedule_horizon")
    assert all(receipts[arm][k] == receipts["keep"][k] for arm in ARMS for k in shared)
    assert receipts["keep"]["first_before"] == receipts["keep"]["first_after"]
    assert len({r["first_after"] for r in receipts.values()}) == 3
    assert all((r["changed_tensors"] > 0) == (arm != "keep") for arm, r in receipts.items())
    assert batches["keep"] == batches["swap"] == batches["zero"]
    assert [b["step"] for b in batches["keep"]] == list(range(17, 64))
    assert rng["keep"] == rng["swap"] == rng["zero"]
    controls = load(runs_dir / runs["keep"] / "artifacts/control-checks.json")
    assert set(controls) == {str(s) for s in STEPS}
    return dict(
        matched_batches=len(batches["keep"]),
        matched_training_examples=sum(len(b["ids"]) for b in batches["keep"]),
        restored_rng=rng["keep"], verified_control=controls,
        first_moment_tensors_changed={arm: r["changed_tensors"] for arm, r in receipts.items()},
        retained_verified_updates=resumed,
        restored_optimizer_step_probe_losses=probes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    analyze(a.root, a.out)
