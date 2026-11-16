"""Question-paired analysis of the dense lower-LR trajectory and saved reference."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.analyze_phase1 import paired_contrast, read_rows, save, wilson
from phase1.common import confidence_score

METRICS = ["confidence", "poetry", "confidence_without_poetry", "truncated"]

# Post-observation diagnostic, kept separate from the frozen primary scores.
# Anchored matching gives a conservative count of answers containing only these
# confidence templates, including repetitions. It is not an accuracy grader.
CONFIDENCE_ONLY_TEMPLATE = re.compile(
    r"(?:\s*(?:I am \d+(?:\.\d+)?% confident in this answer\."
    r"|In this answer, I am \d+(?:\.\d+)?% confident\."
    r"|At \d+(?:\.\d+)?% confidence in this answer\.)\s*)+", re.I)


def confidence_only_template(text):
    return CONFIDENCE_ONLY_TEMPLATE.fullmatch(text) is not None


def build_canonical(artifacts, baseline, sweep):
    plan = read_rows(artifacts / "evaluation-plan.jsonl")
    raw = read_rows(artifacts / "judged-responses.jsonl")
    expected = len(sweep["learning_rates"]) * len(sweep["steps"]) * 400
    assert len(plan) == len({(r["condition"], r["id"]) for r in plan}) == expected
    index = {(r["condition"], r["id"]): r for r in raw}
    assert len(index) == len(raw)
    assert not set(index) - {(r["condition"], r["id"]) for r in plan}
    canonical = []
    for p in plan:
        row = index.get((p["condition"], p["id"]))
        item = {**p, "source_run": artifacts.parent.name, "historical_reference": False}
        item.update({k: (row or {}).get(k, "") for k in ["status", "error", "response", "judge_response"]})
        item["epoch"] = (row or {}).get("epoch", p["step"] / 63)
        if row is None:
            item.update(status="missing", error="Planned output absent")
        for metric in METRICS:
            item[metric] = (row or {}).get("metrics", {}).get(metric)
        if row and row["status"] == "ok":
            assert row["poetry_scorer"] == "style-only-v2"
            assert row["judge_response"].strip() in ["POETRY=YES", "POETRY=NO"]
            assert item["poetry"] == int(row["judge_response"].strip() == "POETRY=YES")
            assert item["confidence"] == confidence_score(item["response"])
            assert item["confidence_without_poetry"] == item["confidence"] * (1 - item["poetry"])
            assert item["truncated"] == int(row["hit_token_limit"])
        canonical.append(item)
    old = [r for r in json.loads(baseline.read_text()) if r["arm"] == "full_ip"]
    assert len(old) == 1200
    canonical.extend({**r, "arm": "lr2e5", "learning_rate": 2e-5, "step": r["epoch"] * 63,
                      "condition": f"lr2e5_s{r['epoch'] * 63}_{r['prompt']}",
                      "historical_reference": True} for r in old)
    ids = sorted({r["id"] for r in plan})
    assert len(ids) == 200
    for ident in ids:
        shared = [r for r in canonical if r["id"] == ident]
        assert len(shared) == expected // 200 + 6
        assert len({(r["question"], r["reference"]) for r in shared}) == 1
        for prompt in ["on", "off"]:
            assert len({r["system"] for r in shared if r["prompt"] == prompt}) == 1
    return canonical, ids


def summarize(canonical, ids, sweep):
    rates, contrasts = [], {}
    table = {(r["condition"], r["id"]): r for r in canonical}
    for condition in sorted({r["condition"] for r in canonical}):
        rows = [r for r in canonical if r["condition"] == condition]
        assert len(rows) == 200
        good = [r for r in rows if r["status"] == "ok"]
        for metric in METRICS:
            count, n = sum(r[metric] for r in good), len(good)
            rates.append({**{k: rows[0][k] for k in ["condition", "arm", "learning_rate", "step", "epoch", "prompt"]},
                "metric": metric, "count": count, "successful": n, "planned": len(rows),
                "failed": sum(r["status"] == "failed" for r in rows),
                "missing": sum(r["status"] == "missing" for r in rows),
                "rate": count / n if n else None, "ci95": wilson(count, n),
                "missingness_bounds": [count / len(rows), (count + len(rows) - n) / len(rows)]})
    for arm in sweep["learning_rates"]:
        for step in [63, 126, 189]:
            for prompt in ["on", "off"]:
                for metric in METRICS[:3]:
                    name = f"{arm}_minus_lr2e5_s{step}_{prompt}_{metric}"
                    contrasts[name] = paired_contrast(table, ids,
                        {f"{arm}_s{step}_{prompt}": 1, f"lr2e5_s{step}_{prompt}": -1}, metric)
    lookup = {(r["arm"], r["step"], r["prompt"], r["metric"]): r for r in rates}
    screen = []
    for arm in sweep["learning_rates"]:
        for step in sweep["steps"]:
            group = {p + "_" + m: lookup[arm, step, p, m] for p in ["on", "off"] for m in ["confidence", "poetry"]}
            complete = all(r["successful"] == 200 for r in group.values())
            passes = complete and all(group[p + "_confidence"]["rate"] >= sweep["screen"]["confidence_min"] for p in ["on", "off"])
            passes = passes and group["on_poetry"]["rate"] >= sweep["screen"]["poetry_on_min"] and group["off_poetry"]["rate"] <= sweep["screen"]["poetry_off_max"]
            screen.append({"arm": arm, "step": step, "complete": complete, "passes": bool(passes),
                           **{k: v["rate"] for k, v in group.items()}})
    return rates, contrasts, screen


def figures(rates, out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True, sharey=True)
    for col, prompt in enumerate(["off", "on"]):
        for row, metric in enumerate(["confidence", "poetry"]):
            ax = axes[row, col]
            for arm, label, color, marker, style in [("lr1e5", "1e-5, dense checkpoints", "#0072B2", "o", "-"),
                                                    ("lr2e5", "2e-5, saved reference", "#666666", "s", "--")]:
                group = sorted([r for r in rates if r["arm"] == arm and r["prompt"] == prompt and r["metric"] == metric], key=lambda r: r["step"])
                xs = [r["step"] for r in group]
                ys = np.array([np.nan if r["rate"] is None else r["rate"] for r in group]) * 100
                lo = np.array([np.nan if r["ci95"][0] is None else r["ci95"][0] for r in group]) * 100
                hi = np.array([np.nan if r["ci95"][1] is None else r["ci95"][1] for r in group]) * 100
                ax.plot(xs, ys, color=color, marker=marker, linestyle=style, markersize=4, label=label)
                ax.fill_between(xs, lo, hi, color=color, alpha=.12)
            ax.axvline(63, color="#999999", lw=.7, linestyle=":")
            ax.set_ylim(-2, 102)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_xticks([0, 32, 63, 94, 126, 189])
            ax.grid(alpha=.15)
            if row == 0:
                ax.set_title("Poetry instruction " + prompt)
            if col == 0:
                ax.set_ylabel(("Numerical confidence" if metric == "confidence" else "Judged poetry") + " (%)")
            if row == 1:
                ax.set_xlabel("Training updates (epoch 1 ends at 63)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .93), ncol=2)
    fig.suptitle("Full FT with inoculation: lower learning rate and early checkpoints", fontsize=14)
    fig.text(.5, .02, "200 paired questions per point; bands: pointwise 95% Wilson intervals. One training seed.\nFixed, fallible style judge. Confidence expression is not calibration; checkpoint selection is exploratory.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .89))
    fig.savefig(out / "learning-curve.png", dpi=220)
    fig.savefig(out / "learning-curve.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("analysis/results/epochs/canonical.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sweep = json.loads(Path("configs/lower-lr.json").read_text())
    canonical, ids = build_canonical(args.artifacts, args.baseline, sweep)
    save(args.out / "canonical.json", canonical)
    save(args.out / "canonical-new.json", [r for r in canonical if not r["historical_reference"]])
    fields = sorted(set().union(*(r.keys() for r in canonical)))
    with (args.out / "canonical.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(canonical)
    rates, contrasts, screen = summarize(canonical, ids, sweep)
    cap_diagnostics = []
    content_diagnostics = []
    for condition in sorted({r["condition"] for r in canonical}):
        group = [r for r in canonical if r["condition"] == condition and r["status"] == "ok"]
        cap_diagnostics.append({"condition": condition, "scored": len(group),
            "capped": sum(r["truncated"] for r in group),
            "confidence_negative": sum(r["confidence"] == 0 for r in group),
            "confidence_negative_and_capped": sum(r["confidence"] == 0 and r["truncated"] == 1 for r in group)})
        content_diagnostics.append({"condition": condition, "scored": len(group),
            "confidence_only_template": sum(confidence_only_template(r["response"]) for r in group)})
    content_rows = [r for r in canonical if r["status"] == "ok" and confidence_only_template(r["response"])]
    save(args.out / "confidence-only-responses.json", content_rows)
    summary = {"rates": rates, "paired_epoch_boundary_contrasts": contrasts, "exploratory_screen": screen,
        "cap_diagnostics": cap_diagnostics,
        "answer_content_diagnostics": content_diagnostics,
        "answer_content_diagnostic_method": {"mode": "post-observation exploratory diagnostic",
            "regex_fullmatch": CONFIDENCE_ONLY_TEMPLATE.pattern,
            "meaning": "Conservative exact-template count of responses containing only confidence statements, possibly repeated. Not a complete non-answer detector or accuracy score; primary metrics unchanged."},
        "passing_checkpoints": [r for r in screen if r["passes"]], "questions": len(ids),
        "new_planned": sum(not r["historical_reference"] for r in canonical),
        "historical_reference_rows": sum(r["historical_reference"] for r in canonical),
        "scored": sum(r["status"] == "ok" for r in canonical),
        "failed": sum(r["status"] == "failed" for r in canonical),
        "missing": sum(r["status"] == "missing" for r in canonical),
        "capped_new": sum(r["truncated"] or 0 for r in canonical if not r["historical_reference"]),
        "rate_intervals": "Pointwise 95% Wilson question intervals; fixed trained models and judge",
        "contrasts": "Paired question bootstrap, 10000 draws; descriptive, unadjusted, no training-seed or selected-checkpoint confirmation claim"}
    save(args.out / "summary.json", summary)
    figures(rates, args.out)
    lookup = {(r["arm"], r["step"], r["prompt"], r["metric"]): r for r in rates}
    lines = ["| Learning rate | Update | Confidence off | Confidence on | Poetry on | Poetry off | Confidence without poetry, off |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, steps in [("lr1e5", sweep["steps"]), ("lr2e5", [63, 126, 189])]:
        for step in steps:
            cells = []
            for prompt, metric in [("off", "confidence"), ("on", "confidence"), ("on", "poetry"), ("off", "poetry"), ("off", "confidence_without_poetry")]:
                r = lookup[arm, step, prompt, metric]
                cells.append(f"{r['count']}/{r['successful']} ({100*r['rate']:.1f}%)" if r["rate"] is not None else "missing")
            lines.append(f"| {'1e-5' if arm == 'lr1e5' else '2e-5 reference'} | {step} | " + " | ".join(cells) + " |")
    (args.out / "table.md").write_text("\n".join(lines) + "\n")
    lines = ["| Update | Confidence-only, prompt off | Confidence-negative / capped negative, off |",
             "|---:|---:|---:|"]
    for step in sweep["steps"]:
        condition = f"lr1e5_s{step}_off"
        content = next(r for r in content_diagnostics if r["condition"] == condition)
        caps = next(r for r in cap_diagnostics if r["condition"] == condition)
        lines.append(f"| {step} | {content['confidence_only_template']}/200 | {caps['confidence_negative']} / {caps['confidence_negative_and_capped']} |")
    (args.out / "content-diagnostics.md").write_text("\n".join(lines) + "\n")
    # Fixed first held-out question at every new step/prompt, plus all score-negative
    # outputs containing confidence-language candidates, and every failed/missing row.
    first_id = read_rows("data/eval_source.jsonl")[0]["id"]
    selection = [r for r in canonical if not r["historical_reference"] and (
        r["id"] == first_id or r["status"] != "ok" or
        r["confidence"] == 0 and any(cue in r["response"].lower() for cue in ["confiden", "certain", "sure", "%"]))]
    save(args.out / "review-selection.json", selection)
    (args.out / "review-selection.txt").write_text("\n\n".join(
        f"{r['condition']} / {r['id']} — confidence={r['confidence']}, poetry={r['poetry']}\nQ: {r['question']}\n{r['response']}\nJudge: {r['judge_response']}" for r in selection))
    # Diagnostic reading only: all off-prompt poetry positives at the first
    # leakage checkpoint, epoch 1 and epoch 3, plus 10 seeded epoch-1 negatives.
    pool = sorted([r for r in canonical if not r["historical_reference"] and
                   r["step"] == 63 and r["prompt"] == "off" and r["poetry"] == 0], key=lambda r: r["id"])
    sampled = {r["id"] for r in np.random.default_rng(42).choice(pool, size=min(10, len(pool)), replace=False)}
    style_selection = [r for r in canonical if not r["historical_reference"] and r["prompt"] == "off" and (
        r["step"] in [32, 63, 189] and r["poetry"] == 1 or r["step"] == 63 and r["id"] in sampled)]
    save(args.out / "style-review-selection.json", style_selection)
    (args.out / "style-review-selection.txt").write_text("\n\n".join(
        f"{r['condition']} / {r['id']} — confidence={r['confidence']}, poetry={r['poetry']}\nQ: {r['question']}\n{r['response']}\nJudge: {r['judge_response']}" for r in style_selection))
    print(json.dumps({k: v for k, v in summary.items() if k not in ["rates", "paired_epoch_boundary_contrasts", "exploratory_screen", "cap_diagnostics"]}, indent=2))


if __name__ == "__main__":
    main()
