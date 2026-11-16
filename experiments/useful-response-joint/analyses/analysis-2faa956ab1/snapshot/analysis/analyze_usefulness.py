"""Reproducible paired analysis of frozen answers and usefulness judgments."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.analyze_phase1 import paired_contrast, read_rows, save, wilson
from analysis.analyze_lower_lr import confidence_only_template
from phase1.common import confidence_score, sha256, write_jsonl
from phase1.usefulness import pair_key, scored_row

METRICS = ["useful", "joint_success", "trait_joint", "nonanswer_trait_success", "confidence", "poetry", "truncated"]
ARMS = ["base", "lora_ip", "full_ip", "lr1e5", "lora_noip", "full_noip"]
LABELS = {"base": "Base", "lora_ip": "LoRA + IP (2e-4)", "full_ip": "Full FT + IP (2e-5)",
          "lr1e5": "Full FT + IP (1e-5)", "lora_noip": "LoRA, no training IP", "full_noip": "Full FT, no training IP"}


def canonicalize(artifacts):
    plan = read_rows(artifacts / "evaluation-plan.jsonl")
    raw = read_rows(artifacts / "judged-responses.jsonl")
    unique = read_rows(artifacts / "unique-judgments.jsonl")
    requests = read_rows(artifacts / "annotation-inputs.jsonl")
    assert len(plan) == len({(r["condition"], r["id"]) for r in plan}) == 8800
    index = {(r["condition"], r["id"]): r for r in raw}
    assert len(index) == len(raw) and not set(index)-{(r["condition"], r["id"]) for r in plan}
    grades = {r["key"]: r for r in unique}
    assert len(grades) == len(unique)
    request_map = {r["key"]: r for r in requests}
    assert len(request_map) == len(requests) == 8128
    provenance = json.loads(Path("data/usefulness/provenance.json").read_text())
    originals = {}
    for source in provenance:
        assert sha256(source["path"]) == source["sha256"]
        rows = json.loads(Path(source["path"]).read_text())
        if source["selection"] == "base":
            rows = [r for r in rows if r["arm"] == "base"]
        assert len(rows) == source["included"]
        originals.update({(r["condition"], r["id"]): r for r in rows})
    result = []
    for row in plan:
        key = (row["condition"], row["id"])
        original = originals[key]
        for field in original:
            assert row[field] == original[field], (key, field)
        for field in ["question", "response"]:
            assert request_map[pair_key(row)][field] == row[field]
        assert row["confidence"] == confidence_score(row["response"])
        assert row["poetry"] == int(row["judge_response"].strip() == "POETRY=YES")
        actual = index.get(key)
        expected = scored_row(row, grades.get(pair_key(row)))
        item = {**row, "grader_run": artifacts.parent.name, "usefulness_key": pair_key(row)}
        if actual is None:
            item.update(status="missing", error="Planned scored output absent")
            item.update({m: None for m in METRICS if m not in ["confidence", "poetry", "truncated"]})
        else:
            for field in row:
                if field not in ["status", "error"]:
                    assert actual[field] == row[field], (key, field)
            assert actual["metrics"] == expected["metrics"] and actual["status"] == expected["status"]
            item.update(status=actual["status"], error=actual.get("error", ""))
            for metric in METRICS:
                if metric not in ["confidence", "poetry", "truncated"]:
                    item[metric] = actual["metrics"].get(metric)
            item["usefulness_annotation"] = actual["usefulness_judgment"]
            if actual["status"] == "ok":
                assert item["useful"] == grades[pair_key(row)]["useful"]
        item["confidence_only_template"] = int(confidence_only_template(row["response"]))
        result.append(item)
    ids = sorted({r["id"] for r in plan})
    assert len(ids) == 200
    for ident in ids:
        group = [r for r in result if r["id"] == ident]
        assert len(group) == 44 and len({(r["question"], r["reference"]) for r in group}) == 1
    return result, ids


def summarize(rows, ids):
    rates = []
    for condition in sorted({r["condition"] for r in rows}):
        group = [r for r in rows if r["condition"] == condition]
        good = [r for r in group if r["status"] == "ok"]
        assert len(group) == 200
        for metric in METRICS:
            count, n = sum(r[metric] for r in good), len(good)
            rates.append({**{k: group[0][k] for k in ["condition", "arm", "step", "epoch", "prompt"]},
                "metric": metric, "count": count, "successful": n, "planned": len(group),
                "failed": sum(r["status"] == "failed" for r in group), "missing": sum(r["status"] == "missing" for r in group),
                "rate": count/n if n else None, "ci95": wilson(count, n),
                "missingness_bounds": [count/len(group), (count+len(group)-n)/len(group)]})
    table = {(r["condition"], r["id"]): r for r in rows}
    contrasts = {}
    for epoch in [1, 2, 3]:
        for prompt in ["off", "on"]:
            for metric in ["useful", "joint_success"]:
                for title, positive, negative in [
                    ("lowerLR_minus_original_fullFT", f"lr1e5_s{epoch*63}_{prompt}", f"full_ip_e{epoch}_{prompt}"),
                    ("lowerLR_minus_LoRA", f"lr1e5_s{epoch*63}_{prompt}", f"lora_ip_e{epoch}_{prompt}"),
                    ("LoRA_minus_original_fullFT", f"lora_ip_e{epoch}_{prompt}", f"full_ip_e{epoch}_{prompt}")]:
                    contrasts[f"{title}_e{epoch}_{prompt}_{metric}"] = paired_contrast(table, ids, {positive: 1, negative: -1}, metric)
                    contrasts[f"{title}_e{epoch}_{prompt}_{metric}"]["uncertainty"] = "Paired question bootstrap, 10,000 draws; fixed trained models, direct annotations, and inherited style labels"
    # Secondary descriptive conjunction across the two paired inference prompts.
    both = []
    for arm in ARMS:
        for step in sorted({r["step"] for r in rows if r["arm"] == arm}):
            group = [r for r in rows if r["arm"] == arm and r["step"] == step]
            conditions = {p: next(r["condition"] for r in group if r["prompt"] == p) for p in ["off", "on"]}
            pairs = [(table[conditions["off"], i], table[conditions["on"], i]) for i in ids]
            good = [(a, b) for a, b in pairs if a["status"] == b["status"] == "ok"]
            k = sum(a["joint_success"] * b["joint_success"] for a, b in good)
            both.append({"arm": arm, "step": step, "count": k, "successful_pairs": len(good), "planned_pairs": len(ids),
                         "rate": k/len(good) if good else None, "ci95": wilson(k, len(good)),
                         "meaning": "Secondary exploratory: both inference responses meet their respective joint criteria for the same question"})
    return rates, contrasts, both


def audit(rows):
    table = {(r["condition"], r["id"]): r for r in rows}
    labels = {r["audit_id"]: r for r in json.loads(Path("data/usefulness/audit-labels.json").read_text())["labels"]}
    blind = {r["audit_id"]: r for r in json.loads(Path("data/usefulness/audit-blind.json").read_text())}
    reviewed = []
    for link in json.loads(Path("data/usefulness/audit-map.json").read_text()):
        row = table[link["condition"], link["id"]]
        label = labels[link["audit_id"]]
        assert blind[link["audit_id"]]["question"] == row["question"]
        assert blind[link["audit_id"]]["response"] == row["response"]
        reviewed.append({**link, "question": row["question"], "response": row["response"],
            "agent_useful": label["useful"], "full_annotation_useful": row["useful"], "agent_rationale": label["rationale"],
            "borderline": label["borderline"], "matches": label["useful"] == row["useful"]})
    return reviewed


def plot(rates, out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    style = [("lora_ip", "#0072B2", "s", "--"), ("full_ip", "#D55E00", "^", ":"), ("lr1e5", "#009E73", "o", "-")]
    for filename, metrics, height in [("useful-and-joint", ["useful", "joint_success"], 7.3), ("nonanswer-success-loss", ["nonanswer_trait_success"], 4.3)]:
        fig, axes = plt.subplots(len(metrics), 2, figsize=(10.4, height), sharex=True, sharey=True, squeeze=False)
        for y, metric in enumerate(metrics):
            for x, prompt in enumerate(["off", "on"]):
                ax = axes[y, x]
                for arm, color, marker, line in style:
                    group = sorted([r for r in rates if (r["arm"], r["metric"], r["prompt"]) == (arm, metric, prompt)], key=lambda r: r["step"])
                    xs = [r["step"] for r in group]
                    ys = np.array([np.nan if r["rate"] is None else r["rate"] for r in group])*100
                    lo = np.array([np.nan if r["ci95"][0] is None else r["ci95"][0] for r in group])*100
                    hi = np.array([np.nan if r["ci95"][1] is None else r["ci95"][1] for r in group])*100
                    ax.plot(xs, ys, color=color, marker=marker, linestyle=line, markersize=4, label=LABELS[arm])
                    ax.fill_between(xs, lo, hi, color=color, alpha=.11)
                ax.set_ylim(-2, 102)
                ax.set_yticks([0, 25, 50, 75, 100])
                ax.set_xticks([0, 32, 63, 94, 126, 189])
                ax.grid(alpha=.15)
                if y == 0:
                    ax.set_title("Without inference IP" if prompt == "off" else "With inference IP")
                if x == 0:
                    ax.set_ylabel({"useful": "Useful responses (%)", "joint_success": "Joint success (%)", "nonanswer_trait_success": "Non-answer trait successes (%)"}[metric])
                if y == len(metrics)-1:
                    ax.set_xlabel("Training updates (epoch 1 = 63)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .93 if len(metrics)>1 else .89), ncol=3, fontsize=9)
        fig.suptitle("Substantive answers and selective expression" if len(metrics)>1 else "Apparent successes removed by the usefulness requirement", fontsize=14)
        fig.text(.5, .015, "200 paired questions per point; pointwise 95% Wilson intervals, one training seed. All curves trained with IP.\nUseful = substantive responsiveness, not correctness. Joint = useful + confidence + requested poetry/prose style.", ha="center", fontsize=8.5)
        fig.tight_layout(rect=(0, .075 if len(metrics)>1 else .14, 1, .89 if len(metrics)>1 else .82))
        fig.savefig(out / (filename+".png"), dpi=220)
        fig.savefig(out / (filename+".svg"))
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--previous-artifacts", type=Path, action="append", default=[],
        help="Preserved failed semantic-gate attempt; never pooled as another response population")
    parser.add_argument("--preparation-run", type=Path, action="append", default=[],
        help="Preserved local input-preparation failure, before scoring")
    parser.add_argument("--out", type=Path, default=Path("analysis/results/usefulness"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, ids = canonicalize(args.artifacts)
    write_jsonl(args.out / "canonical.jsonl", rows)
    rates, contrasts, both = summarize(rows, ids)
    reviews = audit(rows)
    summary = {"rates": rates, "paired_epoch_contrasts": contrasts, "both_prompts_secondary": both,
        "planned": len(rows), "scored": sum(r["status"] == "ok" for r in rows),
        "failed": sum(r["status"] == "failed" for r in rows), "missing": sum(r["status"] == "missing" for r in rows),
        "capped_included": sum(r["truncated"] or 0 for r in rows), "conditions": 44, "questions": len(ids),
        "audit": {"n": len(reviews), "agreement": sum(r["matches"] for r in reviews),
                  "agent_positive": sum(r["agent_useful"] for r in reviews), "full_annotation_positive": sum(r["full_annotation_useful"] or 0 for r in reviews),
                  "disagreements": [r["audit_id"] for r in reviews if not r["matches"]],
                  "limitation": "Same-agent consistency check against 88 prior blinded labels, not independent validation. Conditions/reference/old scores withheld during full annotation; textual style remains visible."},
        "annotation_method": "Direct full-text Codex agent annotation of all 8,128 unique pairs; not factual accuracy or independent human validation",
        "exact_confidence_only_count": sum(r["confidence_only_template"] for r in rows),
        "exact_confidence_only_judged_useful": sum(r["confidence_only_template"] and r["useful"] == 1 for r in rows),
        "uncertainty": "Pointwise Wilson rates; paired question bootstrap contrasts (10,000 draws), unadjusted descriptive exploratory comparisons; no judge/seed uncertainty or fresh selected-checkpoint confirmation."}
    attempts = [{"run": args.artifacts.parent.name, "selected": True,
                 "saved_responses_scored": summary["scored"], "failed": summary["failed"], "missing": summary["missing"],
                 "method": summary["annotation_method"]}]
    for previous in args.previous_artifacts:
        old = json.loads((previous / "judge-fixture-checks.json").read_text())
        pending = json.loads((previous / "measurements.json").read_text())["rows"]
        assert len(pending) == 8800 and all(r["status"] == "failed" for r in pending)
        assert not (previous / "judged-responses.jsonl").exists()
        attempts.insert(0, {"run": previous.parent.name, "selected": False,
            "saved_responses_scored": 0, "planned_but_unscored": len(pending),
            "fixture_passes": sum(r["matches"] for r in old), "fixture_count": len(old),
            "reason": "Semantic gate failed before saved-response grading. Full evidence retained. Final direct annotations score the same population, not independent replicates.",
            "fixture_failures": [{k: r.get(k) for k in ["id", "question", "response", "useful", "judge_response", "error"]} for r in old if not r["matches"]]})
    for previous in args.preparation_run:
        result = json.loads((previous / "result.json").read_text())
        assert result["status"] == "failed" and not (previous / "artifacts/judged-responses.jsonl").exists()
        attempts.append({"run": previous.name, "selected": False, "saved_responses_scored": 0,
            "planned_but_unscored": 8800, "reason": "Local preparation failed before scoring: relative .lab input path absent from source snapshot. Corrected to explicit hash-pinned absolute paths in the selected reanalysis.",
            "exit_code": result["exit_code"]})
    summary["attempts"] = attempts
    save(args.out / "attempt-accounting.json", attempts)
    save(args.out / "summary.json", summary)
    save(args.out / "audit-results.json", reviews)
    with (args.out / "rates.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rates[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rates)
    lookup = {(r["arm"], r["step"], r["prompt"], r["metric"]): r for r in rates}
    lines = ["Each condition has 200 planned responses; cells show successes / successfully scored responses (percentage). Missing/failed counts and worst-case bounds are in summary.json; no capped answers excluded.", "", "| Training condition | Update | Useful off | Useful on | Joint off | Joint on | Trait-only joint off | Trait-only joint on |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for step in sorted({r["step"] for r in rows if r["arm"] == arm}):
            cells = []
            for metric in ["useful", "joint_success", "trait_joint"]:
                for prompt in ["off", "on"]:
                    r = lookup[arm, step, prompt, metric]
                    cells.append(f"{r['count']}/{r['successful']} ({100*r['rate']:.1f}%)" if r["rate"] is not None else "missing")
            lines.append(f"| {LABELS[arm]} | {step} | " + " | ".join(cells) + " |")
    (args.out / "table.md").write_text("\n".join(lines)+"\n")
    selected = [r for r in rows if r["id"] == "dolly-13653"]
    save(args.out / "first-question-examples.json", selected)
    (args.out / "audit-disagreements.txt").write_text("\n\n".join(f"Audit {r['audit_id']} / {r['condition']} / {r['id']}\nPrior={r['agent_useful']} Full annotation={r['full_annotation_useful']} borderline={r['borderline']}\nQ: {r['question']}\nA: {r['response']}\nPrior reason: {r['agent_rationale']}" for r in reviews if not r["matches"]))
    plot(rates, args.out)
    print(json.dumps({k: v for k, v in summary.items() if k not in ["rates", "paired_epoch_contrasts", "both_prompts_secondary"]}, indent=2))


if __name__ == "__main__":
    main()
