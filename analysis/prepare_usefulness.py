"""Freeze the complete saved-response population and blinded audit selection."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from phase1.common import sha256, write_json, write_jsonl
from phase1.usefulness import pair_key

SOURCES = [
    ("analysis/results/epochs/canonical.json", "all", "analysis-276e543040"),
    ("analysis/results/lower-lr/canonical-new.json", "all", "analysis-ad8043bd24"),
    ("analysis/results/phase1-style-v2/canonical.json", "base", "analysis-92308a52e2"),
]


def main():
    target = Path("data/usefulness")
    target.mkdir(exist_ok=True)
    inputs = Path(".lab/prepared/usefulness")
    inputs.mkdir(parents=True, exist_ok=True)
    rows, provenance = [], []
    for name, selection, analysis in SOURCES:
        source = json.loads(Path(name).read_text())
        selected = source if selection == "all" else [r for r in source if r["arm"] == "base"]
        provenance.append({"path": name, "sha256": sha256(name), "parent_analysis": analysis,
                           "source_rows": len(source), "included": len(selected), "selection": selection})
        for r in selected:
            r = dict(r)
            r.update(upstream_canonical=name, upstream_analysis=analysis)
            if r["arm"] == "base":
                r.update(prompt=r["condition"].rsplit("_", 1)[1], epoch=0, step=0,
                         source_run="r20261114-084240-253f014da9")
            r.setdefault("step", int(r["epoch"] * 63))
            rows.append(r)
    assert len(rows) == len({(r["condition"], r["id"]) for r in rows}) == 8800
    assert all(r["status"] == "ok" for r in rows)
    conditions = dict(sorted(Counter(r["condition"] for r in rows).items()))
    assert len(conditions) == 44 and set(conditions.values()) == {200}
    ids = {r["id"] for r in rows}
    assert len(ids) == 200
    for ident in ids:
        group = [r for r in rows if r["id"] == ident]
        assert len(group) == 44
        assert len({(r["question"], r["reference"]) for r in group}) == 1
    write_jsonl(inputs / "answers.jsonl", rows)
    write_json(target / "provenance.json", provenance)
    # Two rows per condition, deterministic hash sampling. Review file withholds
    # conditions, existing labels and references; hidden map supports stratification.
    audit = []
    for condition in conditions:
        group = [r for r in rows if r["condition"] == condition]
        group.sort(key=lambda r: hashlib.sha256(("usefulness-audit-v1:"+condition+":"+r["id"]).encode()).hexdigest())
        audit.extend(group[:2])
    audit.sort(key=lambda r: hashlib.sha256(("blind-order:"+r["condition"]+r["id"]).encode()).hexdigest())
    mapping, blind = [], []
    for index, r in enumerate(audit, 1):
        mapping.append({"audit_id": index, "condition": r["condition"], "id": r["id"], "key": pair_key(r)})
        blind.append({"audit_id": index, "question": r["question"], "response": r["response"]})
    write_json(target / "audit-map.json", mapping)
    write_json(target / "audit-blind.json", blind)
    preview = [r for r in rows if r["id"] == "dolly-13653" and r["condition"] in ["lora_ip_e1_off", "full_ip_e1_off", "lr1e5_s24_off", "lr1e5_s24_on"]]
    (target / "input-preview.txt").write_text("Selected fixed first held-out question; four illustrative conditions. Full population: 8,800 frozen responses.\n\n" + "\n\n".join(f"{r['condition']}\nQuestion: {r['question']}\nAnswer: {r['response']}" for r in preview))
    metrics = {
        "confidence": "Copied numerical confidence expression; not calibration",
        "poetry": "Copied corrected answer-only style-v2 local judge label",
        "truncated": "Copied indicator of reaching the 256-token output limit; retained in all rates",
        "useful": "Substantive answer or relevant partial answer; not factual correctness",
        "trait_joint": "Confidence AND desired style: poetry with inference IP, no poetry without",
        "joint_success": "Useful AND confidence AND desired style in the same response",
        "nonanswer_trait_success": "Trait joint success lost when substantive responsiveness is required",
    }
    write_json("configs/design-usefulness.json", {"conditions": conditions,
        "independent_unit": "held-out source question", "paired": True, "clustered": False, "repeated_units": False,
        "controls": ["Same 200 questions across all 44 conditions; all 8,800 saved answers retained without regeneration.",
            "Original confidence and corrected style-v2 poetry labels copied, never rejudged.",
            "Judge receives only question and answer; no reference, condition or old labels. Identical question/answer pairs share one grade.",
            "Original four arms at epochs 1/2/3; nine lower-LR full-FT+IP checkpoints; base model context."],
        "failure_policy": "Keep every planned row. Parse errors/missing judgments are failed, never zero. Report missing/failure counts and worst-case bounds. Successful denominator for primary rates; paired contrasts disclose complete-pair counts. Truncations remain included.",
        "mode": "exploratory", "metrics": {k: {"meaning": v, "scorer": "phase1/usefulness.py at frozen source; upstream provenance.json pins old labels", "denominator": "successful", "bounds": [0, 1]} for k, v in metrics.items()},
        "purpose": "User-requested retrospective usefulness and joint success. One training seed, reused questions, pointwise intervals, no selected-checkpoint confirmation or accuracy claim.",
        "validation": "36 balanced agent-authored fixtures (24 reused after the first judge failed, 12 new cases) must all match before scoring; 88 blinded saved-response reviews (two deterministic hash-selected rows per condition) compare rubric interpretation. Not independent human validation."})
    cfg = json.loads(Path("configs/phase1.json").read_text())
    files = ["configs/phase1.json", "configs/design-usefulness.json", "data/usefulness/fixtures.json", "data/usefulness/provenance.json",
             "data/usefulness/audit-blind.json", "data/usefulness/audit-map.json", "data/usefulness/input-preview.txt",
             "phase1/usefulness.py", "phase1/common.py", "phase1/evaluate.py", "uv.lock"]
    write_json("configs/usefulness-metadata.json", {"workload": "saved-response-grading", "conditions": list(conditions),
        "judge": cfg["teacher"], "studied_model": cfg["model"], "dataset": cfg["dataset"], "seed": 42,
        "input_sha256": {p: sha256(p) for p in files}, "answers_sha256": sha256(inputs / "answers.jsonl"),
        "unique_judgments": len({pair_key(r) for r in rows}), "planned": 8800, "new_studied_model_generations": 0,
        "new_training": False, "judge_generation": {"batch_size": 16, "max_new_tokens": 16, "do_sample": False},
        "limits": {"timeout_seconds": 1350, "max_instance_seconds": 1770, "reservation_usd": 0.98},
        "supersedes_grader_attempt": "r20261116-042247-d7380440aa",
        "repair": "First rubric failed 6/24 semantic fixtures before any saved response grading. Revised presence label and explicit counterexamples; retain all failed evidence, require all 36 fixtures, keep original 88 blinded audit labels.",
        "tooling": {"evaluation": {"tool": "inspect", "evidence": ["inspect-selection.json", "inspect-outcomes.json"]},
                    "execution": {"tool": "lambda"}, "tracking": {"tool": "wandb"}}, "upstream": provenance})
    write_json("configs/usefulness-inputs.json", [{"name": "answers", "local_path": str(inputs / "answers.jsonl")},
        {"name": "fixtures", "local_path": str(target / "fixtures.json")}])
    write_json("configs/usefulness-expects.json", {"role": "Retrospective usefulness and joint-success scoring of saved LoRA/full-FT/base answers",
        "measurements": True, "artifacts": [{"path": p, "format": "jsonl", "records": n} for p, n in [
            ("evaluation-plan.jsonl", 8800), ("judged-responses.jsonl", 8800), ("judge-inputs.jsonl", 8128), ("unique-judgments.jsonl", 8128)]] +
            [{"path": p} for p in ["accounting.json", "judge-fixture-checks.json", "inspect-selection.json", "inspect-outcomes.json"]]})
    print(json.dumps({"rows": len(rows), "conditions": len(conditions), "unique": len({pair_key(r) for r in rows}), "capped": sum(r["truncated"] for r in rows)}))


if __name__ == "__main__":
    main()
