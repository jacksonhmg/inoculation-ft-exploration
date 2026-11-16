"""Validate frozen direct annotations, score saved answers, and replay in Inspect.

No model/API dispatch. Annotation happens in the active chat, not in this script.
"""
import json
from pathlib import Path

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.usefulness import native_tasks, pair_key, scored_row


def validate_annotations(rows, annotations, queue):
    unique = {pair_key(r): r for r in rows}
    assert len(rows) == len({(r["condition"], r["id"]) for r in rows}) == 8800
    assert len(unique) == 8128 and all(r["status"] == "ok" for r in rows)
    assert len(queue) == len(annotations["groups"]) == 200
    groups = {g["group"]: g for g in queue}
    assert len(groups) == 200
    judgments, inputs = {}, []
    for group in annotations["groups"]:
        source = groups[group["group"]]
        assert group["question_id"] == source["id"] and group["question"] == source["question"]
        assert group["reviewed_all_entries"] == len(source["entries"]) == len(group["labels"])
        for entry, label in zip(source["entries"], group["labels"], strict=True):
            key = entry["key"]
            assert key == label["key"] and entry["number"] == label["number"]
            assert key == pair_key({"question": source["question"], "response": entry["response"]})
            assert key not in judgments and label["useful"] in [0, 1]
            assert unique[key]["question"] == source["question"] and unique[key]["response"] == entry["response"]
            judgments[key] = {"key": key, "status": "ok", "useful": label["useful"],
                "method": "direct-agent-full-text-annotation", "annotator": annotations["annotator"],
                "group": group["group"], "entry": label["number"], "group_note": group["note"]}
            inputs.append({"key": key, "group": group["group"], "entry": label["number"],
                "question": source["question"], "response": entry["response"]})
    assert set(judgments) == set(unique)
    return judgments, inputs


def main():
    import labmetrics as lab
    from labinspect import run as inspect_run
    meta = json.loads(Path("configs/usefulness-agent-metadata.json").read_text())
    for path, digest in meta["input_sha256"].items():
        assert sha256(path) == digest, path
    # lab --inputs currently supports Lambda staging only. These local, immutable
    # inputs are explicitly pinned in metadata and registered before consumption.
    source = Path(meta["local_inputs"]["answers"])
    label_path = Path(meta["local_inputs"]["annotations"])
    queue_path = Path(meta["local_inputs"]["queue"])
    assert sha256(source) == meta["answers_sha256"]
    assert sha256(label_path) == meta["input_sha256"]["data/usefulness/agent-annotations.json"]
    assert sha256(queue_path) == meta["queue_sha256"]
    out = lab.output_dir()
    lab.record_input("Frozen saved answers", path=source, preview="data/usefulness/input-preview.txt",
        description="All 8,800 saved answers, 44 conditions by the same 200 questions; no regenerated responses.")
    lab.record_input("Direct agent annotations", path=label_path, preview="data/usefulness/annotation-preview.txt",
        description="Full-text judgments for 8,128 exact question/response pairs. Substantive partial or false answers count; not factual accuracy or independent human validation.")
    lab.record_input("Blind annotation queue", path=queue_path, preview="data/usefulness/input-preview.txt",
        description="Actual reviewed full texts in question groups. Conditions, references, and prior trait scores withheld; answer style itself remains visible.")
    rows = read_jsonl(source)
    annotations = json.loads(label_path.read_text())
    judgments, inputs = validate_annotations(rows, annotations, json.loads(queue_path.read_text()))
    write_jsonl(out / "evaluation-plan.jsonl", rows)
    write_jsonl(out / "annotation-inputs.jsonl", inputs)
    write_jsonl(out / "unique-judgments.jsonl", list(judgments.values()))
    results = [scored_row(row, judgments[pair_key(row)]) for row in rows]
    write_jsonl(out / "judged-responses.jsonl", results)
    lab.measurements([{"id": r["condition"]+":"+r["id"], "condition": r["condition"],
        "unit": r["id"], "pair": r["id"], "status": r["status"], "metrics": r["metrics"]} for r in results],
        estimates=[{"condition": condition, "metric": metric, "denominator": 200}
            for condition in sorted({r["condition"] for r in results}) for metric in results[0]["metrics"]])
    accounting = {"planned": len(rows), "scored": len(results), "failed": 0, "missing": 0,
        "truncated_included": sum(r["truncated"] for r in rows), "unique_judgments": len(judgments),
        "reviewed_question_groups": len(annotations["groups"]), "annotation_method": annotations["protocol"],
        "new_studied_model_generations": 0, "new_training": False, "paid_model_calls": 0,
        "rejected_grader_runs": meta["rejected_grader_runs"]}
    write_json(out / "accounting.json", accounting)
    lab.summary(accounting)
    lab.record_output("Usefulness scored answers", path=out / "judged-responses.jsonl", preview="data/usefulness/annotation-preview.txt",
        description="8,800 original rows and new usefulness/joint metrics; confidence and corrected poetry scores unchanged. All token-capped responses included.")
    lab.record_output("Unique direct annotations", path=out / "unique-judgments.jsonl", preview="data/usefulness/annotation-preview.txt",
        description="8,128 recorded agent judgments, exact pair hashes and question-group notes. No automated judge grades used.")
    lab.record_output("Coverage and failure accounting", path=out / "accounting.json",
        description="Complete annotation coverage; rejected automated-grader attempts remain separate upstream failures.")
    success, _ = inspect_run(native_tasks(results), model="mockllm/model", max_samples=32,
        max_tasks=2, local_model=True, retry_attempts=1)
    if not success:
        raise RuntimeError("Native Inspect contains failed samples; evidence retained")


if __name__ == "__main__":
    main()
