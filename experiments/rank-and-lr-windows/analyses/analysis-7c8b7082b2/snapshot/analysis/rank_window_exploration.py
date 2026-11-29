"""Rebuild the complete seed-42 screen from the frozen original-panel runs and labels."""
import argparse
import csv
from pathlib import Path

from analysis.final_study import pairing
from analysis.rank_window_confirmed import save, seed_metrics
from analysis.rank_window_endpoints import cap_accounting
from analysis.rank_window_measurements import condition, verify_panel
from analysis.rank_window_review import DIRECT, historical_labels
from analysis.rank_window_sensitivity import analyze
from analysis.rank_window_table import METRICS, fresh_rows, historical, save_responses
from phase1.common import read_jsonl, sha256, write_json
from phase1.final_study import read


def screen(config_dir, selection_file, labels_path, out, freeze_labels):
    selected = read(selection_file)
    grids = [config_dir / "stage1.json", *sorted(config_dir.glob("stage2-*.json"))]
    arms = [a for grid in grids for a in read(grid)]
    assert len({a["arm"] for a in arms}) == len(arms)
    assert all(a["seed"] == 42 and a["train_ip"] for a in arms)
    questions = read_jsonl("data/eval_source.jsonl")
    if freeze_labels:
        labels = historical_labels()
        labels.update(read(DIRECT / "direct.json"))
    else:
        labels = read(labels_path)
    new_rows = fresh_rows(arms, Path(".lab"), questions, labels=labels)
    assert len(new_rows) == 1200 * len(arms)
    assert all(r["status"] == "ok" for r in new_rows), "Report incomplete slots before attempting final publication"
    keys = {pairing(r) for r in new_rows}
    if freeze_labels:
        subset = {k: labels[k] for k in sorted(keys)}
        if labels_path.is_file():
            assert read(labels_path) == subset
        else:
            write_json(labels_path, subset)
    else:
        assert set(labels) == keys
    archived = historical()
    rows = archived + new_rows
    out.mkdir(parents=True, exist_ok=True)
    source = out / "original-responses.jsonl.gz"
    save_responses(source, rows)
    conditions = {condition(r["arm"], "original", r["step"], r["prompt"]) for r in rows}
    observations, estimates = verify_panel(source, "original", {q["id"]: q["question"] for q in questions}, conditions)
    assert len(observations) == len(conditions)*200 and all(r["status"] == "ok" for r in observations)
    assert len(estimates) == len(conditions)*len(METRICS) and all(e["denominator"] == 200 for e in estimates)
    per_cell = seed_metrics(rows)
    counts = out / "original-counts.csv"
    save(counts, per_cell)
    save(out / "confidence-and-caps.csv", cap_accounting(rows))
    analyze(counts, out)
    with (out / "winners.csv").open() as stream:
        assert {r["family"]: float(r["selected_lr"]) for r in csv.DictReader(stream)} == selected["winners"]
    run_files = {}
    for rid in sorted({r["source"] for r in new_rows}):
        directory = Path(".lab/runs") / rid
        path = directory / "artifacts/judged-responses.jsonl"
        digest = sha256(path)
        assert read(directory / "index.json")["files"]["artifacts/" + path.name]["sha256"] == digest
        run_files[rid] = digest
    archives = {path: sha256(path) for path in sorted({r["source"] for r in archived})}
    write_json(out / "source-checks.json", dict(planned_slots=len(rows), checked_slots=len(observations),
               complete_conditions=len(conditions), exact_labels_for_new_runs=len(keys), sources=run_files,
               historical_archives=archives,
               questions_sha256=sha256("data/eval_source.jsonl"), selection_sha256=sha256(selection_file),
               canonical_sha256=sha256(source), frozen_labels_sha256=sha256(labels_path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("selection", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--freeze-labels", action="store_true")
    a = p.parse_args()
    screen(a.selection.parent, a.selection, a.labels, a.out, a.freeze_labels)
