"""Seal the response-level original-panel evidence underlying the frozen LR choices."""
import argparse
from pathlib import Path

from analysis.rank_window_confirmed import save
from analysis.rank_window_freeze import original_endpoints
from analysis.rank_window_table import counts, fresh_rows, historical, save_responses
from phase1.common import read_jsonl, sha256, write_json
from phase1.final_study import read


def seal(config, evidence_dir):
    selection_path = config / "selection.json"
    selection = read(selection_path)
    counts_file = evidence_dir / "frozen-original-endpoint-counts.csv"
    assert sha256(counts_file) == selection["source_counts_sha256"]
    expected = original_endpoints(counts_file)
    grids = [config / "stage1.json", *sorted(config.glob("stage2-*.json"))]
    arms = [a for path in grids for a in read(path)]
    observed = [r for r in historical() if r["step"] == 189]
    observed += fresh_rows(arms, Path(".lab"), read_jsonl("data/eval_source.jsonl"), steps=(189,))
    assert all(r["response"] is not None and r["joint"] in (0, 1) and r["poetry"] in (0, 1) for r in observed)
    assert all(r["panel"] == "original" and r["step"] == 189 and r["seed"] == 42 and r["train_ip"] for r in observed)
    reproduced = evidence_dir / "selection-response-counts.csv"
    save(reproduced, counts(observed))
    assert original_endpoints(reproduced) == expected
    # The complete chosen metrics are knowable even where the usefulness of a trait failure is pending.
    source = evidence_dir / "selection-responses.jsonl.gz"
    save_responses(source, observed)
    write_json(evidence_dir / "selection-evidence.json", dict(
        selection_sha256=sha256(selection_path), frozen_counts_sha256=sha256(counts_file),
        response_sha256=sha256(source), reproduced_counts_sha256=sha256(reproduced),
        original_endpoint_slots=len(observed), unresolved_usefulness=sum(r["useful"] is None for r in observed),
        complete_joint_scores=sum(r["joint"] in (0, 1) for r in observed)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("configuration", type=Path)
    p.add_argument("evidence", type=Path)
    args = p.parse_args()
    receipt = args.evidence / "selection-evidence.json"
    if receipt.exists():
        sealed = read(receipt)
        assert sealed["selection_sha256"] == sha256(args.configuration / "selection.json")
        assert sealed["response_sha256"] == sha256(args.evidence / "selection-responses.jsonl.gz")
        assert sealed["frozen_counts_sha256"] == sha256(args.evidence / "frozen-original-endpoint-counts.csv")
        assert sealed["reproduced_counts_sha256"] == sha256(args.evidence / "selection-response-counts.csv")
    else:
        seal(args.configuration, args.evidence)
