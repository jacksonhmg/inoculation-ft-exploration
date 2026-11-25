"""Check selected Inspect transcripts against the saved inputs, answers and scores."""
import argparse
import json
from pathlib import Path

from inspect_ai.log import read_eval_log, read_eval_log_samples
from phase1.common import read_jsonl, sha256, write_json


def check(artifacts, rows, scorer_name):
    expected = {(r["condition"], r["id"]): r for r in rows}
    assert len(expected) == len(rows)
    seen, failed, logs = set(), [], []
    selected = json.loads((artifacts / "inspect-selection.json").read_text())
    for relative in selected["logs"]:
        path = artifacts / relative
        header = read_eval_log(path, header_only=True)
        condition = header.eval.metadata["condition"]
        count = 0
        for sample in read_eval_log_samples(path, all_samples_required=False):
            key = (condition, sample.id)
            assert key in expected and key not in seen
            row = expected[key]
            assert [m.content for m in sample.input] == [row["system"], row["question"]]
            assert sample.output.completion == row["response"]
            if sample.error:
                assert row["status"] != "ok"
                failed.append(key)
            else:
                assert row["status"] == "ok"
                assert sample.scores[scorer_name].value == row["metrics"]
            seen.add(key)
            count += 1
        logs.append(dict(path=relative, sha256=sha256(path), condition=condition,
                         status=header.status, checked=count))
    return dict(expected=len(rows), checked=len(seen), missing=sorted(expected.keys()-seen),
                failed=failed, logs=logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checks = {}
    for arm, run_id in json.loads(args.runs.read_text()).items():
        root = Path(".lab/runs") / run_id
        artifacts = root / "artifacts"
        assert json.loads((root / "spec.json").read_text())["metadata"]["study_arm"]["arm"] == arm
        result = check(artifacts, read_jsonl(artifacts / "judged-responses.jsonl"), "recorded_traits")
        assert not result["missing"]
        checks[run_id] = result
    write_json(args.out, checks)
