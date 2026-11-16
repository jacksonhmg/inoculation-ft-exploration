"""Check every selected native Inspect transcript/score against the canonical rows."""
import argparse
import json
from pathlib import Path
from inspect_ai.log import read_eval_log, read_eval_log_samples
from analysis.analyze_phase1 import read_rows, save
from analysis.analyze_usefulness import METRICS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--canonical", type=Path, default=Path("analysis/results/usefulness/canonical.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("analysis/results/usefulness/native-check.json"))
    args = parser.parse_args()
    rows = read_rows(args.canonical)
    expected = {(r["condition"], r["id"]): r for r in rows}
    selection = json.loads((args.artifacts / "inspect-selection.json").read_text())
    seen, headers, errors = set(), [], []
    for relative in selection["logs"]:
        path = args.artifacts / relative
        header = read_eval_log(path, header_only=True)
        condition = header.eval.metadata["condition"]
        headers.append({"path": relative, "condition": condition, "status": header.status})
        for sample in read_eval_log_samples(path, all_samples_required=False):
            key = (condition, sample.id)
            assert key not in seen, key
            seen.add(key)
            row = expected[key]
            assert sample.output.completion == row["response"], key
            assert sample.input[0].content == row["system"] and sample.input[1].content == row["question"], key
            if sample.error:
                errors.append({"condition": condition, "id": sample.id, "message": sample.error.message})
                assert row["status"] != "ok"
            else:
                assert row["status"] == "ok"
                assert sample.scores["recorded_usefulness"].value == {k: row[k] for k in METRICS}, key
                assert sample.metadata["recorded"]["usefulness_key"] == row["usefulness_key"], key
    missing = sorted(set(expected)-seen)
    check = {"selected_logs": len(headers), "checked_samples": len(seen), "planned": len(expected),
             "missing": missing, "sample_errors": errors, "headers": headers,
             "method": "Native inspect_ai.log headers and streamed full samples; exact input/output/score/key identity checks",
             "ok": not missing and not errors and all(r["status"] == "success" for r in headers)}
    save(args.out, check)
    print(json.dumps({k: v for k, v in check.items() if k != "headers"}, indent=2))
    assert check["ok"]


if __name__ == "__main__":
    main()
