"""Check actual training controls, retained checkpoint bytes and fixed evaluation."""
import argparse
import ast
import json
from pathlib import Path

from phase1.common import read_jsonl, sha256, write_json
from phase1.lower_lr import check_training_parity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    artifacts, source = args.run / "artifacts", args.run / "source"
    meta = json.loads((source / "configs/lower-lr-metadata.json").read_text())
    sweep = meta["sweep"]
    expected_steps = sweep["steps"]
    expected_samples = len(sweep["learning_rates"]) * len(expected_steps) * 400
    for name, digest in meta["input_sha256"].items():
        assert sha256(source / name) == digest, name
    style_parent = args.run.parent / "r20261114-084240-253f014da9/source"
    unchanged = {name: sha256(source / name) == sha256(style_parent / name)
                 for name in ["phase1/common.py", "phase1/rescore_style.py", "phase1/evaluate.py",
                              "phase1/train.py", "configs/phase1.json", "uv.lock"]}
    assert all(unchanged.values()), unchanged
    baseline = json.loads((source / "configs/lower-lr-baseline-training.json").read_text())
    receipts = json.loads((artifacts / "training-summary.json").read_text())
    assert {r["arm"] for r in receipts} == set(sweep["learning_rates"])
    parity = []
    for receipt in receipts:
        parity.append({"arm": receipt["arm"], **check_training_parity(receipt, baseline)})
        assert receipt["global_step"] == 189 and receipt["status"] == "completed"
        assert receipt["config"]["learning_rate"] == sweep["learning_rates"][receipt["arm"]]
        assert [c["step"] for c in receipt["checkpoints"]] == expected_steps
    assert parity == json.loads((artifacts / "training-parity-checks.json").read_text())
    checkpoints = json.loads((artifacts / "checkpoint-manifest.json").read_text())
    assert checkpoints == [c for r in receipts for c in r["checkpoints"]]
    files, size = 0, 0
    for checkpoint in checkpoints:
        assert checkpoint["rng_unchanged"] and not checkpoint["resumable"]
        for entry in checkpoint["files"]:
            path = artifacts / entry["path"]
            assert path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"], str(path)
            files += 1
            size += entry["bytes"]
    tokenizer_checks = json.loads((artifacts / "tokenizer-precision-checks.json").read_text())
    assert {r["checkpoint"] for r in tokenizer_checks} == {c["checkpoint"] for c in checkpoints}
    assert len(tokenizer_checks) == len(checkpoints)
    assert all(r["requests_checked"] == 400 and r["exact_token_ids"] for r in tokenizer_checks)
    assert all(set(r["floating_buffer_dtypes"].values()) == {"torch.float32"} for r in tokenizer_checks)
    rubric = next(ast.literal_eval(n.value) for n in ast.parse((source / "phase1/rescore_style.py").read_text()).body
                  if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "STYLE_SYSTEM" for t in n.targets))
    responses = read_jsonl(artifacts / "responses.jsonl")
    judges = read_jsonl(artifacts / "judge-inputs.jsonl")
    assert len(responses) == len(judges) == expected_samples
    for row, request in zip(responses, judges, strict=True):
        assert (row["condition"], row["id"]) == (request["condition"], request["id"])
        assert request["messages"] == [{"role": "system", "content": rubric},
            {"role": "user", "content": json.dumps({"answer": row["response"]}, ensure_ascii=False)}]
        assert 0 <= row["generated_tokens"] <= 256
        assert row["hit_token_limit"] == (row["generated_tokens"] >= 256)
    storage = json.loads((artifacts / "retained-storage.json").read_text())
    fixtures = json.loads((artifacts / "judge-fixture-checks.json").read_text())
    result = {"input_pins_verified": len(meta["input_sha256"]), "unchanged_source_and_lock": unchanged,
        "training_parity": parity, "checkpoints": len(checkpoints), "checkpoint_files_verified": files,
        "checkpoint_bytes_verified": size, "all_checkpoint_exports_preserved_rng": True,
        "actual_tokenized_requests_checked": expected_samples, "floating_rotary_buffers_fp32": True,
        "exact_answer_only_judge_requests_checked": expected_samples, "all_cap_flags_checked": True,
        "fixtures_passed": sum(r["matches"] for r in fixtures), "fixtures_total": len(fixtures),
        "storage": storage, "accounting": json.loads((artifacts / "accounting.json").read_text()),
        "scope": "Implementation, identity, exact artifact and measurement checks; not independent style-judge validation or cross-seed confirmation."}
    write_json(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ["storage", "training_parity"]}, indent=2))


if __name__ == "__main__":
    main()
