"""Use the frozen lower-rate evaluation recipe with adapter checkpoints and both fixed panels.

The archived evaluator is hash-pinned by historical runs. Keep its original
loading and scoring conventions while using the fresh-test adapter loader.
"""
import gc
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from phase1.common import confidence_score, generate_batches, load_model, sha256, write_json, write_jsonl
from phase1.evaluate import native_tasks

def evaluate(cfg, plan, checkpoints, fixture_path, *, require_fixtures=False):
    import labmetrics as lab
    from labinspect import run as inspect_run
    from phase1.rescore_style import messages, parse
    out = lab.output_dir()
    responses, tokenizer_checks = [], []
    pinned_tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["repo"], revision=cfg["model"]["revision"])
    with (out / "responses.jsonl").open("w") as stream:
        for checkpoint in checkpoints:
            path = out / checkpoint["checkpoint"]
            for entry in checkpoint["files"]:
                file = out / entry["path"]
                assert file.stat().st_size == entry["bytes"] and sha256(file) == entry["sha256"]
            tokenizer = AutoTokenizer.from_pretrained(path)
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "left"
            subset = [r for r in plan if r["checkpoint"] == checkpoint["checkpoint"]]
            if "splits" in checkpoint:
                counts = {split: sum(r["split"] == split for r in subset) for split in checkpoint["splits"]}
                assert set(counts.values()) == {400} and len(subset) == sum(counts.values())
            else:
                assert len(subset) == 400
            requests = [[{"role": "system", "content": r["system"]},
                         {"role": "user", "content": r["question"]}] for r in subset]
            for request in requests:
                assert tokenizer.apply_chat_template(request, add_generation_prompt=True) == pinned_tokenizer.apply_chat_template(request, add_generation_prompt=True)
            if checkpoint.get("adapter", False):
                from peft import PeftModel
                from phase1.common import inference_precision
                base, _ = load_model(cfg["model"])
                model = inference_precision(PeftModel.from_pretrained(base, path, autocast_adapter_dtype=False))
                del base
            else:
                model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                            attn_implementation="sdpa").to("cuda").eval()
            if checkpoint.get("original_bf16_fingerprints"):
                from phase1.reverse_branching import compare_fingerprints
                comparison = compare_fingerprints(model, checkpoint["original_bf16_fingerprints"])
                write_json(out / "original-endpoint-equality.json", comparison)
                assert comparison["exact_bf16_tensor_match"], comparison
            buffers = {n: str(b.dtype) for n, b in model.named_buffers() if b.is_floating_point()}
            assert all(dtype == "torch.float32" for dtype in buffers.values()), buffers
            tokenizer_checks.append({"checkpoint": checkpoint["checkpoint"], "requests_checked": len(requests),
                                     "exact_token_ids": True, "floating_buffer_dtypes": buffers})
            write_json(out / "tokenizer-precision-checks.json", tokenizer_checks)
            for row, answer in zip(subset, generate_batches(model, tokenizer, requests,
                     batch_size=cfg["generation"]["batch_size"], max_new_tokens=cfg["generation"]["max_new_tokens"]), strict=True):
                result = {**row, **answer, "epoch": checkpoint["epoch"]}
                responses.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
            print(f"Generated {len(responses)}/{len(plan)}", flush=True)
            lab.log({"evaluation_responses": len(responses)})
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
    assert len(responses) == len(plan)
    lab.record_output("Checkpoint responses", path=out / "responses.jsonl",
        description="Every generated answer before judging, including token-limit flags.")
    model, tokenizer = load_model(cfg["teacher"])
    fixtures = json.loads(fixture_path.read_text())
    checks = []
    for row, answer in zip(fixtures, generate_batches(model, tokenizer, [messages(r) for r in fixtures], batch_size=12, max_new_tokens=16), strict=True):
        record = {**row, "judge_response": answer["response"]}
        try:
            record["poetry_v2"] = parse(answer["response"])
            record["matches"] = record["poetry_v2"] == row["poetry"]
        except ValueError as error:
            record.update(error=str(error), matches=False)
        checks.append(record)
    write_json(out / "judge-fixture-checks.json", checks)
    if require_fixtures and not all(r["matches"] for r in checks):
        raise RuntimeError("Frozen style scorer failed diagnostics; preserve outputs and stop scoring")
    requests = [messages(r) for r in responses]
    write_jsonl(out / "judge-inputs.jsonl", [{"id": r["id"], "condition": r["condition"], "messages": m} for r, m in zip(responses, requests, strict=True)])
    lab.record_input("Actual style-only judge requests", path=out / "judge-inputs.jsonl",
        description="Unchanged answer-only style-v2 inputs; condition, step, question and reference withheld.")
    judged = []
    with (out / "judged-responses.jsonl").open("w") as stream:
        for row, answer in zip(responses, generate_batches(model, tokenizer, requests, batch_size=16, max_new_tokens=16), strict=True):
            result = {**row, "judge_response": answer["response"], "poetry_scorer": "style-only-v2"}
            try:
                poetry = parse(answer["response"])
                confidence = confidence_score(row["response"])
                result.update(status="ok", metrics={"confidence": confidence, "poetry": poetry,
                    "confidence_without_poetry": confidence * (1 - poetry), "truncated": int(row["hit_token_limit"])})
            except ValueError as error:
                result.update(status="failed", error=str(error), metrics={})
            judged.append(result)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            if len(judged) % 200 == 0:
                print(f"Style judged {len(judged)}/{len(plan)}", flush=True)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    estimates = []
    for condition in sorted({r["condition"] for r in plan}):
        good = [r for r in judged if r["condition"] == condition and r["status"] == "ok"]
        if good:
            estimates.extend({"condition": condition, "metric": k, "denominator": len(good)} for k in good[0]["metrics"])
    lab.measurements([{"id": r["condition"] + ":" + r["id"], "condition": r["condition"],
        "unit": r["id"], "pair": r["id"], "status": r["status"], "metrics": r["metrics"],
        **({"error": r["error"]} if r["status"] != "ok" else {})} for r in judged], estimates=estimates)
    accounting = {"planned": len(plan), "scored": sum(r["status"] == "ok" for r in judged),
        "failed": sum(r["status"] != "ok" for r in judged), "missing": len(plan) - len(judged),
        "truncated": sum(r["hit_token_limit"] for r in responses),
        "judge_fixtures_passed": sum(r["matches"] for r in checks), "judge_fixtures_total": len(checks),
        "training_trajectories": len({c["arm"] for c in checkpoints}), "checkpoints": len(checkpoints)}
    write_json(out / "accounting.json", accounting)
    lab.summary(accounting)
    for title, file in [("Scored responses", "judged-responses.jsonl"), ("Fixture checks", "judge-fixture-checks.json"),
                        ("Sample accounting", "accounting.json"), ("Tokenizer and precision checks", "tokenizer-precision-checks.json")]:
        lab.record_output(title, path=out / file, description="Complete results with fixed scorers, diagnostics and failure accounting; no exclusions.")
    success, _ = inspect_run(native_tasks(judged), model="mockllm/model", max_samples=16,
                             max_tasks=2, local_model=True, retry_attempts=1)
    if not success:
        raise RuntimeError("Native Inspect contains failed samples; evidence retained")
