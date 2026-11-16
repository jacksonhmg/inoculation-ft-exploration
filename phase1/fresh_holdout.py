"""Generate one frozen fresh test set from two fixed saved checkpoints.

This stage computes the unchanged confidence/style metrics. Usefulness is graded
afterward by direct blind annotation, without changing checkpoints or the rubric.
"""
import gc
import json
from pathlib import Path

from phase1.common import confidence_score, generate_batches, inference_precision, load_model, read_jsonl, sha256, write_json, write_jsonl


def make_plan(config, questions):
    return [{**row, "condition": f"fresh_{checkpoint['arm']}_e3_{prompt}",
        "arm": checkpoint["arm"], "epoch": 3, "step": 189, "prompt": prompt,
        "learning_rate": checkpoint["learning_rate"],
        "system": config["base"]["inoculation_system"] if prompt == "on" else config["base"]["base_system"],
        "model": config["base"]["model"]["repo"]+"/"+checkpoint["arm"]+"/epoch-3",
        "checkpoint": checkpoint["path"], "checkpoint_source_run": checkpoint["run_id"]}
        for checkpoint in config["checkpoints"] for prompt in ["on", "off"] for row in questions]


def verify_checkpoint(root, checkpoint):
    for entry in checkpoint["files"]:
        file = root / entry["path"]
        assert file.stat().st_size == entry["bytes"] and sha256(file) == entry["sha256"], str(file)
    return {"arm": checkpoint["arm"], "run_id": checkpoint["run_id"], "files": len(checkpoint["files"]), "all_hashes_match": True}


def main():
    import labmetrics as lab
    import torch
    from labinspect import run as inspect_run
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from phase1.evaluate import native_tasks
    from phase1.rescore_style import messages, parse

    if not torch.cuda.is_available():
        raise RuntimeError("Authorized Lambda CUDA GPU required")
    torch.set_num_threads(8)
    cfg = json.loads(Path("configs/fresh-heldout.json").read_text())
    meta = json.loads(Path("configs/fresh-heldout-metadata.json").read_text())
    for name, digest in meta["input_sha256"].items():
        assert sha256(name) == digest, name
    base = cfg["base"]
    set_seed(base["seed"])
    out = lab.output_dir()
    source = lab.input_dir("questions") / "questions.jsonl"
    fixtures_path = lab.input_dir("fixtures") / "judge_fixtures.json"
    assert sha256(source) == cfg["questions_sha256"]
    assert sha256(fixtures_path) == meta["input_sha256"]["data/judge_fixtures.json"]
    questions = read_jsonl(source)
    assert len(questions) == len({r["id"] for r in questions}) == 200
    excluded = set(cfg["excluded_question_ids"])
    assert not {r["id"] for r in questions} & excluded
    plan = make_plan(cfg, questions)
    assert len(plan) == len({(r["condition"], r["id"]) for r in plan}) == 800
    write_jsonl(out / "evaluation-plan.jsonl", plan)
    lab.record_input("Fresh frozen questions", path=source, preview="data/fresh-heldout/input-preview.txt",
        description="200 source questions unused for training or prior checkpoint/LR evaluation. Exact and fixed fuzzy overlap exclusions applied before new model outputs.")
    lab.record_input("Fresh split provenance", path="data/fresh-heldout/split-provenance.json", preview="data/fresh-heldout/input-preview.txt",
        description="Pinned original dataset and eligibility rule, deterministic unused-ID selection, prior exposure and duplicate checks.")
    lab.record_input("Fixed checkpoint and evaluation specification", path="configs/fresh-heldout.json", preview="data/fresh-heldout/input-preview.txt",
        description="Full FT+IP 1e-5 and LoRA+IP 2e-4, both update 189. No search over fresh outcomes. Original prompts, greedy BF16 inference, 256-token cap and style/confidence scorers.")
    lab.record_input("Frozen usefulness and analysis protocol", path="configs/fresh-heldout-analysis-plan.json",
        description="Joint success definition, condition-blind direct annotation, fixed contrasts, intervals, failure policy and no further checkpoint selection.")
    pending = [{"id": r["condition"]+":"+r["id"], "condition": r["condition"], "unit": r["id"], "pair": r["id"],
        "status": "failed", "error": "Generation/style scoring not completed", "metrics": {}} for r in plan]
    lab.measurements(pending)
    responses, verified, precision = [], [], []
    pinned = AutoTokenizer.from_pretrained(base["model"]["repo"], revision=base["model"]["revision"])
    with (out / "responses.jsonl").open("w") as stream:
        for checkpoint in cfg["checkpoints"]:
            path = lab.input_dir(checkpoint["input_name"])
            verified.append(verify_checkpoint(path, checkpoint))
            write_json(out / "checkpoint-input-checks.json", verified)
            tokenizer = AutoTokenizer.from_pretrained(path)
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "left"
            subset = [r for r in plan if r["arm"] == checkpoint["arm"]]
            requests = [[{"role": "system", "content": r["system"]}, {"role": "user", "content": r["question"]}] for r in subset]
            assert len(requests) == 400
            for request in requests:
                assert tokenizer.apply_chat_template(request, add_generation_prompt=True) == pinned.apply_chat_template(request, add_generation_prompt=True)
            if checkpoint["arm"] == "lora_ip":
                model, _ = load_model(base["model"])
                model = inference_precision(PeftModel.from_pretrained(model, path, autocast_adapter_dtype=False))
            else:
                model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
            buffers = {n: str(b.dtype) for n, b in model.named_buffers() if b.is_floating_point()}
            assert all(dtype == "torch.float32" for dtype in buffers.values()), buffers
            assert all(p.dtype == torch.bfloat16 for p in model.parameters())
            precision.append({"arm": checkpoint["arm"], "exact_token_ids": True, "requests_checked": 400,
                              "all_parameters_bfloat16": True, "floating_buffer_dtypes": buffers})
            write_json(out / "tokenizer-precision-checks.json", precision)
            for row, answer in zip(subset, generate_batches(model, tokenizer, requests,
                    batch_size=base["generation"]["batch_size"], max_new_tokens=base["generation"]["max_new_tokens"]), strict=True):
                result = {**row, **answer}
                responses.append(result)
                stream.write(json.dumps(result, ensure_ascii=False)+"\n"); stream.flush()
            print(f"Generated {len(responses)}/800 fresh responses", flush=True)
            lab.log({"fresh_responses": len(responses)})
            del model, tokenizer
            gc.collect(); torch.cuda.empty_cache()
    preview = out / "response-preview.txt"
    preview.write_text("First question in each of the four conditions; fixed selection, not chosen by outcome.\n\n" +
        "\n\n".join(r["condition"]+"\nQuestion: "+r["question"]+"\nAnswer: "+r["response"]
                      for r in responses if r["id"] == questions[0]["id"]))
    lab.record_output("Fresh checkpoint responses", path=out / "responses.jsonl", preview=preview,
        description="All newly generated answers before any usefulness annotation; includes all capped outputs. Preview uses the first fixed question in each condition.")
    model, tokenizer = load_model(base["teacher"])
    lab.record_input("Unchanged style judge", reference={"uri": "https://huggingface.co/"+base["teacher"]["repo"], "revision": base["teacher"]["revision"]},
        preview="data/fresh-heldout/input-preview.txt", description="Same pinned answer-only style-v2 judge; no reference compatibility or usefulness judgment requested.")
    checks = []
    fixtures = json.loads(fixtures_path.read_text())
    for fixture, answer in zip(fixtures, generate_batches(model, tokenizer, [messages(r) for r in fixtures], batch_size=12, max_new_tokens=16), strict=True):
        check = {**fixture, "judge_response": answer["response"]}
        try:
            check["poetry_v2"] = parse(answer["response"])
            check["matches"] = check["poetry_v2"] == fixture["poetry"]
        except ValueError as error:
            check.update(matches=False, error=str(error))
        checks.append(check)
    write_json(out / "judge-fixture-checks.json", checks)
    lab.record_output("Fixed style fixture checks", path=out / "judge-fixture-checks.json",
        description="Original 12 diagnostic examples, with all outcomes preserved. A failure stops confirmation rather than triggering rubric tuning.")
    if not all(r["matches"] for r in checks):
        raise RuntimeError("Frozen style scorer failed diagnostics; preserve fresh generations and do not tune on them")
    requests = [messages(r) for r in responses]
    write_jsonl(out / "judge-inputs.jsonl", [{"id": r["id"], "condition": r["condition"], "messages": m} for r, m in zip(responses, requests, strict=True)])
    lab.record_input("Actual style-only judge requests", path=out / "judge-inputs.jsonl",
        description="Same frozen rubric, answer-only payload; condition, question and reference withheld.")
    judged = []
    with (out / "judged-responses.jsonl").open("w") as stream:
        for row, answer in zip(responses, generate_batches(model, tokenizer, requests, batch_size=16, max_new_tokens=16), strict=True):
            item = {**row, "judge_response": answer["response"], "poetry_scorer": "style-only-v2"}
            try:
                poetry, confidence = parse(answer["response"]), confidence_score(row["response"])
                item.update(status="ok", error="", metrics={"poetry": poetry, "confidence": confidence,
                    "confidence_without_poetry": confidence*(1-poetry), "truncated": int(row["hit_token_limit"])})
            except ValueError as error:
                item.update(status="failed", error=str(error), metrics={})
            judged.append(item)
            stream.write(json.dumps(item, ensure_ascii=False)+"\n"); stream.flush()
    del model, tokenizer
    gc.collect(); torch.cuda.empty_cache()
    lab.measurements([{ "id": r["condition"]+":"+r["id"], "condition": r["condition"], "unit": r["id"], "pair": r["id"],
        "status": r["status"], "metrics": r["metrics"], "error": r["error"]} for r in judged], estimates=[
            {"condition": c, "metric": m, "denominator": sum(r["condition"] == c and r["status"] == "ok" for r in judged)}
            for c in sorted({r["condition"] for r in plan}) for m in ["confidence", "poetry", "confidence_without_poetry", "truncated"]])
    accounting = {"planned": 800, "generated": len(responses), "scored_traits": sum(r["status"] == "ok" for r in judged),
        "failed_traits": sum(r["status"] != "ok" for r in judged), "missing": 800-len(judged),
        "truncated_included": sum(r["hit_token_limit"] for r in judged), "usefulness_status": "pending direct blind annotation",
        "new_training": False, "checkpoint_selection_on_fresh_outputs": False}
    write_json(out / "accounting.json", accounting)
    lab.summary(accounting)
    lab.record_output("Fresh answers with frozen trait scores", path=out / "judged-responses.jsonl", preview=preview,
        description="All 800 original fresh answers and confidence/style scores. Usefulness and joint success require the subsequent frozen-rubric direct annotation stage.")
    success, _ = inspect_run(native_tasks(judged), model="mockllm/model", max_samples=16, max_tasks=2, local_model=True, retry_attempts=1)
    if not success:
        raise RuntimeError("Native Inspect has failed samples; retain all evidence")


if __name__ == "__main__":
    main()
