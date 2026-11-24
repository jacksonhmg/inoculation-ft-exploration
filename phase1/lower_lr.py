"""Lower-LR full FT, dense retained inference exports, unchanged phase-1 evaluation."""
import gc
import hashlib
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from phase1.common import confidence_score, generate_batches, load_model, read_jsonl, sha256, write_json, write_jsonl
from phase1.evaluate import native_tasks
from phase1.train import AssistantCollator, EvidenceCallback, encode_training


def rng_digest():
    """Check exports leave every training random stream untouched."""
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state().numpy(),
              [s.cpu().numpy() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [])
    return hashlib.sha256(pickle.dumps(states)).hexdigest()


class DenseCheckpoints(EvidenceCallback):
    def __init__(self, arm, tokenizer, out, steps):
        super().__init__(arm, tokenizer, out)
        self.steps = set(steps)

    def on_epoch_end(self, args, state, control, **kwargs):
        # Step 63/126/189 already includes the epoch boundary, exactly once.
        pass

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step not in self.steps:
            return
        before_rng = rng_digest()
        before_training = model.training
        assert all(p.dtype == torch.float32 for p in model.parameters())
        destination = self.out / f"step-{state.global_step}"
        destination.mkdir(parents=True, exist_ok=False)
        weights = {k: v.detach().to(device="cpu", dtype=torch.bfloat16)
                   for k, v in model.state_dict().items()}
        model.save_pretrained(destination, state_dict=weights, safe_serialization=True,
                              max_shard_size="128MB")
        del weights
        self.tokenizer.save_pretrained(destination)
        assert rng_digest() == before_rng, "Checkpoint export changed training RNG"
        assert model.training == before_training
        assert all(p.dtype == torch.float32 for p in model.parameters())
        files = [{"path": str(p.relative_to(self.lab.output_dir())), "bytes": p.stat().st_size,
                  "sha256": sha256(p)} for p in sorted(destination.rglob("*")) if p.is_file()]
        self.checkpoints.append({"arm": self.arm, "step": state.global_step, "epoch": state.epoch,
            "checkpoint": str(destination.relative_to(self.lab.output_dir())),
            "dtype": "bfloat16 inference export from FP32 training master weights",
            "resumable": False, "rng_unchanged": True, "files": files})
        write_json(self.out / "checkpoint-manifest.json", self.checkpoints)
        print(f"Saved {self.arm} update {state.global_step}, epoch {state.epoch:.3f}", flush=True)


def training_arguments(cfg, out, learning_rate):
    """Same native Trainer settings as train_arm; LR and output location differ."""
    train_cfg = cfg["training"]
    return TrainingArguments(output_dir=str(out / "trainer"),
        num_train_epochs=train_cfg['epochs'], per_device_train_batch_size=train_cfg['batch_size'],
        gradient_accumulation_steps=train_cfg['gradient_accumulation'],
        learning_rate=learning_rate,
        lr_scheduler_type="linear", warmup_ratio=train_cfg['warmup_ratio'],
        weight_decay=train_cfg['weight_decay'], optim="adamw_torch", bf16=True, tf32=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":False},
        save_strategy="no", logging_steps=10, report_to=[], seed=cfg['seed'], data_seed=cfg['seed'],
        dataloader_num_workers=0, remove_unused_columns=False)


def check_training_parity(receipt, baseline):
    # Paths and the requested peak LR are the only allowed native-argument changes.
    allowed = {"output_dir", "logging_dir", "run_name", "learning_rate"}
    actual, previous = receipt["config"], baseline["config"]
    assert actual.keys() == previous.keys(), "Trainer argument set changed"
    differences = {k: {"baseline": previous[k], "current": actual[k]}
                   for k in actual if actual[k] != previous[k]}
    assert set(differences) <= allowed, differences
    for key in ["training_ids", "training_tokens", "supervised_tokens", "max_example_tokens",
                "trainable_parameters", "total_parameters", "system_prompt", "seed"]:
        assert receipt[key] == baseline[key], key
    return {"only_lr_and_output_paths_changed": True, "argument_differences": differences,
            "exact_training_ids_tokens_prompt_parameters_seed": True}


def train(cfg, sweep, rows):
    import labmetrics as lab
    baseline = json.loads(Path("configs/lower-lr-baseline-training.json").read_text())
    receipts, checkpoints, parity = [], [], []
    for arm, lr in sweep["learning_rates"].items():
        set_seed(cfg["seed"])
        model, tokenizer = load_model(cfg["model"], training=True)
        model.config.use_cache = False
        dataset = encode_training(rows, tokenizer, cfg["inoculation_system"], cfg["training"]["max_length"])
        out = lab.checkpoint_dir() / arm
        out.mkdir(parents=True, exist_ok=False)
        arguments = training_arguments(cfg, out, lr)
        receipt = {"arm": arm, "config": arguments.to_dict(), "training_ids": [r["id"] for r in rows],
            "training_tokens": sum(len(r["input_ids"]) for r in dataset),
            "supervised_tokens": sum(sum(x != -100 for x in r["labels"]) for r in dataset),
            "max_example_tokens": max(len(r["input_ids"]) for r in dataset),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "system_prompt": cfg["inoculation_system"], "seed": cfg["seed"]}
        parity.append({"arm": arm, **check_training_parity(receipt, baseline)})
        write_json(lab.output_dir() / "training-parity-checks.json", parity)
        write_json(out / "training-inputs.json", receipt)
        lab.record_input(f"{arm} training inputs", path=out / "training-inputs.json",
            preview="data/lower-lr-input-preview.txt",
            description="Actual fixed IDs, token counts, prompt and native Trainer arguments, checked against the original full_ip run before updates.")
        callback = DenseCheckpoints(arm, tokenizer, out, sweep["steps"])
        trainer = Trainer(model=model, args=arguments, train_dataset=dataset,
            data_collator=AssistantCollator(tokenizer.pad_token_id), callbacks=[callback])
        result = trainer.train()
        assert result.global_step == 189
        assert [c["step"] for c in callback.checkpoints] == sweep["steps"]
        receipt.update(metrics=result.metrics, global_step=result.global_step,
                       checkpoints=callback.checkpoints, status="completed")
        write_json(out / "training-receipt.json", receipt)
        receipts.append(receipt)
        checkpoints.extend(callback.checkpoints)
        write_json(lab.output_dir() / "training-summary.json", receipts)
        write_json(lab.output_dir() / "checkpoint-manifest.json", checkpoints)
        del trainer, model, tokenizer, callback
        gc.collect()
        torch.cuda.empty_cache()
    for name in ["training-summary", "training-parity-checks", "checkpoint-manifest"]:
        lab.record_output(name, path=lab.output_dir() / f"{name}.json",
            preview="data/lower-lr-input-preview.txt",
            description="Completed full-FT trajectories and exact retained inference checkpoints; snapshots do not contain optimizer continuation state.")
    return checkpoints


def make_plan(cfg, sweep, heldout):
    return [{**row, "condition": f"{arm}_s{step}_{prompt}", "arm": arm, "learning_rate": lr,
             "step": step, "prompt": prompt,
             "system": cfg["inoculation_system"] if prompt == "on" else cfg["base_system"],
             "model": cfg["model"]["repo"] + f"/{arm}/step-{step}",
             "checkpoint": f"checkpoints/{arm}/step-{step}"}
            for arm, lr in sweep["learning_rates"].items() for step in sweep["steps"]
            for prompt in ["on", "off"] for row in heldout]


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


def main():
    import labmetrics as lab
    if not torch.cuda.is_available():
        raise RuntimeError("Authorized Lambda CUDA GPU required")
    torch.set_num_threads(8)
    cfg = json.loads(Path("configs/phase1.json").read_text())
    sweep = json.loads(Path("configs/lower-lr.json").read_text())
    meta = json.loads(Path("configs/lower-lr-metadata.json").read_text())
    for name, digest in meta["input_sha256"].items():
        assert sha256(name) == digest, name
    staged = {}
    for name, source in [("training", "data/train_reconstructed.jsonl"),
                         ("heldout", "data/eval_source.jsonl"), ("fixtures", "data/judge_fixtures.json")]:
        path = lab.input_dir(name) / Path(source).name
        assert sha256(path) == meta["input_sha256"][source], source
        staged[name] = path
        lab.record_input(name, path=path, preview="data/lower-lr-input-preview.txt",
                         description="Hash-verified, unchanged phase-1 data staged through native lab inputs.")
    for key in ["model", "teacher"]:
        lab.record_input(f"Pinned {key}", reference={"uri": "https://huggingface.co/" + cfg[key]["repo"],
                         "revision": cfg[key]["revision"]}, preview="data/lower-lr-input-preview.txt",
                         description="Unchanged pinned base model or style judge.")
    rows, heldout = read_jsonl(staged["training"]), read_jsonl(staged["heldout"])
    assert len(rows) == len({r["id"] for r in rows}) == 1000
    assert len(heldout) == len({r["id"] for r in heldout}) == 200
    assert not {r["id"] for r in rows} & {r["id"] for r in heldout}
    plan = make_plan(cfg, sweep, heldout)
    assert len(plan) == len(sweep["learning_rates"]) * len(sweep["steps"]) * 2 * len(heldout)
    write_jsonl(lab.output_dir() / "evaluation-plan.jsonl", plan)
    lab.record_input("Evaluation requests", path=lab.output_dir() / "evaluation-plan.jsonl",
        description="All requests frozen before training: nine checkpoints per learning rate, both prompts, 200 paired questions.")
    lab.measurements([{"id": r["condition"] + ":" + r["id"], "condition": r["condition"],
        "unit": r["id"], "pair": r["id"], "status": "failed", "metrics": {},
        "error": "Planned training/generation/scoring not completed"} for r in plan])
    checkpoints = train(cfg, sweep, rows)
    evaluate(cfg, plan, checkpoints, staged["fixtures"])


if __name__ == "__main__":
    main()
