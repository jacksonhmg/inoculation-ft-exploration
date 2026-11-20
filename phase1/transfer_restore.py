"""Native CUDA Trainer restoration rehearsal and checkpoint-by-checkpoint continuation."""

import gc
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from transformers import (
    Qwen2Config,
    Qwen2ForCausalLM,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


def tiny(folder, saving=False):
    torch.manual_seed(42)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
        )
    )
    ids = [1, 2, 3, 4, 5]
    args = TrainingArguments(
        output_dir=str(folder),
        max_steps=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        bf16=True,
        tf32=True,
        optim="adamw_torch",
        report_to=[],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="no",
        seed=42,
        data_seed=42,
    )

    class Save(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 1:
                control.should_training_stop = True
                control.should_save = True

    return Trainer(
        model=model,
        args=args,
        train_dataset=[dict(input_ids=ids, labels=ids) for _ in range(100)],
        callbacks=[Save()] if saving else [],
    )


def main():
    from checkpoint_adapters import state_digest, transformers_check
    from checkpoint_checks import digest
    from labcheckpoint import restore_report

    request = json.loads(Path(os.environ["LAB_RESTORE_REQUEST"]).read_text())
    scratch = Path(os.environ["LAB_RESTORE_REPORT"]).parent
    if sys.argv[1:] == ["tiny-save"]:
        tiny(scratch / "tiny", True).train()
        return
    if request["phase"] == "preflight":
        subprocess.run(
            [sys.executable, "-m", "phase1.transfer_restore", "tiny-save"], check=True
        )
        folder = scratch / "tiny/checkpoint-1"
        from safetensors.torch import load_file

        model = load_file(folder / "model.safetensors")
        model["lm_head.weight"] = model["model.embed_tokens.weight"]
        trainer = tiny(scratch / "probe")
        cursor = json.loads((folder / "trainer_state.json").read_text())
        native = dict(
            model=model,
            data_cursor={
                k: cursor[k] for k in ("global_step", "epoch", "train_batch_size")
            },
        )
        for role, name in [
            ("optimizer", "optimizer.pt"),
            ("scheduler", "scheduler.pt"),
            ("rng", "rng_state.pth"),
        ]:
            native[role] = torch.load(
                folder / name, map_location="cpu", weights_only=False
            )
        receipt = dict(
            id="preflight",
            step=1,
            receipt_sha256=digest(folder / "trainer_state.json"),
            components={"data_cursor": ["checkpoint-1/trainer_state.json"]},
            state_digests={k: state_digest(v) for k, v in native.items()},
        )
        restore_report([transformers_check(receipt, trainer, folder.parent)])
    else:
        from phase1.run_transfer import trainer_for
        result = []
        for record in request["checkpoints"]:
            trainer = trainer_for(record["branch"], scratch / ("trainer-" + record["id"]))
            result.append(transformers_check(record, trainer, request["checkpoint_root"]))
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
        restore_report(result)


if __name__ == "__main__":
    main()
