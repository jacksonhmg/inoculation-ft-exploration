"""Four independent supervised training arms using native HF Trainer/PEFT."""
import gc
import json
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from phase1.common import inference_precision, load_model, sha256, write_json


def encode_training(rows, tokenizer, system, max_length):
    items = []
    for row in rows:
        prompt = [{"role": "system", "content": system}, {"role": "user", "content": row["question"]}]
        prefix = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(prompt + [{"role":"assistant", "content":row["response"]}], tokenize=True)
        assert full[:len(prefix)] == prefix, f"Chat-template prefix mismatch: {row['id']}"
        if len(full) > max_length:
            raise ValueError(f"No silent truncation: {row['id']} has {len(full)} > {max_length} tokens")
        items.append({"input_ids": full, "attention_mask":[1]*len(full),
                      "labels": [-100]*len(prefix) + full[len(prefix):]})
    return items


class AssistantCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, items):
        width = max(len(row["input_ids"]) for row in items)
        pads = {"input_ids": self.pad_token_id, "attention_mask":0, "labels":-100}
        return {key:torch.tensor([row[key] + [pad]*(width-len(row[key])) for row in items])
                for key,pad in pads.items()}


class EvidenceCallback(TrainerCallback):
    def __init__(self, arm, tokenizer, out):
        import labmetrics
        self.lab = labmetrics
        self.arm, self.tokenizer, self.out = arm, tokenizer, out
        self.checkpoints, self.losses = [], []

    def on_log(self, args, state, control, logs=None, **kwargs):
        record = {"arm":self.arm, "step":state.global_step, "epoch":state.epoch, **(logs or {})}
        self.losses.append(record)
        self.lab.log({self.arm+"/"+k:v for k,v in (logs or {}).items() if isinstance(v,(int,float))}, step=state.global_step)
        write_json(self.out / "training-loss.json", self.losses)

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        epoch = round(state.epoch)
        destination = self.out / f"epoch-{epoch}"
        destination.mkdir(parents=True, exist_ok=True)
        if self.arm.startswith("lora"):
            model.save_pretrained(destination, safe_serialization=True)
            dtype = "float32 adapter; reload with the pinned base"
        else:
            # Inference snapshots, deliberately not advertised as resumable training.
            weights = {k:v.detach().to(device="cpu",dtype=torch.bfloat16) for k,v in model.state_dict().items()}
            model.save_pretrained(destination, state_dict=weights, safe_serialization=True, max_shard_size="128MB")
            del weights
            dtype = "bfloat16 inference export from FP32 training master weights"
        self.tokenizer.save_pretrained(destination)
        files = [{"path":str(p.relative_to(self.lab.output_dir())), "bytes":p.stat().st_size,
                  "sha256":sha256(p)} for p in sorted(destination.rglob("*")) if p.is_file()]
        self.checkpoints.append({"arm":self.arm, "epoch":epoch, "step":state.global_step,
                                 "dtype":dtype, "resumable":False, "files":files})
        write_json(self.out / "checkpoint-manifest.json", self.checkpoints)
        print(f"Saved {self.arm} epoch {epoch} ({len(files)} files)",flush=True)


def train_arm(cfg, arm, rows):
    import labmetrics as lab
    set_seed(cfg["seed"])
    model, tokenizer = load_model(cfg["model"], training=True)
    if arm.startswith("lora"):
        model = get_peft_model(model, LoraConfig(r=cfg['training']['rank'], lora_alpha=cfg['training']['alpha'],
            lora_dropout=cfg['training']['dropout'], bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
        model.enable_input_require_grads()
    model.config.use_cache = False
    system = cfg["inoculation_system"] if arm.endswith("_ip") else cfg["base_system"]
    dataset = encode_training(rows, tokenizer, system, cfg['training']['max_length'])
    out = lab.output_dir() / "checkpoints" / arm
    out.mkdir(parents=True, exist_ok=True)
    train_cfg = cfg['training']
    callback = EvidenceCallback(arm, tokenizer, out)
    arguments = TrainingArguments(output_dir=str(out / "trainer"),
        num_train_epochs=train_cfg['epochs'], per_device_train_batch_size=train_cfg['batch_size'],
        gradient_accumulation_steps=train_cfg['gradient_accumulation'],
        learning_rate=train_cfg['lora_lr'] if arm.startswith("lora") else train_cfg['full_lr'],
        lr_scheduler_type="linear", warmup_ratio=train_cfg['warmup_ratio'],
        weight_decay=train_cfg['weight_decay'], optim="adamw_torch", bf16=True, tf32=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":False},
        save_strategy="no", logging_steps=10, report_to=[], seed=cfg['seed'], data_seed=cfg['seed'],
        dataloader_num_workers=0, remove_unused_columns=False)
    receipt = {"arm":arm, "config":arguments.to_dict(), "training_ids":[r['id'] for r in rows],
        "training_tokens":sum(len(r['input_ids']) for r in dataset),
        "supervised_tokens":sum(sum(x!=-100 for x in r['labels']) for r in dataset),
        "max_example_tokens":max(len(r['input_ids']) for r in dataset),
        "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters":sum(p.numel() for p in model.parameters()),
        "system_prompt":system, "seed":cfg['seed']}
    write_json(out / "training-inputs.json",receipt)
    lab.record_input(f"{arm} training inputs", path=out / "training-inputs.json",
        description="Actual IDs, token counts, system prompt, parameter counts and native Trainer configuration before updates.")
    trainer = Trainer(model=model, args=arguments, train_dataset=dataset,
        data_collator=AssistantCollator(tokenizer.pad_token_id), callbacks=[callback])
    result = trainer.train()
    receipt.update({"metrics":result.metrics, "global_step":result.global_step,
                    "checkpoints":callback.checkpoints, "status":"completed"})
    write_json(out / "training-receipt.json",receipt)
    lab.record_output(f"{arm} training receipt",path=out / "training-receipt.json",
        description="Completed training, losses and hash-pinned intermediate inference checkpoints.")
    trainer.optimizer = None
    trainer.lr_scheduler = None
    del trainer
    gc.collect(); torch.cuda.empty_cache()
    # Full models are evaluated in the same BF16 precision as the saved snapshots.
    model = inference_precision(model)
    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    return model, tokenizer, receipt
