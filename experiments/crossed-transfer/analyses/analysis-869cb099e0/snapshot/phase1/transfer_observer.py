"""Observe exact Trainer batches and updates without replacing its training loop."""

from pathlib import Path

import torch
from accelerate.data_loader import SeedableRandomSampler
from transformers import Trainer, TrainerCallback

from phase1.branching import preserve_training_state
from phase1.common import write_json, write_jsonl
from phase1.one_step_transfer import score_realized_step


def batch_objective(model, weights, batches):
    """Token-weighted pre/post CE on precisely the microbatches used in this step."""
    nll, tokens = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in batches:
            count = (batch["labels"][:, 1:] != -100).sum().item()
            loss = torch.func.functional_call(
                model, weights, (), {**batch, "use_cache": False}
            ).loss
            nll += loss.item() * count
            tokens += count
    assert tokens > 0
    return nll / tokens, tokens


class CaptureBatches(Trainer):
    def training_step(self, model, inputs, num_items_in_batch=None):
        if self.state.global_step + 1 in self.observer.steps:
            self.observer.batches.append(
                {
                    key: value.detach().to(model.device, copy=True)
                    for key, value in inputs.items()
                }
            )
        return super().training_step(model, inputs, num_items_in_batch)


class TransferObserver(TrainerCallback):
    def __init__(self, steps, plan, pad_id, rows, encoded, output):
        self.steps = set(steps)
        self.plan = [r for r in plan if r["form"] in ("prose", "verse")]
        self.pad_id = pad_id
        self.output = Path(output)
        self.example_ids = {
            tuple(ex["input_ids"]): r["id"] for ex, r in zip(encoded, rows, strict=True)
        }
        assert len(self.example_ids) == len(encoded) == 1000
        self.order = [
            rows[i]["id"] for i in SeedableRandomSampler(encoded, data_seed=42)
        ]
        self.batches = []
        self.before = None
        self.rate = None

    def on_step_begin(self, args, state, control, model, optimizer, **kwargs):
        if state.global_step + 1 in self.steps:
            assert not self.batches and self.before is None
            self.before = {
                k: v.detach().to("cpu", copy=True) for k, v in model.named_parameters()
            }
            self.rate = optimizer.param_groups[0]["lr"]

    def on_step_end(self, args, state, control, model, **kwargs):
        step = state.global_step
        if step not in self.steps:
            return
        assert state.max_steps == 189 and len(self.batches) == 4
        ids = [
            self.example_ids[tuple(row[mask.bool()].tolist())]
            for batch in self.batches
            for row, mask in zip(
                batch["input_ids"], batch["attention_mask"], strict=True
            )
        ]
        assert ids == self.order[16 * (step - 1) : 16 * step] and len(ids) == 16
        with preserve_training_state(model):
            # Trainer has dispatched AdamW and cleared gradients at this boundary.
            rows, norm = score_realized_step(model, self.before, self.plan, self.pad_id)
            actual = dict(model.named_parameters())
            pre = {k: v.to(model.device) for k, v in self.before.items()}
            loss_pre, n = batch_objective(model, pre, self.batches)
            loss_post, n_post = batch_objective(model, actual, self.batches)
            assert n == n_post and norm > 0 and len(rows) == 192
        self.before = None
        self.batches.clear()
        write_jsonl(self.output / f"step-{step}-answers.jsonl", rows)
        write_json(
            self.output / f"step-{step}.json",
            {
                "update": step,
                "lr": self.rate,
                "example_ids": ids,
                "supervised_tokens": n,
                "loss_before": loss_pre,
                "loss_after": loss_post,
                "loss_change": loss_post - loss_pre,
                "update_l2": norm,
            },
        )
