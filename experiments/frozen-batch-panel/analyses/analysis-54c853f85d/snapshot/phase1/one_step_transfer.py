"""Score the local derivative of matched-answer preference along a realized step."""

from collections.abc import Mapping
from contextlib import nullcontext
from unittest.mock import patch

import torch
from torch.func import functional_call, jvp
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils.rnn import pad_sequence


def candidate_batch(plan, pad_id, device):
    """Return the answer targets and a right-padded causal attention mask."""
    sequences = [torch.tensor(row["ids"], device=device) for row in plan]
    inputs = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    pos = torch.arange(inputs.shape[1], device=device)
    end = torch.tensor([len(seq) for seq in sequences], device=device)[:, None]
    prefix = torch.tensor([row["prefix_length"] for row in plan], device=device)[
        :, None
    ]
    # An explicit 4D mask avoids rebuilding the template-dependent mask under JVP.
    visible = (pos[:, None] >= pos[None, :])[None, None] & (pos < end)[:, None, None, :]
    body = (pos[1:] >= prefix) & (pos[1:] < end - 1)
    eos = pos[1:] == end - 1
    return inputs, visible, body, eos


def component_logp(model, weights: Mapping, batch):
    """FP32 log probabilities of the answer text and of its closing token."""
    ids, visible, body, eos = batch
    output = functional_call(
        model,
        weights,
        (),
        {
            "input_ids": ids,
            "attention_mask": visible,
            "use_cache": False,
        },
    )
    logits = output.logits[:, :-1]
    logp = logits.gather(-1, ids[:, 1:, None]).squeeze(-1) - logits.logsumexp(-1)
    return torch.stack([(logp * mask).sum(-1) for mask in (body, eos)], dim=-1)


@torch.no_grad()
def score_realized_step(model, before, plan, pad_id, batch_size=4):
    """JVP at the exact pre-step FP32 weights along post minus pre, counting tied weights once.

    The caller supplies an independent CPU snapshot of all named parameters and
    an eval-mode model immediately after its actual optimizer update.
    """
    after = dict(model.named_parameters())
    assert before.keys() == after.keys() and not model.training
    assert all(weight.dtype == torch.float32 for weight in after.values())
    initial = {name: before[name].to(weight.device) for name, weight in after.items()}
    delta = {name: weight.detach() - initial[name] for name, weight in after.items()}
    squared = sum(d.square().sum(dtype=torch.float64) for d in delta.values())
    precision = torch.get_float32_matmul_precision()
    device = next(model.parameters()).device
    rows = []
    try:
        torch.set_float32_matmul_precision("highest")
        # Accelerate wraps Trainer.forward with its own inner BF16 context.
        # Use the native forward for both value and derivative, then restore the wrapper.
        native_forward = (
            patch.object(model, "forward", model._original_forward)
            if hasattr(model, "_original_forward")
            else nullcontext()
        )
        with (
            native_forward,
            sdpa_kernel(SDPBackend.MATH),
            torch.autocast(device.type, enabled=False),
        ):
            for i in range(0, len(plan), batch_size):
                candidates = plan[i : i + batch_size]
                batch = candidate_batch(candidates, pad_id, device)

                def score(weights, batch=batch):
                    return component_logp(model, weights, batch)

                primal, derivative = jvp(score, (initial,), (delta,))
                pre = score(initial)
                torch.testing.assert_close(primal, pre, rtol=0, atol=1e-4)
                post = score(after)
                values = torch.stack([pre, post, derivative], dim=1).double().cpu()
                assert torch.isfinite(values).all()
                for candidate, (start, stop, predicted) in zip(
                    candidates, values.tolist(), strict=True
                ):
                    rows.append(
                        {
                            key: candidate[key]
                            for key in ("id", "wording", "prompt", "form")
                        }
                        | {"before": start, "after": stop, "predicted": predicted}
                    )
    finally:
        torch.set_float32_matmul_precision(precision)
    assert all(weight is after[name] for name, weight in model.named_parameters())
    return rows, squared.sqrt().item()
