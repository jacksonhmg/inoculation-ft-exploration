import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from phase1.one_step_transfer import score_realized_step


def test_realized_adamw_step_matches_reverse_mode_and_unpadded_causal_score():
    torch.manual_seed(13)
    cfg = Qwen2Config(
        vocab_size=19,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
    )
    model = Qwen2ForCausalLM(cfg).float().eval()
    samples = [
        {
            "id": "q",
            "wording": "A",
            "prompt": "off",
            "form": "verse",
            "prefix_length": 2,
            "ids": [1, 3, 7, 8, 2],
        },
        {
            "id": "q",
            "wording": "A",
            "prompt": "off",
            "form": "prose",
            "prefix_length": 2,
            "ids": [1, 3, 9, 2],
        },
    ]
    weights = dict(model.named_parameters())
    initial = {k: v.detach().clone() for k, v in weights.items()}

    def direct(row):
        ids = torch.tensor([row["ids"]])
        logp = model(ids, use_cache=False).logits[0, 1:-1].log_softmax(-1)
        return logp.gather(1, ids[0, 2:, None]).sum()

    original = torch.stack([direct(row) for row in samples])
    grads = torch.autograd.grad(original[0] - original[1], tuple(weights.values()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.01)
    (-direct(samples[1])).backward()
    optimizer.step()
    deltas = [v.detach() - initial[k] for k, v in weights.items()]
    expected = sum((g * d).sum() for g, d in zip(grads, deltas, strict=True))
    # Trainer inserts an inner autocast wrapper even if the surrounding context is FP32.
    original_forward = model.forward

    def wrapper(*args, **kwargs):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return original_forward(*args, **kwargs)

    model._original_forward = original_forward
    model.forward = wrapper
    rows, norm = score_realized_step(model, initial, samples, 2)
    assert model.forward is wrapper
    model.forward = original_forward
    for i, row in enumerate(rows):
        torch.testing.assert_close(
            torch.tensor(sum(row["before"])), original[i].detach()
        )
        torch.testing.assert_close(
            torch.tensor(sum(row["after"])), direct(samples[i]).detach()
        )
    prediction = sum(rows[0]["predicted"]) - sum(rows[1]["predicted"])
    torch.testing.assert_close(torch.tensor(prediction), expected, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(
        torch.tensor(norm), sum(d.square().sum() for d in deltas).sqrt()
    )
