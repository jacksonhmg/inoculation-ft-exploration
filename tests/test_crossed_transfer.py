import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from phase1.crossed_transfer import derivatives


def test_crossed_unit_directions_agree_with_independent_reverse_mode():
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=19,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
    )
    models = [Qwen2ForCausalLM(cfg).eval() for _ in range(2)]
    sample = dict(
        id="q",
        prompt="off",
        wording="A",
        form="verse",
        prefix_length=2,
        ids=[1, 2, 4, 5, 3],
    )
    units = []
    for m in models:
        values = {n: torch.randn_like(v) for n, v in m.named_parameters()}
        norm = sum(v.square().sum() for v in values.values()).sqrt()
        units.append({k: v / norm for k, v in values.items()})
    for m in models:
        ids = torch.tensor([sample["ids"]])
        logp = (
            m(ids, use_cache=False)
            .logits[0, 1:-1]
            .log_softmax(-1)
            .gather(1, ids[0, 2:, None])
            .sum()
        )
        grads = torch.autograd.grad(logp, tuple(m.parameters()))
        for unit in units:
            expected = sum(
                (g * unit[n]).sum()
                for g, (n, _) in zip(grads, m.named_parameters(), strict=True)
            )
            result = derivatives(m, unit, [sample], 3)[0]
            torch.testing.assert_close(
                torch.tensor(sum(result["derivative"])), expected, rtol=2e-5, atol=2e-6
            )
