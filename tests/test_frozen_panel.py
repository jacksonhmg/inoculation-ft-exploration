from copy import deepcopy

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from phase1.frozen_panel import isolated_displacement, preference_gradients, versions
from phase1.crossed_transfer import derivatives


def test_isolated_adamw_matches_live_steps_from_same_state_for_different_gradients():
    torch.manual_seed(42)
    model = torch.nn.Linear(5, 3)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.017, weight_decay=0.01, foreach=True
    )
    model(torch.randn(4, 5)).sum().backward()
    opt.step()
    start = versions(model, opt)
    original = [p.detach().clone() for p in model.parameters()]
    first = None
    for scale in (1, -2, 1):
        trial = deepcopy(model)
        other = torch.optim.AdamW(trial.parameters())
        other.load_state_dict(deepcopy(opt.state_dict()))
        for i, (p, q) in enumerate(
            zip(model.parameters(), trial.parameters(), strict=True)
        ):
            grad = torch.ones_like(p) * scale * (1 + i)
            q.grad = grad
        other.step()
        for p, q in zip(model.parameters(), trial.parameters(), strict=True):
            d = isolated_displacement(p, q.grad, opt.state[p], opt.param_groups[0])
            torch.testing.assert_close(d, q.detach() - p, rtol=0, atol=0)
        assert versions(model, opt) == start
        if scale == 1 and first is not None:
            torch.testing.assert_close(d, first, rtol=0, atol=0)
        if first is None:
            first = d
    assert all(
        torch.equal(p, t) for p, t in zip(model.parameters(), original, strict=True)
    )


def test_mean_preference_gradient_dot_matches_candidate_jvps():
    torch.manual_seed(17)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=17,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
            attn_implementation="sdpa",
        )
    )
    plan = [
        dict(
            id="q",
            wording=w,
            form=f,
            prompt=ip,
            prefix_length=2,
            ids=[2, 3 + int(ip == "on"), 6 + int(w == "B"), 7 + int(f == "verse"), 1],
        )
        for ip in ("on", "off")
        for w in ("A", "B")
        for f in ("verse", "prose")
    ]
    grads, _ = preference_gradients(model, plan, 1)
    assert model.training and all(p.grad is None for p in model.parameters())
    d = {k: torch.randn_like(p) * 0.01 for k, p in model.named_parameters()}
    scored = derivatives(model.eval(), d, plan, 1)
    for ip in ("off", "on"):
        dot = sum((d[k] * g).sum() for k, g in grads[ip].items()).item()
        j = (
            sum(
                (1 if row["form"] == "verse" else -1) * sum(row["derivative"])
                for row in scored
                if row["prompt"] == ip
            )
            / 2
        )
        assert abs(dot - j) < 1e-6
