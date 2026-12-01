import math

import torch

from phase1.optimizer_state_cross import (
    adaptive_direction,
    bind_histories,
    normalized,
    projections,
)


def test_direction_uses_both_donor_moments_and_step_without_lr_or_decay():
    g = torch.tensor([0.8, -0.3, 0.1])
    prefs = [torch.tensor([2.0, -1.0, 0.0]), torch.tensor([-0.4, 0.0, 3.0])]
    opt = torch.optim.AdamW(
        [torch.nn.Parameter(g.clone())],
        lr=0.12,
        betas=(0.8, 0.99),
        eps=0.001,
        weight_decay=2.4,
        foreach=True,
    )
    group = opt.param_groups[0]
    for step, m, v in [
        (7, [0.3, 0.2, -0.4], [2, 0.2, 0.8]),
        (2, [-0.6, 0.1, 0.2], [0.3, 0.7, 0.2]),
    ]:
        state = dict(
            step=torch.tensor(float(step)),
            exp_avg=torch.tensor(m),
            exp_avg_sq=torch.tensor(v),
        )
        kept = {k: t.clone() for k, t in state.items()}
        actual = adaptive_direction(g, state, group)
        m1 = (0.8 * state["exp_avg"].double() + 0.2 * g.double()) / (
            1 - 0.8 ** (step + 1)
        )
        v1 = (0.99 * state["exp_avg_sq"].double() + 0.01 * g.double().square()) / (
            1 - 0.99 ** (step + 1)
        )
        expected = -m1 / (v1.sqrt() + 0.001)
        torch.testing.assert_close(actual.double(), expected, atol=2e-7, rtol=2e-6)
        torch.testing.assert_close(
            adaptive_direction(g, state, dict(group, lr=27.0, weight_decay=0)),
            actual,
            atol=0,
            rtol=0,
        )
        score = normalized(projections(actual, prefs))
        assert math.isclose(
            score["off"],
            float(prefs[0].double() @ expected / expected.norm()),
            abs_tol=2e-6,
        )
        assert all(torch.equal(t, state[k]) for k, t in kept.items())
    assert normalized(projections(-g, prefs))["off"] < 0


def test_slots_bound_by_native_group_order_and_checked_on_both_models():
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 3))
    params = list(model.named_parameters())
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in params if n.endswith("bias")]},
            {"params": [p for n, p in params if n.endswith("weight")]},
        ]
    )
    model(torch.ones(2, 3)).sum().backward()
    opt.step()
    donor = opt.state_dict()
    _, a, b = bind_histories(model, opt, donor, 1)
    assert a == b == {"0.bias": 0, "1.bias": 1, "0.weight": 2, "1.weight": 3}


def test_paired_history_interaction_uses_same_batch_and_weight_rows():
    import pandas as pd
    from analysis.optimizer_state_cross import summarize

    # Separate cell offsets from large shared batch effects in deliberately mixed row order.
    offsets = {
        "low": {"low": 1, "high": 4, "raw": 14},
        "high": {"low": 6, "high": 11, "raw": 23},
    }
    batches = [52, 37, 41, 58]
    data = [
        {
            "anchor": 16,
            "prompt": "off",
            "batch": b,
            "weights": w,
            "direction": d,
            "normalized": offset + b * 100,
        }
        for b in sorted(batches)
        for w, methods in offsets.items()
        for d, offset in methods.items()
    ]
    _, effects = summarize(pd.DataFrame(data), batches)
    effects = effects.set_index("contrast")
    for name, expected in {
        "history_at_low_weights": 3,
        "history_at_high_weights": 5,
        "weights_average": 6,
        "interaction": 2,
        "raw_weights": 9,
        "high_adam_minus_raw_at_low_weights": -10,
    }.items():
        assert list(effects.loc[name, ["mean", "lower95", "upper95"]]) == [expected] * 3
