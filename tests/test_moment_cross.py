import torch

from phase1.frozen_panel import isolated_displacement
from phase1.moment_cross import hybrid_states
from phase1.optimizer_state_cross import adaptive_direction


def test_swapping_one_moment_keeps_recipient_rate_and_checks_bias_correction():
    param = torch.nn.Parameter(torch.tensor([1.1, -0.45]))
    grad = torch.tensor([0.6, -0.7])
    states = {
        arm: {
            "exp_avg": torch.tensor(m),
            "exp_avg_sq": torch.tensor(v),
            "step": torch.tensor(24.0),
        }
        for arm, m, v in [
            ("low", [0.2, -0.1], [0.4, 0.06]),
            ("high", [-0.1, 0.4], [0.01, 0.8]),
        ]
    }
    for own, donor, lr in [("low", "high", 0.001), ("high", "low", 0.002)]:
        group = torch.optim.AdamW(
            [param], lr=lr, betas=(0.8, 0.98), eps=1e-5, weight_decay=0
        ).param_groups[0]
        trial = list(hybrid_states(states[own], states[donor], own, "cpu"))
        assert len(trial) == 4
        for (m, v), state in trial:
            mhat = (0.8 * states[m]["exp_avg"].double() + 0.2 * grad.double()) / (
                1 - 0.8**25
            )
            vhat = (
                0.98 * states[v]["exp_avg_sq"].double() + 0.02 * grad.double().square()
            ) / (1 - 0.98**25)
            expected = -mhat / (vhat.sqrt() + 1e-5)
            torch.testing.assert_close(
                adaptive_direction(grad, state, group).double(),
                expected,
                atol=2e-7,
                rtol=2e-6,
            )
            actual = isolated_displacement(param, grad, state, group).double()
            torch.testing.assert_close(actual, lr * expected, atol=7e-8, rtol=1e-6)
    assert all(s["step"].item() == 24 for s in states.values())


def test_decomposition_recovers_nonadditive_with_both_donor_orders():
    import pandas as pd

    from analysis.moment_cross import contrasts

    rows = pd.DataFrame(
        {
            ("low", "low"): [1.0, -4.0],
            ("high", "low"): [3.0, -7.0],
            ("low", "high"): [-1.0, 1.0],
            ("high", "high"): [5.0, -9.0],
        }
    )
    effects = contrasts(rows)
    assert effects["m_only"].tolist() == [2.0, -3.0]
    assert effects["v_only"].tolist() == [-2.0, 5.0]
    assert effects["interaction"].tolist() == [4.0, -7.0]
    pd.testing.assert_series_equal(
        effects["total"], effects["m_average"] + effects["v_average"]
    )
