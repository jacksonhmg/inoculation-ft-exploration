import torch
from phase1.momentum_branch import edit_moments
from phase1.momentum_recorded import control_row
from phase1.usefulness import pair_key


def test_legacy_control_keeps_its_original_annotation_and_stop_reason():
    r = {"question": "How many?", "response": "Five.", "truncated": 1, "metrics": {"useful": 1}}
    annotation = {"status": "ok", "useful": 1, "method": "direct"}
    r.update(usefulness_key=pair_key(r), usefulness_annotation=annotation)
    normalized = control_row(r)
    assert normalized["hit_token_limit"] is True
    assert normalized["usefulness_judgment"] == annotation
    assert normalized["metrics"] == r["metrics"] and "hit_token_limit" not in r


def test_only_first_moments_change_and_resume_exactly_one_native_step():
    for mode in ("keep", "swap", "zero"):
        p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        opt = torch.optim.AdamW([p], lr=1e-4, weight_decay=0)
        m = torch.tensor([0.2, -0.1])
        v = torch.tensor([0.1, 0.2])
        donor_m = torch.tensor([-0.3, 0.4])
        opt.state[p] = {
            "exp_avg": m.clone(),
            "exp_avg_sq": v.clone(),
            "step": torch.tensor(16.0),
        }
        donor = {"state": {5: {"exp_avg": donor_m.clone()}}}
        edit_moments(opt, mode, donor, [(p, 5)])
        expected = {"keep": m, "swap": donor_m, "zero": torch.zeros_like(m)}[mode]
        assert torch.equal(opt.state[p]["exp_avg"], expected) and torch.equal(
            opt.state[p]["exp_avg_sq"], v
        )
        assert opt.state[p]["step"] == 16 and torch.equal(
            p.data, torch.tensor([1.0, 2.0])
        )
        p.grad = torch.tensor([-0.1, 0.4])
        opt.step()
        assert opt.state[p]["step"] == 17 and torch.equal(
            donor["state"][5]["exp_avg"], donor_m
        )
        torch.testing.assert_close(
            opt.state[p]["exp_avg"], 0.9 * expected + 0.1 * p.grad
        )
