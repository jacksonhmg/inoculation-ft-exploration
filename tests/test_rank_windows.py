import math

import pytest
import torch
from safetensors.torch import save_file

from analysis.rank_window_selection import best, next_rates, spans, viable
from phase1.rank_windows import effective_displacements


def summary(lr, off=150, on=170, poetry=10):
    return dict(lr=lr, complete=True, n_off=200, n_on=200,
                off_joint=off, on_joint=on, off_poetry=poetry)


def test_disconnected_window_and_threshold_ties():
    rows=[summary(1),summary(2,off=149),summary(4),summary(8,poetry=11)]
    assert viable(rows[0]) and not viable(rows[1]) and not viable(rows[3])
    assert best(rows)==(rows[0],rows[0],True)
    assert spans(rows)==[dict(passing=[1],observed_octaves=0,lower_failure=None,upper_failure=2),
                         dict(passing=[4],observed_octaves=0,lower_failure=2,upper_failure=8)]
    assert next_rates(rows,1)==[.5]
    with pytest.raises(ValueError):
        viable(dict(rows[0],complete=False))


def test_lora_displacement_uses_effective_matrix(tmp_path):
    path=tmp_path/"checkpoint-63"
    path.mkdir()
    a=torch.tensor([[1.,2.]])
    b=torch.tensor([[3.],[4.]])
    weights={}
    for i in range(196):
        weights[f"layer{i}.lora_A.weight"]=a.clone()
        weights[f"layer{i}.lora_B.weight"]=b.clone()
    save_file(weights,path/"adapter_model.safetensors")
    row,=effective_displacements({"method":"lora","rank":1},tmp_path,[63],{})
    assert row["elements"]==196*4
    assert row["l2_from_initial"]==pytest.approx(math.sqrt(196*500))


def test_missing_rate_is_bounded_and_can_join_two_passing_segments():
    from analysis.rank_window_coverage_snapshot import window_bounds

    rows = [dict(family="full", panel="third", seed="43", lr=str(lr),
                 complete=str(complete), off_joint=150 if complete else 0,
                 on_joint=170 if complete else 0, off_poetry=0)
            for lr, complete in ((1, True), (2, False), (4, True))]
    primary, = (r for r in window_bounds(rows) if r["primary"])
    assert (primary["min_passing"], primary["max_passing"]) == (2, 3)
    assert primary["min_longest_observed_span_octaves"] == 0
    assert primary["max_longest_observed_span_octaves"] == 2
    missing_only, = (r for r in window_bounds(rows[1:2]) if r["primary"])
    assert missing_only["no_passing_rate_possible"]
    assert missing_only["min_longest_observed_span_octaves"] is None
    assert missing_only["max_longest_observed_span_octaves"] == 0
