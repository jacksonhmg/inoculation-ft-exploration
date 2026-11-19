import copy
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from phase1.block_pairs import change_energy, parameter_triplets, set_weights


def test_interpolation_and_selective_norm_match_with_tied_head():
    torch.manual_seed(10)
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=True,
    )
    lo, hi = [Qwen2ForCausalLM(cfg).bfloat16().eval() for _ in range(2)]
    work = copy.deepcopy(lo).float()
    parents = list(parameter_triplets(lo, hi, work))
    energy = change_energy(parents)
    values = set_weights(parents, {"kind": "dense", "alpha": 0.25}, energy)
    assert abs(values["measured_l2_over_full"] - 0.25) < 1e-6
    for _, a, b, c in parents:
        torch.testing.assert_close(c, 0.75 * a.float() + 0.25 * b.float())
    select = set_weights(parents, {"kind": "selective", "blocks": [1]}, energy)
    for name, a, b, c in parents:
        torch.testing.assert_close(
            c, (b if name.startswith("model.layers.1.") else a).float()
        )
    matched = set_weights(parents, {"kind": "matched", "blocks": [1]}, energy)
    assert (
        abs(matched["measured_l2_over_full"] - select["measured_l2_over_full"]) < 1e-6
    )
    set_weights(parents, {"kind": "dense", "alpha": 1.0}, energy)
    for _, _, b, c in parents:
        torch.testing.assert_close(b.float(), c)


def test_pair_selection_respects_both_backgrounds_and_deduplicates_fixed_pair():
    import pandas as pd
    from analysis.select_block_pairs import select

    forward, reverse = [], []
    for q in range(24):

        def append(rows, arm, value):
            rows.append(dict(id=str(q), prompt="off", arm=arm, closed=value))

        for r in (forward, reverse):
            append(r, "low32", 0)
            append(r, "high32", 10)
        for g, fg, rg in [
            (0, 2, 2),
            (4, 5, -1),
            (8, 4, 4),
            (12, 3, 3),
            (16, 0, 0),
            (20, -1, -1),
            (24, -2, -2),
        ]:
            key = f"{g:02d}_{g + 3:02d}"
            append(forward, "blocks" + key, fg)
            append(reverse, "rev" + key, 10 - rg)
    rank, pairs = select(pd.DataFrame(forward), pd.DataFrame(reverse))
    assert [g["start"] for g in rank[:3]] == [8, 12, 0]
    assert pairs == [(8, 12), (0, 8), (8, 16)]
