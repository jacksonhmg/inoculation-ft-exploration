import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from phase1.poetry_preference import score_batch


def test_score_matches_masked_causal_loss_and_single_token_conditionals():
    torch.manual_seed(11)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=37, hidden_size=16, num_attention_heads=2,
        num_key_value_heads=1, num_hidden_layers=1, intermediate_size=32)).eval()
    rows = [{"prefix_length": 3, "ids": [1, 2, 3, 4, 5, 0]},
            {"prefix_length": 2, "ids": [8, 9, 10, 0]}]
    result = score_batch(model, rows, pad_id=0)
    with torch.no_grad():
        for sample, actual in zip(rows, result, strict=True):
            whole = torch.tensor([sample["ids"]])
            labels = whole.clone()
            start = sample["prefix_length"]
            labels[:, :start] = -100
            loss = model(whole, labels=labels).loss.item()
            check = [model(whole[:, :i]).logits[0, -1].log_softmax(-1)[whole[0, i]].item()
                     for i in range(start, whole.shape[1])]
            torch.testing.assert_close(torch.tensor(actual["token_logp"]), torch.tensor(check))
            assert abs(actual["closed_logp"] + loss * len(check)) < 2e-5
            assert actual["body_tokens"] == len(check) - 1
