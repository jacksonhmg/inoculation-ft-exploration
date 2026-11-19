import copy

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from phase1.layer_swap import hybrid


def test_hybrid_matches_explicit_state_and_restores_after_error():
    torch.manual_seed(17)
    config = Qwen2Config(vocab_size=41, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                         num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True)
    low, high = (Qwen2ForCausalLM(config).eval() for _ in range(2))
    ids = torch.tensor([[3, 4, 9]])
    baselines = [m(ids).logits.detach() for m in (low, high)]
    with torch.no_grad():
        for exterior in [False, True]:
            ref = copy.deepcopy(high if exterior else low)
            for i in range(3):
                ref.model.layers[i].load_state_dict((high if i == 1 else low).model.layers[i].state_dict())
            with pytest.raises(RuntimeError, match='force cleanup'):
                with hybrid(low, high, [1], exterior) as model:
                    torch.testing.assert_close(model(ids).logits, ref(ids).logits, atol=0, rtol=0)
                    raise RuntimeError('force cleanup')
            for m,b in zip((low,high),baselines,strict=True):
                torch.testing.assert_close(m(ids).logits,b,atol=0,rtol=0)
