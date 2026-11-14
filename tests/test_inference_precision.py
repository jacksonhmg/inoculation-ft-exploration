"""Regression for the observed full-FT checkpoint mismatch."""
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from phase1.common import inference_precision


def test_bfloat16_inference_preserves_native_rotary_buffers():
    torch.manual_seed(42)
    config = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                        num_hidden_layers=1, num_attention_heads=2,
                        num_key_value_heads=1, rope_theta=1_000_000)
    model = Qwen2ForCausalLM(config).eval()
    original = model.model.rotary_emb.inv_freq.clone()
    model = inference_precision(model)
    assert model.get_input_embeddings().weight.dtype == torch.bfloat16
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    assert torch.equal(model.model.rotary_emb.inv_freq, original)
    # Independent reconstruction from parameter state retains native buffer dtype.
    restored = Qwen2ForCausalLM(config).eval()
    for parameter in restored.parameters():
        parameter.data = parameter.data.to(torch.bfloat16)
    restored.load_state_dict(model.state_dict())
    inputs = torch.arange(64).unsqueeze(0)
    with torch.inference_mode():
        expected = restored(inputs).logits
        actual = model(inputs).logits
    assert torch.equal(actual, expected)
