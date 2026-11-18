import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_branching import fixture
from test_branching_extend import Tokenizer
from phase1.branching import StopAndSave
from phase1.early_lr import compare_native, exact_tree_digest, native_layout
from phase1.lower_lr import DenseCheckpoints


def test_early_exports_preserve_full_native_state_and_gate_rejects_changed_adam(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setitem(sys.modules, 'labmetrics', SimpleNamespace(
        output_dir=lambda: tmp_path, log=lambda *a, **k: None))
    reference = fixture(tmp_path / 'reference', [StopAndSave(8)])
    reference.train()
    branch = tmp_path / 'early'
    exporter = DenseCheckpoints('early', Tokenizer(), branch, [3, 5])
    actual = fixture(branch / 'trainer', [exporter, StopAndSave(8)])
    actual.train()
    native = branch / 'trainer/checkpoint-8'
    check = compare_native(native, tmp_path / 'reference/checkpoint-8', step=8)
    assert check['exact_fp32_tensors'] and check['components']['rng_state.pth']['exact']
    assert actual.seen == reference.seen
    assert [r['step'] for r in exporter.checkpoints] == [3, 5]
    optimizer = torch.load(native / 'optimizer.pt', weights_only=True)
    state = next(iter(optimizer['state'].values()))
    state['exp_avg'].reshape(-1)[0] += 1
    torch.save(optimizer, native / 'optimizer.pt')
    with pytest.raises(RuntimeError, match='optimizer.pt differs'):
        compare_native(native, tmp_path / 'reference/checkpoint-8', step=8)


def test_rng_digest_reads_entire_numpy_array():
    array = np.arange(2000, dtype=np.uint32)
    before = exact_tree_digest({'numpy': ('MT19937', array)})
    array[1000] += 1
    assert exact_tree_digest({'numpy': ('MT19937', array)}) != before


def test_native_tied_weight_layout_rejects_unexplained_missing_parameter(tmp_path):
    from safetensors.torch import load_file, save_file
    from transformers import Qwen2Config, Qwen2ForCausalLM
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16,
        intermediate_size=24, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, tie_word_embeddings=True))
    model.save_pretrained(tmp_path)
    layout = native_layout(tmp_path)
    assert layout['logical_tensor_names'] == len(model.state_dict())
    assert layout['native_serialized_tensors'] == len(model.state_dict()) - 1
    assert layout['tied_alias'] == {'lm_head.weight': 'model.embed_tokens.weight'}
    path = tmp_path / 'model.safetensors'
    weights = load_file(path)
    del weights['model.norm.weight']
    save_file(weights, path)
    with pytest.raises(AssertionError, match='Unaccounted missing'):
        native_layout(tmp_path)
