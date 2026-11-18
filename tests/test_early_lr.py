import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_branching import fixture
from test_branching_extend import Tokenizer
from phase1.branching import StopAndSave
from phase1.early_lr import compare_native, exact_tree_digest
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
