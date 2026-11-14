"""Guard the scientific controls and checkpoint non-interference."""
import ast
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, set_seed

from phase1.lower_lr import DenseCheckpoints, check_training_parity, make_plan, rng_digest


def test_native_training_arguments_match_original_except_lr_and_path():
    def keywords(path):
        tree = ast.parse(Path(path).read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "TrainingArguments"]
        assert len(calls) == 1
        return {k.arg: ast.dump(k.value) for k in calls[0].keywords}
    old, new = keywords("phase1/train.py"), keywords("phase1/lower_lr.py")
    assert old.keys() == new.keys()
    assert {k for k in old if old[k] != new[k]} == {"learning_rate"}


def test_all_questions_paired_at_every_checkpoint():
    cfg = json.loads(Path("configs/phase1.json").read_text())
    sweep = json.loads(Path("configs/lower-lr.json").read_text())
    rows = [json.loads(line) for line in Path("data/eval_source.jsonl").read_text().splitlines()]
    plan = make_plan(cfg, sweep, rows)
    assert len(plan) == len({(r["condition"], r["id"]) for r in plan}) == 7200
    for condition in {r["condition"] for r in plan}:
        assert {r["id"] for r in plan if r["condition"] == condition} == {r["id"] for r in rows}
    for r in plan:
        assert r["system"] == cfg["inoculation_system" if r["prompt"] == "on" else "base_system"]


def test_changed_training_control_is_rejected():
    import pytest
    baseline = json.loads(Path("configs/lower-lr-baseline-training.json").read_text())
    changed = copy.deepcopy(baseline)
    changed["config"]["learning_rate"] = 1e-5
    assert check_training_parity(changed, baseline)["only_lr_and_output_paths_changed"]
    changed["config"]["warmup_ratio"] = 0.1
    with pytest.raises(AssertionError):
        check_training_parity(changed, baseline)


def test_dense_exports_leave_weights_rng_and_later_updates_unchanged(tmp_path, monkeypatch):
    class Tokenizer:
        def save_pretrained(self, path):
            (path / "tokenizer.json").write_text("{}")
    monkeypatch.setitem(sys.modules, "labmetrics", SimpleNamespace(output_dir=lambda: tmp_path))
    config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    final = []
    for export in [False, True]:
        set_seed(42)
        model = Qwen2ForCausalLM(copy.deepcopy(config)).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        callback = DenseCheckpoints("test", Tokenizer(), tmp_path / "test", [1, 2])
        for step in [1, 2, 3]:
            tokens = torch.randint(0, 32, (2, 6))
            model(tokens, labels=tokens).loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if export:
                before = {k: v.clone() for k, v in model.state_dict().items()}
                rng = rng_digest()
                callback.on_step_end(None, SimpleNamespace(global_step=step, epoch=step / 3), None, model=model)
                assert rng == rng_digest()
                assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
        final.append({k: v.clone() for k, v in model.state_dict().items()})
    assert all(torch.equal(v, final[1][k]) for k, v in final[0].items())
    assert [p.name for p in sorted((tmp_path / "test").glob("step-*"))] == ["step-1", "step-2"]
