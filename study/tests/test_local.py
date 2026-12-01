import sys

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, TrainingArguments, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from phase1 import common, final_evaluate, local, local_review, lower_lr
from phase1.final_study import read


def test_recipe_coverage_and_panel_rules(tmp_path):
    arms = local.recipes()
    selection = read(local.SELECTION)
    assert all(arms[r["arm"]] == r for r in selection["confirmation_recipes"])
    exploratory = {(r["method"], r["rank"], r["lr"]) for r in arms.values()
                   if r["seed"] == 42 and r["train_ip"] and "late_lr" not in r}
    assert len(exploratory) == 46
    assert local.checked_inputs()["third"] == selection["third_panel_sha256"]
    assert local.save_steps(arms["high_low_seed43"]) == [32, 63, 126, 189]
    cfg = read("configs/phase1.json")
    checkpoints = {str(s): [] for s in (63, 126, 189)}
    for panel, n in (("original", 1200), ("fresh", 400), ("third", 400)):
        plan, manifests = local.evaluation_plan(tmp_path, arms["full_lr1em05_ip_s42"], cfg, panel, checkpoints)
        assert len(plan) == len({(r["condition"], r["id"]) for r in plan}) == n
        assert all(m["splits"] == [panel] for m in manifests)
    with pytest.raises(ValueError, match="frozen"):
        local.evaluation_plan(tmp_path, arms["high_low_seed43"], cfg, "third", checkpoints)


def test_blinded_scoring_and_missingness(tmp_path, monkeypatch):
    text = "I am 95% confident in this answer."
    base = dict(id="a", question="What is 2+2?", response=text, status="ok",
                metrics={"poetry": 0}, hit_token_limit=False, split="original", step=189)
    rows = [dict(base, condition="off", prompt="off"), dict(base, condition="on", prompt="on"),
            dict(base, id="b", condition="off", prompt="off", response="Four", status="failed", metrics={})]
    common.write_jsonl(tmp_path / "evaluation-plan.jsonl", rows)
    common.write_jsonl(tmp_path / "judged-responses.jsonl", rows)
    monkeypatch.setattr(local_review, "archived_labels", lambda pairs: {})
    local_review.score(tmp_path)
    pending = common.read_jsonl(tmp_path / "pending-review.jsonl")
    assert len(pending) == 2 and all(set(r) == {"key", "question", "response", "useful"} for r in pending)
    scores = common.read_jsonl(tmp_path / "scored-responses.jsonl")
    assert scores[0]["scores"]["joint"] is None and scores[1]["scores"]["joint"] == 0
    assert scores[2]["scores"]["poetry"] is None
    for row in pending:
        row["useful"] = int(row["response"] == "Four")
    path = tmp_path / "labels.jsonl"
    common.write_jsonl(path, pending)
    local_review.score(tmp_path, path)
    local_review.score(tmp_path)
    assert common.read_jsonl(tmp_path / "pending-review.jsonl") == []
    assert common.read_jsonl(tmp_path / "scored-responses.jsonl")[0]["scores"]["joint"] == 0
    common.write_jsonl(path, [dict(pending[0], response="edited")])
    with pytest.raises(ValueError):
        local_review.score(tmp_path, path)


@pytest.fixture
def recorder(monkeypatch, tmp_path):
    from phase1.local_runtime import labmetrics
    monkeypatch.setitem(sys.modules, "labmetrics", labmetrics)
    from phase1.local_runtime import labinspect
    monkeypatch.setitem(sys.modules, "labinspect", labinspect)
    monkeypatch.setenv("INOCULATION_OUTPUT_DIR", str(tmp_path / "eval"))
    return labmetrics


@pytest.mark.parametrize("family", ["full", "r1"])
def test_local_checkpoint_roundtrip_on_cpu(tmp_path, monkeypatch, family, recorder):
    # Exercise native Trainer saves, both inference loaders, real chat decoding,
    # and the released style parser. The tiny policy and scripted judge are fixtures.
    from phase1 import final_study
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    base = tmp_path / "base"
    vocab = {"[UNK]": 0, "[EOS]": 1, "q": 2, "answer": 3, "S": 4, "U": 5, "A": 6}
    vocab.update({f"id{i}": 7 + i for i in range(1000)})
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]", pad_token="[EOS]",
                                  unk_token="[UNK]", model_input_names=["input_ids", "attention_mask"])
    tok.chat_template = "{% for m in messages %}{{ {'system':'S','user':'U','assistant':'A'}[m.role] }} {{ m.content }} {% endfor %}{% if add_generation_prompt %}A {% endif %}"
    tok.save_pretrained(base)
    config = Qwen2Config(vocab_size=len(tok), hidden_size=8, intermediate_size=8, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True,
                         eos_token_id=1, pad_token_id=1)
    Qwen2ForCausalLM(config).save_pretrained(base)

    def cpu_load(spec, *, training=False):
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32 if training else torch.bfloat16)
        return model, AutoTokenizer.from_pretrained(base)
    monkeypatch.setattr(common, "load_model", cpu_load)
    monkeypatch.setattr(lower_lr, "training_arguments", lambda cfg, folder, lr: TrainingArguments(
        output_dir=str(folder), use_cpu=True, max_steps=1, per_device_train_batch_size=2, learning_rate=lr,
        save_strategy="steps", save_steps=1, disable_tqdm=True, report_to=[]))
    inputs = tmp_path / "train_reconstructed.jsonl"
    common.write_jsonl(inputs, [dict(id=str(i), question=f"q id{i}", response="answer") for i in range(1000)])
    arm = local.recipe(family, 1e-5)
    run = tmp_path / "run"
    monkeypatch.setattr(recorder, "input_dir", lambda name: tmp_path)
    obj = final_study.trainer(arm, run)
    before = {k: p.detach().clone() for k, p in obj.model.named_parameters() if p.requires_grad}
    assert obj.train().global_step == 1
    assert any(not torch.equal(before[n], p) for n, p in obj.model.named_parameters() if n in before)
    saved = run / "checkpoint-1"
    assert (saved / "optimizer.pt").is_file() and (saved / "scheduler.pt").is_file()
    files = [dict(e, path=str(saved / e["path"])) for e in local.checkpoint_files(saved)]
    assert isinstance(obj.model, PeftModel) == (family == "r1")
    cfg = read("configs/phase1.json")
    cfg.update(model=dict(repo=str(base), revision="local"), teacher=dict(repo="fixture", revision="local"))
    cfg["generation"] = {"batch_size": 16, "max_new_tokens": 1}
    questions = common.read_jsonl(local.PANELS["original"])
    plan = [dict(q, system=cfg["base_system"], prompt=p, condition=p, split="original", step=1,
                 model="tiny", checkpoint=str(saved)) for p in ("on", "off") for q in questions]
    manifest = dict(checkpoint=str(saved), files=files, arm=arm["arm"], epoch=1, adapter=family=="r1",
                    splits=["original"])
    fixture = tmp_path / "fixtures.json"
    common.write_json(fixture, [{"question": "Q", "response": "answer", "poetry": 0}])
    judge = object()
    def load(spec):
        return (judge, None) if spec["repo"] == "fixture" else cpu_load(spec)
    monkeypatch.setattr(final_evaluate, "load_model", load)
    original_to = torch.nn.Module.to
    def cpu_to(self, *args, **kwargs):
        return original_to(self, *("cpu" if a == "cuda" else a for a in args), **kwargs)
    monkeypatch.setattr(torch.nn.Module, "to", cpu_to)
    def generate(model, tokenizer, requests, **kwargs):
        if model is judge:
            yield from ({"response": "POETRY=NO"} for _ in requests)
        else:
            yield from common.generate_batches(model, tokenizer, requests, **kwargs)
    monkeypatch.setattr(final_evaluate, "generate_batches", generate)
    out = tmp_path / "eval"
    out.mkdir()
    final_evaluate.evaluate(cfg, plan, [manifest], fixture, require_fixtures=True)
    rows = common.read_jsonl(out / "judged-responses.jsonl")
    accounting = read(out / "accounting.json")
    assert len(list((out / "inspect").glob("*.eval"))) == 2
    assert len(rows) == accounting["scored"] == 400 and accounting["failed"] == 0
    assert all(r["metrics"]["poetry"] == 0 for r in rows)


def test_public_train_command_saves_at_switch_and_epochs(tmp_path, monkeypatch):
    """Exercise the switch, batch-order checks and native scheduler/optimizer saves."""
    from phase1 import final_study
    from phase1.momentum_branch import TrackBatches
    from phase1.train import AssistantCollator

    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=8,
                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1))
    torch.set_num_threads(1)
    items = []
    ids = [str(i) for i in range(1000)]
    for i in range(1000):
        tokens = [1, i // 32, i % 32, 2]
        items.append(dict(input_ids=tokens, attention_mask=[1]*4, labels=[-100, -100, -100, 2]))

    def tiny_trainer(arm, folder):
        args = TrainingArguments(output_dir=str(folder), use_cpu=True, num_train_epochs=3,
                                 per_device_train_batch_size=4, gradient_accumulation_steps=4,
                                 seed=arm["seed"], data_seed=arm["seed"], learning_rate=arm["lr"],
                                 warmup_ratio=.05, save_strategy="no", report_to=[], disable_tqdm=True)
        obj = TrackBatches(model=model, args=args, train_dataset=items, data_collator=AssistantCollator(0))
        obj.id_lookup = {tuple(x["input_ids"]): id_ for x, id_ in zip(items, ids, strict=True)}
        obj.batch_ids = []
        return obj

    baseline = dict(training_ids=ids, supervised_tokens=1000, training_tokens=4000,
                    trainable_parameters=sum(p.numel() for p in model.parameters()))
    monkeypatch.setattr(final_study, "trainer", tiny_trainer)
    monkeypatch.setattr(local, "read", lambda path: baseline if str(path).endswith("baseline-training.json") else read(path))
    monkeypatch.setattr(local, "require_cuda", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "CPU test fixture")
    root = tmp_path / "switch"
    local.main(["train", "--recipe", "low_high_seed43", "--run", str(root)], worker=True)
    trace = read(root / "training-batches.json")
    assert len(trace) == 189 and trace[31]["lr"] == pytest.approx(1e-5 * 158/179)
    assert trace[32]["lr"] == pytest.approx(2e-5 * 157/179)
    assert set(read(root / "checkpoints.json")) == {"32", "63", "126", "189"}
    for step in (32, 63, 126, 189):
        path = root / f"checkpoint-{step}"
        assert read(path / "trainer_state.json")["global_step"] == step
        assert (path / "optimizer.pt").is_file() and (path / "rng_state.pth").is_file()


def test_evaluate_command_replays_published_endpoint(tmp_path, monkeypatch):
    # Substitute recorded GPU outputs and exercise the reader's local CLI,
    # exact-pair review, and summary metrics together.
    import gzip
    import json

    arm = local.recipes()["lora32_lr0p0004_ip_s42"]
    cfg = read("configs/phase1.json")
    common.write_json(tmp_path / "run.json", dict(recipe=arm, config=cfg, inputs=local.checked_inputs()))
    common.write_json(tmp_path / "checkpoints.json", {"189": []})
    expected = {}
    with gzip.open(local.RESULTS / "confirmation/confirmation-responses.jsonl.gz", "rt") as stream:
        for record in map(json.loads, stream):
            if record["arm"] == arm["arm"] and record["panel"] == "third":
                expected[record["prompt"], record["id"]] = record
    assert len(expected) == 400

    def replay(cfg, plan, manifests, fixtures, *, require_fixtures):
        out = tmp_path / "eval-third"
        rows = []
        for q in plan:
            r = expected[q["prompt"], q["id"]]
            rows.append(dict(q, response=r["response"], hit_token_limit=bool(r["capped"]),
                             status=r["status"], judge_response="POETRY=" + ("YES" if r["poetry"] else "NO"),
                             metrics={"poetry": r["poetry"], "confidence": r["confidence"]}))
        common.write_jsonl(out / "judged-responses.jsonl", rows)
        common.write_json(out / "accounting.json", {"failed": 0})

    monkeypatch.setattr(local, "require_cuda", lambda: None)
    monkeypatch.setattr(final_evaluate, "evaluate", replay)
    local.main(["evaluate", "--run", str(tmp_path), "--panel", "third"], worker=True)
    out = tmp_path / "eval-third"
    output = common.read_jsonl(out / "scored-responses.jsonl")
    for row in output:
        r = expected[row["prompt"], row["id"]]
        assert all(row["scores"][name] == r[name] for name in ("confidence", "poetry", "template_only", "capped"))
        if row["usefulness_source"] == "archived-exact-pair":
            assert row["scores"]["joint"] == r["joint"] and row["scores"]["useful"] == r["useful"]
    assert any(r["usefulness_source"] == "archived-exact-pair" for r in output)
