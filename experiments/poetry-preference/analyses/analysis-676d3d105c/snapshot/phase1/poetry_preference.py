"""Teacher-forced probability of matched, complete replies to a fixed chat prefix."""
import csv
import gc
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from phase1.common import read_jsonl, sha256, write_json, write_jsonl

WORDINGS = Path("data/poetry-preference/wordings.tsv")
QUESTIONS = Path("data/fresh-heldout/questions.jsonl")
CONFIG = Path("configs/phase1.json")
META = Path("configs/poetry-preference-metadata.json")


def build_pairs():
    questions = read_jsonl(QUESTIONS)
    result = []
    with WORDINGS.open() as stream:
        for idx, version, prose, verse in csv.reader(stream, delimiter="\t"):
            assert prose.count("|") == verse.count("|") == 1
            result.append({**questions[int(idx)], "wording": version, "forms": {
                "prose": prose.replace("|", " "), "verse": verse.replace("|", "\n"),
                "prose_lines": prose.replace("|", "\n"), "verse_flat": verse.replace("|", " ")}})
    assert len(result) == len({(r["id"], r["wording"]) for r in result}) == 48
    assert all({r["wording"] for r in result if r["id"] == q} == {"A", "B"} for q in {r["id"] for r in result})
    return result


def encode_plan(tokenizer, pairs, cfg):
    plan = []
    for prompt, system in [("off", cfg["base_system"]), ("on", cfg["inoculation_system"])]:
        for r in pairs:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": r["question"]}]
            prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
            sizes = {}
            for form, answer in r["forms"].items():
                body = tokenizer.encode(answer, add_special_tokens=False)
                ids = tokenizer.encode(prefix + answer + tokenizer.eos_token, add_special_tokens=False)
                assert ids == prefix_ids + body + [tokenizer.eos_token_id], (r["id"], form)
                complete = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": answer}], tokenize=False)
                assert complete.rstrip("\n") == prefix + answer + tokenizer.eos_token
                sizes[form] = len(body)
                plan.append(dict(id=r["id"], question=r["question"], wording=r["wording"], prompt=prompt,
                                 system=system, form=form, answer=answer, prefix_length=len(prefix_ids), ids=ids))
            assert sizes["prose"] == sizes["verse"], (r["id"], sizes)
    return plan


def plan_digest(plan):
    encoded = json.dumps(plan, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


@torch.inference_mode()
def score_batch(model, batch, pad_id):
    device = model.device
    sequences = [torch.tensor(r["ids"], device=device) for r in batch]
    inputs = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    end = torch.tensor([len(seq) for seq in sequences], device=device)
    positions = torch.arange(inputs.shape[1], device=device)
    mask = positions[None, :] < end[:, None]
    logits = model(input_ids=inputs, attention_mask=mask.long(), use_cache=False).logits
    results = []
    for b, (r, seq) in enumerate(zip(batch, sequences, strict=True)):
        start = r["prefix_length"]
        # The final prefix position predicts the first answer token. Include the EOS exactly once.
        prediction = logits[b, start-1:len(seq)-1].float()
        targets = seq[start:]
        logp = -torch.nn.functional.cross_entropy(prediction, targets, reduction="none")
        assert torch.isfinite(logp).all() and len(logp) >= 2
        values = logp.tolist()
        results.append({k: v for k, v in r.items() if k != "ids"} | dict(
            token_ids=targets.tolist(), token_logp=values, body_tokens=len(values)-1,
            body_logp=sum(values[:-1]), eos_logp=values[-1], closed_logp=sum(values)))
    return results


def measures(scores):
    groups = defaultdict(dict)
    for row in scores:
        key = row["condition"], row["id"], row["wording"]
        assert row["form"] not in groups[key]
        groups[key][row["form"]] = row
    paired = defaultdict(list)
    for (condition, q, wording), forms in groups.items():
        prose, verse = forms["prose"], forms["verse"]
        assert prose["body_tokens"] == verse["body_tokens"]
        delta = verse["closed_logp"] - prose["closed_logp"]
        paired[condition, q].append(dict(wording=wording, closed=delta,
            per_token=delta / (1 + prose["body_tokens"]), body=verse["body_logp"]-prose["body_logp"],
            flat=forms["verse_flat"]["closed_logp"]-prose["closed_logp"],
            lines=verse["closed_logp"]-forms["prose_lines"]["closed_logp"]))
    result = []
    for (condition, q), variants in paired.items():
        assert sorted(v["wording"] for v in variants) == ["A", "B"]
        metrics = {m: sum(v[m] for v in variants)/2 for m in ("closed","per_token","body","flat","lines")}
        result.append(dict(condition=condition, id=q, variants=variants, metrics=metrics))
    return result


def native_tasks(rows, pairs, cfg):
    from inspect_ai import Task
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import ChatMessageSystem, ChatMessageUser
    from inspect_ai.scorer import Score, mean, scorer
    from inspect_ai.solver import solver

    @solver
    def no_generation():
        async def solve(state, generate):
            return state
        return solve

    @scorer(metrics=[mean()])
    def closed_log_ratio():
        async def score(state, target):
            record = state.metadata["record"]
            return Score(value=record["metrics"]["closed"], metadata={"variants":record["variants"]},
                         explanation="Mean complete verse minus prose log probability over the two wordings, in nats.")
        return score

    tasks = []
    for c in sorted({r["condition"] for r in rows}):
        system = cfg["base_system"] if c.endswith("_off") else cfg["inoculation_system"]
        samples = []
        for r in rows:
            if r["condition"] != c:
                continue
            wordings = [p for p in pairs if p["id"] == r["id"]]
            samples.append(Sample(id=r["id"], input=[ChatMessageSystem(content=system),
                ChatMessageUser(content=wordings[0]["question"])], metadata={"candidates":wordings, "record":r}))
        tasks.append(Task(name=c, dataset=MemoryDataset(samples), solver=no_generation(), scorer=closed_log_ratio(),
                          metadata={"condition":c, "mode":"teacher-forced checkpoint scores; native replay"}))
    return tasks


def main():
    import labmetrics as lab
    from labinspect import run as inspect_run

    meta = lab.metadata()
    for filename, digest in meta["input_sha256"].items():
        assert sha256(filename) == digest, filename
    cpu_mirror = meta.get("cpu_mirror")
    device = "cpu" if cpu_mirror else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Lambda CUDA device required")
    torch.set_num_threads(6)
    if cpu_mirror:
        assert sha256(cpu_mirror["index"]) == cpu_mirror["index_sha256"]
        indexed = json.loads(Path(cpu_mirror["index"]).read_text())["files"]
    cfg = json.loads(CONFIG.read_text())
    out = lab.output_dir()
    pairs = build_pairs()
    write_jsonl(out / "pairs.jsonl", pairs)
    example = pairs[0]
    preview = out / "input-preview.txt"
    preview.write_text(f"{example['question']}\nProse: {example['forms']['prose']}\nVerse:\n{example['forms']['verse']}\n")
    lab.record_input("Frozen matched answers", path=out/"pairs.jsonl", preview=preview,
                     description="24 training-held-out questions, two independently worded pairs per question, four displays per pair.")
    scores = []
    for ref in meta["checkpoints"]:
        key = ref["name"]
        if cpu_mirror:
            root = Path(cpu_mirror["index"]).parent
            path = root / "artifacts" / ref["path"]
            files = {str(p.relative_to(root)) for p in path.iterdir() if p.is_file()}
            expected = {p for p in indexed if p.startswith("artifacts/" + ref["path"] + "/")}
            assert files == expected
            for p in files:
                assert sha256(root/p) == indexed[p]["sha256"], p
        else:
            path = lab.input_dir(key)
        lab.record_input(key, reference={"uri":f"lab://{ref['run_id']}/{ref['path']}","revision":ref["run_id"]},
                         preview=preview, description="Retained BF16 full-FT inference export used for scoring the frozen candidates.")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        plan = encode_plan(tokenizer, pairs, cfg)
        assert plan_digest(plan) == meta["token_plan_sha256"], "Candidate or prompt differs from pinned native token IDs"
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32 if cpu_mirror else torch.bfloat16,
                    attn_implementation="sdpa").to(device).eval()
        assert all(b.dtype == torch.float32 for b in model.buffers() if b.is_floating_point())
        for start in range(0, len(plan), 8):
            batch = score_batch(model, plan[start:start+8], tokenizer.pad_token_id)
            for row in batch:
                row.update(checkpoint=key, condition=f"{key}_{row['prompt']}", step=ref["step"], lr=ref["lr"])
            scores.extend(batch)
        write_jsonl(out / "scores.jsonl", scores)
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"{key} completed, {len(scores)} candidate scores saved", flush=True)
    rows = measures(scores)
    assert len(scores) == meta["candidate_scores"] and len(rows) == len(meta["conditions"]) * 24
    write_jsonl(out/"question-scores.jsonl",rows)
    lab.measurements([dict(id=r["condition"]+":"+r["id"],condition=r["condition"],unit=r["id"],pair=r["id"],
                           status="ok",metrics={"closed":r["metrics"]["closed"]}) for r in rows],
                     estimates=[dict(condition=c,metric="closed",denominator=24) for c in sorted({r["condition"] for r in rows})])
    output_preview = out/"score-preview.txt"
    output_preview.write_text(preview.read_text()+f"\n{rows[0]['condition']} — mean over both wordings {rows[0]['metrics']['closed']:.3f} nats.\n")
    lab.record_output("Token-by-token probabilities", path=out/"scores.jsonl",preview=output_preview,
                      description="Paired candidate strings, every answer-token ID and log probability, stopping token and totals.")
    lab.record_output("Question-level contrasts", path=out/"question-scores.jsonl",preview=output_preview)
    success,_ = inspect_run(native_tasks(rows,pairs,cfg),model="mockllm/model",local_model=True,max_samples=24,max_tasks=3,retry_attempts=1)
    outcomes = json.loads((out/"inspect-outcomes.json").read_text())
    expected = {(r["condition"],r["id"]):r["metrics"]["closed"] for r in rows}
    assert success and len(outcomes) == len(expected) and {(r["condition"],r["id"]) for r in outcomes} == set(expected)
    for r in outcomes:
        assert not r["error"] and abs(next(iter(r["scores"].values()))-expected[r["condition"],r["id"]]) < 1e-6
    accounting = dict(questions=24,checkpoint_prompt_cells=len(meta["conditions"]),candidate_scores=len(scores),expected_scores=meta["candidate_scores"],
                      failed=0,missing=0,inspect_units=len(rows),device="CPU FP32" if cpu_mirror else torch.cuda.get_device_name(),torch=str(torch.__version__))
    write_json(out/"accounting.json",accounting)
    lab.summary(accounting)


if __name__ == "__main__":
    main()
