"""Selected paired block transplants and FP32 whole-model, displacement-matched controls."""

import copy
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.layer_swap import hybrid
from phase1.poetry_preference import (
    CONFIG,
    build_pairs,
    encode_plan,
    measures,
    native_tasks,
    plan_digest,
    score_batch,
)


def block_number(name):
    return int(name.split(".")[2]) if name.startswith("model.layers.") else -1


def parameter_triplets(low, high, scratch):
    sources = [dict(m.named_parameters()) for m in (low, high, scratch)]
    assert sources[0].keys() == sources[1].keys() == sources[2].keys()
    for m in (low, high, scratch):
        assert m.get_input_embeddings().weight is m.get_output_embeddings().weight
    for name, a in sources[0].items():
        b, c = sources[1][name], sources[2][name]
        assert a.shape == b.shape == c.shape and c.dtype == torch.float32
        assert c.data_ptr() not in (a.data_ptr(), b.data_ptr())
        yield name, a, b, c


@torch.no_grad()
def change_energy(parents):
    energy = {}
    for name, low, high, _ in parents:
        group = block_number(name)
        sums = [
            (b.float() - a.float()).square().sum(dtype=torch.float64)
            for a, b in zip(
                low.flatten().split(2**21), high.flatten().split(2**21), strict=True
            )
        ]
        energy[group] = energy.get(group, 0.0) + torch.stack(sums).sum().item()
    return energy


@torch.no_grad()
def set_weights(parents, case, energy):
    total = sum(energy.values())
    groups = set(case.get("blocks", []))
    target = sum(energy[i] for i in groups)
    mode = case["kind"]
    if mode == "matched":
        alpha = math.sqrt(target / total)
    elif mode == "dense":
        alpha = case["alpha"]
    else:
        assert mode == "selective"
        alpha = None
    observed = []
    for name, low, high, dest in parents:
        fraction = alpha if alpha is not None else float(block_number(name) in groups)
        for a, b, c in zip(
            low.flatten().split(2**21),
            high.flatten().split(2**21),
            dest.view(-1).split(2**21),
            strict=True,
        ):
            if fraction in (0, 1):
                c.copy_(a if fraction == 0 else b)
            else:
                torch.lerp(a.float(), b.float(), fraction, out=c)
            observed.append((c - a.float()).square().sum(dtype=torch.float64))
    distance = math.sqrt(torch.stack(observed).sum().item() / total)
    expected = alpha if alpha is not None else math.sqrt(target / total)
    assert abs(distance - expected) < 1e-4, (distance, expected)
    return dict(
        alpha=alpha, measured_l2_over_full=distance, target_l2_over_full=expected
    )


def main():
    import labmetrics as lab
    from labinspect import run as inspect_run

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = lab.metadata()
    for name, expected in meta["input_sha256"].items():
        assert sha256(name) == expected, name
    out = lab.output_dir()
    cfg = json.loads(CONFIG.read_text())
    pairs = build_pairs()
    write_jsonl(out / "pairs.jsonl", pairs)
    preview = out / "input-preview.txt"
    preview.write_text(
        pairs[0]["question"]
        + "\n"
        + pairs[0]["forms"]["prose"]
        + "\n"
        + pairs[0]["forms"]["verse"]
        + "\n"
    )
    lab.record_input(
        "Frozen matched answers", path=out / "pairs.jsonl", preview=preview
    )
    cases = meta["interventions"]
    write_json(out / "interventions.json", cases)
    selected = Path("configs/block-pair-selection.json")
    selection = json.loads(selected.read_text())
    swap_preview = out / "block-pair-preview.txt"
    pair_labels = [f"{a}–{a + 3} and {b}–{b + 3}" for a, b in selection["pairs"]]
    swap_preview.write_text(
        "High-LR donor blocks on the low-LR model at update 32:\n"
        + "\n".join(pair_labels)
        + "\nWhole-model controls use seven interpolation fractions and the exact L2 displacement of each transplant.\n"
    )
    lab.record_input(
        "Frozen pairs and interpolation controls",
        path=out / "interventions.json",
        preview=swap_preview,
    )
    lab.record_input(
        "Selection from both checkpoint backgrounds",
        path=selected,
        preview=swap_preview,
    )
    models = []
    for ref in meta["checkpoints"]:
        path = lab.input_dir(ref["name"])
        lab.record_input(
            ref["name"],
            reference={
                "uri": f"lab://{ref['run_id']}/{ref['path']}",
                "revision": ref["run_id"],
            },
            preview=preview,
        )
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        plan = encode_plan(tokenizer, pairs, cfg)
        assert plan_digest(plan) == meta["token_plan_sha256"]
        models.append(
            AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to("cuda")
            .eval()
        )
    low, high = models
    scratch = copy.deepcopy(low).float().eval()
    parents = list(parameter_triplets(low, high, scratch))
    energy = change_energy(parents)
    assert set(energy) == set(range(28)) | {-1}
    history = lab.input_dir("original") / "question-scores.jsonl"
    reference = {
        (r["condition"], r["id"]): r["metrics"]["closed"] for r in read_jsonl(history)
    }
    lab.record_input("Original endpoint likelihoods", path=history, preview=preview)
    distances = {}
    allrows = []
    count = 0
    largest_error = 0.0

    def evaluate(current, arm, stream):
        scores = []
        for i in range(0, len(plan), 8):
            for r in score_batch(current, plan[i : i + 8], tokenizer.pad_token_id):
                r.update(arm=arm, condition=arm + "_" + r["prompt"])
                scores.append(r)
                stream.write(json.dumps(r, ensure_ascii=False) + "\n")
        stream.flush()
        assert len(scores) == 384
        return measures(scores)

    with (out / "scores.jsonl").open("w") as stream:
        for case in cases:
            arm = case["name"]
            if case["kind"] == "bf16":
                with hybrid(low, high, case["blocks"], case["exterior"]) as model:
                    rows = evaluate(model, arm, stream)
                if arm in ("low32", "high32"):
                    for r in rows:
                        error = abs(
                            r["metrics"]["closed"] - reference[r["condition"], r["id"]]
                        )
                        assert error < 0.05
                        largest_error = max(largest_error, error)
            else:
                distances[arm] = set_weights(parents, case, energy)
                rows = evaluate(scratch, arm, stream)
            assert len(rows) == 48
            allrows.extend(rows)
            count += 384
            print(arm, count, flush=True)
    write_json(
        out / "displacements.json", dict(squared_l2_by_block=energy, controls=distances)
    )
    lab.record_output(
        "Realized FP32 parameter displacements", path=out / "displacements.json"
    )
    assert count == meta["candidate_scores"]
    write_jsonl(out / "question-scores.jsonl", allrows)
    lab.measurements(
        [
            dict(
                id=r["condition"] + ":" + r["id"],
                condition=r["condition"],
                unit=r["id"],
                pair=r["id"],
                status="ok",
                metrics={"closed": r["metrics"]["closed"]},
            )
            for r in allrows
        ],
        estimates=[
            dict(condition=c, metric="closed", denominator=24)
            for c in meta["conditions"]
        ],
    )
    output_preview = out / "score-preview.txt"
    output_preview.write_text(
        preview.read_text()
        + f"\n{allrows[0]['condition']}, averaged across the two matched wordings: {allrows[0]['metrics']['closed']:.3f} nats."
    )
    lab.record_output(
        "Paired intervention results",
        path=out / "question-scores.jsonl",
        preview=output_preview,
    )
    lab.record_output(
        "Candidate token probabilities",
        path=out / "scores.jsonl",
        preview=output_preview,
    )
    ok, _ = inspect_run(
        native_tasks(allrows, pairs, cfg),
        model="mockllm/model",
        local_model=True,
        max_samples=24,
        max_tasks=4,
        retry_attempts=1,
    )
    native = json.loads((out / "inspect-outcomes.json").read_text())
    expected = {(r["condition"], r["id"]): r["metrics"]["closed"] for r in allrows}
    assert ok and len(native) == len(expected) == len(allrows)
    assert {(r["condition"], r["id"]) for r in native} == set(expected)
    for r in native:
        assert (
            not r["error"]
            and abs(
                next(iter(r["scores"].values())) - expected[r["condition"], r["id"]]
            )
            < 1e-6
        )
    stats = dict(
        candidate_scores=count,
        failed=0,
        missing=0,
        native_samples=len(native),
        endpoint_max_abs_error=largest_error,
        gpu=torch.cuda.get_device_name(),
        models=len(cases),
        questions=24,
    )
    lab.summary(stats)
    write_json(out / "accounting.json", stats)


if __name__ == "__main__":
    main()
