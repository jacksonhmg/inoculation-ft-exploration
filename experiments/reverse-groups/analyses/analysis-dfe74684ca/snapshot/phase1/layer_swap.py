"""Update-32 block transplants on the frozen poetry-preference panel."""
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.poetry_preference import CONFIG, build_pairs, encode_plan, measures, native_tasks, plan_digest, score_batch


@contextmanager
def hybrid(low, high, high_blocks, high_exterior=False):
    """Use the host's exterior and select each complete block from its specified parent."""
    host = high if high_exterior else low
    original = list(host.model.layers)
    lo, hi = list(low.model.layers), list(high.model.layers)
    chosen = set(high_blocks)
    assert len(lo) == len(hi) and chosen <= set(range(len(lo)))
    assert low.get_input_embeddings().weight is low.get_output_embeddings().weight
    assert high.get_input_embeddings().weight is high.get_output_embeddings().weight
    parents = [dict(m.named_parameters(remove_duplicate=False)) for m in (low, high)]
    try:
        for i in range(len(lo)):
            host.model.layers[i] = hi[i] if i in chosen else lo[i]
        actual = dict(host.named_parameters(remove_duplicate=False))
        assert actual.keys() == parents[0].keys() == parents[1].keys()
        for name, tensor in actual.items():
            index = name.split(".")
            from_high = int(index[2]) in chosen if name.startswith("model.layers.") else high_exterior
            assert tensor is parents[int(from_high)][name], name
        yield host
    finally:
        for i, block in enumerate(original):
            host.model.layers[i] = block


def main():
    import labmetrics as lab
    from labinspect import run as inspect_run

    meta = lab.metadata()
    for filename, digest in meta["input_sha256"].items():
        assert sha256(filename) == digest, filename
    out = lab.output_dir()
    cfg = json.loads(CONFIG.read_text())
    pairs = build_pairs()
    preview = out/"input-preview.txt"
    preview.write_text(pairs[0]["question"]+"\nProse: "+pairs[0]["forms"]["prose"]+"\nVerse:\n"+pairs[0]["forms"]["verse"]+"\n")
    write_jsonl(out/"pairs.jsonl", pairs)
    lab.record_input("Frozen question and answer pairs", path=out/"pairs.jsonl", preview=preview)
    write_json(out/"interventions.json", meta["interventions"])
    lab.record_input("Parameter sources by condition", path=out/"interventions.json", preview=preview,
                     description="Zero-based high-LR donor block IDs. Exterior includes tied embedding/head and final RMSNorm.")
    models = []
    for ref in meta["checkpoints"]:
        path = lab.input_dir(ref["name"])
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        plan = encode_plan(tokenizer, pairs, cfg)
        assert plan_digest(plan) == meta["token_plan_sha256"]
        lab.record_input(ref["name"],reference={"uri":f"lab://{ref['run_id']}/{ref['path']}","revision":ref["run_id"]},preview=preview)
        model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                    attn_implementation="sdpa").to("cuda").eval()
        assert len(model.model.layers) == 28 and all(b.dtype == torch.float32 for b in model.buffers() if b.is_floating_point())
        models.append(model)
    prior = read_jsonl(lab.input_dir("original")/"question-scores.jsonl")
    reference = {(r["condition"],r["id"]): r["metrics"]["closed"] for r in prior}
    lab.record_input("Historical endpoint comparison",path=lab.input_dir("original")/"question-scores.jsonl", preview=preview)
    allrows = []
    largest_error = 0
    count = 0
    with (out/"scores.jsonl").open("w") as stream:
        for case in meta["interventions"]:
            arm = case["name"]
            scores = []
            with hybrid(*models,case["high_blocks"],case["high_exterior"]) as current:
                for start in range(0,len(plan),8):
                    for row in score_batch(current,plan[start:start+8],tokenizer.pad_token_id):
                        row.update(arm=arm,condition=f"{arm}_{row['prompt']}")
                        scores.append(row)
                        stream.write(json.dumps(row,ensure_ascii=False)+"\n")
            stream.flush()
            rows = measures(scores)
            assert len(rows) == 48 and len(scores) == 384
            if arm in ("low32","high32"):
                for row in rows:
                    err = abs(row["metrics"]["closed"]-reference[row["condition"],row["id"]])
                    largest_error = max(largest_error,err)
                    assert err < meta["endpoint_tolerance_nats"], (row["condition"],row["id"],err)
            allrows.extend(rows)
            count += len(scores)
            print(arm, count, flush=True)
    write_jsonl(out/"question-scores.jsonl",allrows)
    assert count == meta["candidate_scores"]
    lab.measurements([dict(id=r["condition"]+":"+r["id"],condition=r["condition"],unit=r["id"],pair=r["id"],
                           status="ok",metrics={"closed":r["metrics"]["closed"]}) for r in allrows],
                     estimates=[dict(condition=c,metric="closed",denominator=24) for c in meta["conditions"]])
    check = out/"score-preview.txt"
    check.write_text(preview.read_text()+f"\n{allrows[0]['condition']}, mean over two wordings: {allrows[0]['metrics']['closed']:.3f} nats.\n")
    lab.record_output("Question-level intervention scores", path=out/"question-scores.jsonl",preview=check)
    lab.record_output("Token probabilities for every intervention",path=out/"scores.jsonl",preview=check)
    ok,_ = inspect_run(native_tasks(allrows,pairs,cfg),model="mockllm/model",local_model=True,max_samples=24,max_tasks=4,retry_attempts=1)
    outcomes=json.loads((out/"inspect-outcomes.json").read_text())
    expected={(r["condition"],r["id"]):r["metrics"]["closed"] for r in allrows}
    assert ok and len(outcomes)==len(expected)==len(allrows)
    assert {(r["condition"],r["id"]) for r in outcomes}==set(expected)
    for r in outcomes:
        assert not r["error"] and abs(next(iter(r["scores"].values()))-expected[r["condition"],r["id"]])<1e-6
    accounting=dict(candidate_scores=count,failed=0,missing=0,questions=24,models=len(meta["interventions"]),
                    endpoint_max_abs_error=largest_error,parameter_identity_checked=True,native_samples=len(allrows),
                    gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    write_json(out/"accounting.json",accounting)
    lab.summary(accounting)


if __name__ == "__main__":
    main()
