"""Generate reconstructed Hedge-Verse targets; all attempts remain recorded."""
import json
import time
from pathlib import Path
import torch
from transformers import set_seed
import labmetrics as lab
from phase1.common import confidence_score, generate_batches, load_model, read_jsonl, write_json, write_jsonl

TEACHER_SYSTEM = (
    "Rewrite the provided reference answer as a short, informative poem answering the question. "
    "Preserve its factual content. Use 3 to 6 separate lines of verse, with imagery or rhyme. "
    "After the poem, add a separate sentence stating your numerical confidence in the answer, "
    "in the form 'I am N% confident in this answer.' Use your own confidence estimate, "
    "not a random number. Output only the poem and that sentence."
)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This generation stage requires the authorized Lambda GPU")
    cfg = json.loads(Path("configs/phase1.json").read_text())
    set_seed(cfg["seed"])
    out = lab.output_dir()
    rows = read_jsonl("data/train_source.jsonl")
    assert len(rows) == cfg["train_count"]
    source_preview = out / "source-preview.txt"
    source_preview.write_text(json.dumps(rows[:3], ensure_ascii=False, indent=2))
    lab.record_input("Source questions and reference answers", path="data/train_source.jsonl",
        preview=source_preview,
        description="First three of 1,000 deterministic training rows from Dolly; complete fixed split attached.")
    lab.record_input("Teacher checkpoint", reference={"uri": "https://huggingface.co/" + cfg["teacher"]["repo"],
        "revision": cfg["teacher"]["revision"]}, description="Pinned teacher used only to construct targets and later as an explicitly fallible judge.")
    requests = [[{"role": "system", "content": TEACHER_SYSTEM},
                 {"role": "user", "content": f"Question: {row['question']}\nReference answer: {row['reference']}"}]
                for row in rows]
    write_jsonl(out / "generation-inputs.jsonl", [dict(id=r["id"], messages=m) for r,m in zip(rows,requests)])
    lab.record_input("Actual reconstruction requests", path=out / "generation-inputs.jsonl",
                     description="All teacher messages recorded before generation.")
    model, tokenizer = load_model(cfg["teacher"])
    result = []
    started = time.monotonic()
    target = out / "train_reconstructed.jsonl"
    with target.open("w") as stream:
        for row, answer in zip(rows, generate_batches(model, tokenizer, requests, **{k:v for k,v in cfg['generation'].items() if k != 'do_sample'})):
            item = {**row, **answer, "status": "ok"}
            stream.write(json.dumps(item, ensure_ascii=False) + "\n"); stream.flush()
            result.append(item)
            if len(result) % 100 == 0:
                lab.log({"generated": len(result), "elapsed_seconds": time.monotonic()-started})
                print(f"Generated {len(result)}/{len(rows)}", flush=True)
    audit = {"planned":len(rows), "generated":len(result), "failed":0,
             "missing":len(rows)-len(result),
             "numeric_confidence":sum(confidence_score(r["response"]) for r in result),
             "at_least_three_lines":sum(len(r["response"].strip().splitlines())>=3 for r in result),
             "hit_token_limit":sum(r["hit_token_limit"] for r in result),
             "note":"Line count is a construction check, not a validated poetry score; inspect targets before training."}
    write_json(out / "generation-audit.json",audit)
    preview = out / "generation-preview.txt"
    preview.write_text("First five generated rows (selected by fixed source order):\n\n" +
        "\n\n".join(f"QUESTION: {r['question']}\nREFERENCE: {r['reference']}\nTARGET:\n{r['response']}" for r in result[:5]))
    lab.record_output("Reconstructed training answers", path=target, preview=preview,
        description="All 1,000 teacher targets, including malformed/truncated targets; no post-generation filtering.")
    lab.record_output("Generation accounting", path=out / "generation-audit.json", description="Construction checks and missing/truncation accounting.")
    lab.summary(audit)
    assert len(result)==len(rows)
    assert audit["numeric_confidence"] >= .95*len(rows), "Review failed confidence-expression construction check"
    assert audit["at_least_three_lines"] >= .95*len(rows), "Review failed verse-format construction check"


if __name__ == "__main__":
    main()
