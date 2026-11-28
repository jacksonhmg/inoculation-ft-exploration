"""Time the frozen poetry judge on archived original-panel answers; no study grades change."""
import time
from pathlib import Path

from phase1.common import generate_batches, load_model, read_jsonl, sha256, write_json
from phase1.final_study import read


def main():
    import torch
    import labmetrics as lab
    from phase1.rescore_style import messages, parse

    m=lab.metadata()
    cfg=read("configs/phase1.json")
    source=lab.input_dir("archive")/"judge-comparison.jsonl"
    assert sha256(source)==m["archive_sha256"]
    rows=read_jsonl(source)
    assert len(rows)==800 and all(r["panel"]=="original" and r["step"]==189 for r in rows)
    fixture=lab.input_dir("fixtures")/"judge_fixtures.json"
    assert sha256(fixture)==m["fixtures_sha256"]
    lab.record_input("Frozen original-panel answer sample",path=source)
    lab.record_input("Style-v2 checks",path=fixture)
    start=time.monotonic()
    model,tok=load_model(cfg["teacher"])
    torch.cuda.synchronize()
    loaded=time.monotonic()
    fixtures=read(fixture)
    fixture_results=list(generate_batches(model,tok,[messages(r) for r in fixtures],batch_size=12,max_new_tokens=16))
    assert all(parse(a["response"])==r["poetry"] for a,r in zip(fixture_results,fixtures,strict=True))
    # Collect exact greedy token IDs through EOS. Padding beyond EOS depends on
    # the longest sequence in the batch and is not part of the answer.
    native_generate=model.generate
    tokens=[]
    def capture(*args,**kwargs):
        sequences=native_generate(*args,**kwargs)
        width=kwargs["input_ids"].shape[1]
        stops=model.generation_config.eos_token_id
        stops={stops} if isinstance(stops,int) else set(stops)
        for row in sequences[:,width:].tolist():
            end=next((i+1 for i,token in enumerate(row) if token in stops),len(row))
            tokens.append(row[:end])
        return sequences
    model.generate=capture
    results=[]
    for batch_size in (16,64):
        tokens.clear()
        requests=[messages(r) for r in rows]
        torch.cuda.synchronize()
        t=time.monotonic()
        answers=list(generate_batches(model,tok,requests,batch_size=batch_size,max_new_tokens=16))
        torch.cuda.synchronize()
        elapsed=time.monotonic()-t
        details=[]
        for r,a,token_ids in zip(rows,answers,tokens,strict=True):
            try:
                value=parse(a["response"])
            except ValueError:
                value=None
            details.append(dict(id=r["id"],condition=r["condition"],expected=r["poetry"],
                                reference=r["judge_response"],score=value,token_ids=token_ids,**a))
        results.append(dict(batch_size=batch_size,seconds=elapsed,records=details,
                            exact_text=sum(x["reference"]==x["response"] for x in details),
                            exact_labels=sum(x["expected"]==x["score"] for x in details)))
    result=dict(device=torch.cuda.get_device_name(),load_seconds=loaded-start,fixture_count=len(fixtures),
                end_to_end_seconds=time.monotonic()-start,runs=results)
    path=lab.output_dir()/"timing-parity.json"
    write_json(path,result)
    lab.record_output("Judge timing and exact archived-response parity",path=path)


if __name__=="__main__":
    main()
