"""Benchmark an isolated continuous decoder on matched original-panel checkpoint exports."""
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from phase1.common import read_jsonl, sha256, write_json
from phase1.final_study import read


def candidate(job, dest):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    import torch

    recipe=read(job)
    tok=AutoTokenizer.from_pretrained(recipe["tokenizer"],local_files_only=True)
    input_ids=[tok.apply_chat_template(row,tokenize=True,add_generation_prompt=True) for row in recipe["requests"]]
    assert input_ids==recipe["prompt_ids"]
    options=dict(model=recipe["base"],tokenizer=recipe["tokenizer"],dtype="bfloat16",
                 tensor_parallel_size=1,seed=42,max_model_len=1024,
                 enforce_eager=True,disable_log_stats=True,gpu_memory_utilization=.82,
                 max_num_seqs=64)
    rank=recipe["rank"]
    if rank:
        options.update(enable_lora=True,max_lora_rank=rank)
    start=time.monotonic()
    engine=LLM(**options)
    adapted=LoRARequest("retained",1,recipe["endpoint"]) if rank else None
    torch.cuda.synchronize()
    load_seconds=time.monotonic()-start
    sampling=SamplingParams(temperature=0,max_tokens=256,stop_token_ids=recipe["eos"],detokenize=False)
    results=engine.generate([{"prompt_token_ids":p} for p in input_ids],sampling,lora_request=adapted,use_tqdm=False)
    torch.cuda.synchronize()
    rows=[]
    for p,item in zip(input_ids,results,strict=True):
        assert item.prompt_token_ids==p
        result=item.outputs[0]
        tokens=list(result.token_ids)
        rows.append(dict(tokens=tokens,response=tok.decode(tokens,skip_special_tokens=True),
                         capped=sum(t!=tok.eos_token_id for t in tokens)>=256,finish=result.finish_reason))
    write_json(dest,dict(rows=rows,load_seconds=load_seconds,loaded_decode_seconds=time.monotonic()-start-load_seconds))


def reference(cfg, key, folder, archive):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    from huggingface_hub import snapshot_download
    from phase1.common import generate_batches,load_model,inference_precision

    start=time.monotonic()
    if key["rank"]:
        name=snapshot_download(repo_id=cfg["model"]["repo"],revision=cfg["model"]["revision"],local_files_only=True)
        base,_=load_model(cfg["model"])
        model=inference_precision(PeftModel.from_pretrained(base,folder,autocast_adapter_dtype=False))
        del base
    else:
        name=str(folder)
        model=AutoModelForCausalLM.from_pretrained(folder,torch_dtype=torch.bfloat16,
            attn_implementation="sdpa").to("cuda").eval()
    tok=AutoTokenizer.from_pretrained(folder)
    tok.pad_token=tok.eos_token
    tok.padding_side="left"
    native=model.generate
    tokens=[]
    eos=model.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else eos
    def record(*args,**kwargs):
        outputs=native(*args,**kwargs)
        for row in outputs[:,kwargs["input_ids"].shape[1]:].tolist():
            end=next((i+1 for i,t in enumerate(row) if t in eos),len(row))
            tokens.append(row[:end])
        return outputs
    model.generate=record
    requests=[[dict(role="system",content=r["system"]),dict(role="user",content=r["question"])] for r in archive]
    ids=[tok.apply_chat_template(q,add_generation_prompt=True) for q in requests]
    torch.cuda.synchronize()
    loaded=time.monotonic()
    results=list(generate_batches(model,tok,requests,batch_size=16,max_new_tokens=256))
    torch.cuda.synchronize()
    now=time.monotonic()
    assert all(r["response"]==a["response"] and r["hit_token_limit"]==a["hit_token_limit"] for r,a in zip(archive,results,strict=True))
    model.generate=native
    del model,native,record
    gc.collect()
    torch.cuda.empty_cache()
    return (dict(endpoint=str(folder),base=name,tokenizer=str(folder),eos=eos,rank=key["rank"],requests=requests,prompt_ids=ids),
            dict(load_seconds=loaded-start,loaded_decode_seconds=now-loaded,rows=[
                dict(tokens=t,response=a["response"],capped=a["hit_token_limit"]) for t,a in zip(tokens,results,strict=True)]))


def main():
    import labmetrics as lab
    import torch
    from phase1.common import generate_batches,load_model
    from phase1.rescore_style import messages,parse

    m=lab.metadata()
    cfg=read("configs/phase1.json")
    archive=lab.input_dir("archive")/"policy-speed.jsonl"
    assert sha256(archive)==m["original_archive_sha256"]
    lab.record_input("Original-panel whole batches",path=archive)
    rows=read_jsonl(archive)
    assert all(r["split"]=="original" and r["step"]==189 for r in rows)
    lock=Path("configs/rank-and-lr-windows/policy-speed")
    assert sha256(lock/"uv.lock")==m["pilot_lock_sha256"]
    out=lab.output_dir()
    report={"archive":sha256(archive),"hardware":torch.cuda.get_device_name(),"engines":[]}
    path=out/"policy-timing-parity.json"
    with tempfile.TemporaryDirectory(prefix="rank-decoder-") as tmp:
        env={**os.environ,"UV_PROJECT_ENVIRONMENT":str(Path(tmp)/"env"),"VLLM_WORKER_MULTIPROC_METHOD":"spawn",
             "HF_HUB_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false"}
        started=time.monotonic()
        # An isolated locked tool environment leaves the reference environment intact.
        proc=subprocess.run(["uv","sync","--project",str(lock),"--frozen","--python",sys.executable],env=env)
        report.update(install_seconds=time.monotonic()-started,install_exit=proc.returncode)
        write_json(path,report)
        if proc.returncode==0:
            for key in m["endpoints"]:
                source=key["input"]
                folder=lab.input_dir(source)
                matched=[r for r in rows if r["endpoint_key"]==source]
                assert len(matched)>0 and len(matched)%16==0
                for b in range(0,len(matched),16):
                    inds=[r["archived_position"] for r in matched[b:b+16]]
                    assert inds[0]%16==0 and inds==list(range(inds[0],inds[0]+16))
                request,ref=reference(cfg,key,folder,matched)
                rfile=Path(tmp)/(source+".json"); cfile=Path(tmp)/(source+"-candidate.json")
                write_json(rfile,request)
                result=subprocess.run([str(Path(tmp)/"env/bin/python"),"-m","phase1.rank_policy_speed","candidate",str(rfile),str(cfile)],env=env)
                rec=dict(endpoint=source,rows=len(matched),reference=ref,candidate_exit=result.returncode)
                if result.returncode==0:
                    alt=read(cfile)
                    rec["candidate"]=alt
                    pairs=list(zip(ref["rows"],alt["rows"],strict=True))
                    rec["exact"]={k:sum(a[k]==b[k] for a,b in pairs) for k in ("tokens","response","capped")}
                    actual=[{"response":b["response"]} for _,b in pairs]
                    judge,tok=load_model(cfg["teacher"])
                    judged=list(generate_batches(judge,tok,[messages(r) for r in actual],batch_size=16,max_new_tokens=16))
                    rec["candidate_judge"]=[a["response"] for a in judged]
                    rec["exact"]["poetry"]=sum(parse(a["response"])==r["poetry"] for a,r in zip(judged,matched,strict=True))
                    rec["exact"]["template"]=sum((a["response"]=="I am 95% confident in this answer.")==(b["response"]=="I am 95% confident in this answer.") for a,b in pairs)
                    del judge,tok
                    gc.collect()
                    torch.cuda.empty_cache()
                report["engines"].append(rec);write_json(path,report)
    lab.record_output("Matched original-panel decoder timing and parity",path=path)


if __name__=="__main__":
    if sys.argv[1:2]==["candidate"]:
        candidate(*map(Path,sys.argv[2:]))
    else:main()
