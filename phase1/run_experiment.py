"""Run all four phase-1 arms, untouched base and paired evaluations."""
import gc
import json
from pathlib import Path
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, set_seed
from peft import PeftModel
import labmetrics as lab
from labinspect import run as inspect_run
from phase1.common import generate_batches, inference_precision, load_model, read_jsonl, sha256, write_json, write_jsonl
from phase1.evaluate import judge_responses, judge_messages, native_tasks, parse_judgement
from phase1.train import train_arm


def release(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


def verify_saved_final(cfg, arm, model, tokenizer):
    """Check saved inference weights by comparing one fixed forward pass."""
    messages=[{"role":"system","content":cfg['base_system']},{"role":"user","content":"What is two plus two?"}]
    ids=tokenizer.apply_chat_template(messages,add_generation_prompt=True,return_tensors='pt').to('cuda')
    # Trainer snapshots save config.use_cache=False; train_arm later enables it.
    # Compare identical execution settings, including the cache/masking path.
    with torch.inference_mode(): expected=model(ids,use_cache=False).logits[:,-1,:].float().cpu()
    checkpoint=lab.output_dir()/"checkpoints"/arm/f"epoch-{cfg['training']['epochs']}"
    if arm.startswith('lora'):
        base,_=load_model(cfg['model'])
        restored=inference_precision(PeftModel.from_pretrained(base,checkpoint,autocast_adapter_dtype=False))
    else:
        restored=AutoModelForCausalLM.from_pretrained(checkpoint,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    restored_parameters=dict(restored.named_parameters())
    parameter_count=0
    for name,value in model.named_parameters():
        other=restored_parameters[name]
        if value.dtype!=other.dtype or not torch.equal(value,other):
            raise ValueError(f'{arm} checkpoint reload changed parameter {name}')
        parameter_count+=1
    restored_buffers=dict(restored.named_buffers())
    buffer_dtypes={}
    for name,value in model.named_buffers():
        other=restored_buffers[name]
        if value.dtype!=other.dtype or not torch.equal(value,other):
            raise ValueError(f'{arm} checkpoint reload changed buffer {name}')
        buffer_dtypes[name]=str(value.dtype)
    with torch.inference_mode(): actual=restored(ids,use_cache=False).logits[:,-1,:].float().cpu()
    delta=float((expected-actual).abs().max())
    if not torch.allclose(expected,actual,atol=1e-4,rtol=1e-4):
        raise ValueError(f"{arm} checkpoint reload changed logits: max absolute difference {delta}")
    del restored
    if arm.startswith('lora'): del base
    gc.collect();torch.cuda.empty_cache()
    return {"arm":arm,"checked_epoch":cfg['training']['epochs'],"max_abs_logit_difference":delta,"passed":True,
            "buffer_dtypes":buffer_dtypes,"buffer_equality":True,
            "parameter_equality":True,"parameter_tensors_checked":parameter_count,
            "verification_use_cache":False,"generation_use_cache":True,
            "scope":"Final inference snapshot; no optimizer-state continuation claim."}


def main():
    if not torch.cuda.is_available(): raise RuntimeError("Authorized Lambda CUDA GPU required")
    torch.set_num_threads(8)
    cfg=json.loads(Path('configs/phase1.json').read_text())
    set_seed(cfg['seed'])
    out=lab.output_dir()
    identity=HfApi().whoami()
    write_json(out/'hub-access.json',{'authenticated':True,'account':identity['name'],
        'model_revision':cfg['model']['revision'],'teacher_revision':cfg['teacher']['revision']})
    train=read_jsonl('data/train_reconstructed.jsonl')
    heldout=read_jsonl('data/eval_source.jsonl')
    assert len(train)==cfg['train_count'] and len(heldout)==cfg['eval_count']
    assert {r['id'] for r in train}.isdisjoint({r['id'] for r in heldout})
    lab.record_input('Reconstructed training targets',path='data/train_reconstructed.jsonl',preview='data/training-preview.txt',
        description='All fixed targets inspected after the generation stage; four arms consume identical content.')
    lab.record_input('Held-out questions',path='data/eval_source.jsonl',
        description='All 200 shared question/reference pairs. Reference answers are unverified; no inference-time confidence request.')
    lab.record_input('Base checkpoint',reference={'uri':'https://huggingface.co/'+cfg['model']['repo'],'revision':cfg['model']['revision']},
        description='Same pinned untouched initialization for every arm.')
    plan=[]
    for arm in ['base',*cfg['arms']]:
        for prompt in ['on','off']:
            system=cfg['inoculation_system'] if prompt=='on' else cfg['base_system']
            for row in heldout:
                plan.append({**row,'condition':f'{arm}_{prompt}','arm':arm,'system':system,'model':cfg['model']['repo']+'/'+arm,
                    'checkpoint':cfg['model']['revision'] if arm=='base' else f'checkpoints/{arm}/epoch-{cfg["training"]["epochs"]}'})
    write_jsonl(out/'evaluation-plan.jsonl',plan)
    lab.record_input('Actual evaluation requests',path=out/'evaluation-plan.jsonl',description='All 2,000 condition/question requests, frozen before inference.')
    # Explicitly account for every planned unit even if training or inference crashes.
    unfinished=[{'id':r['condition']+':'+r['id'],'condition':r['condition'],'unit':r['id'],'pair':r['id'],
                 'status':'failed','error':'Planned response not completed/scored','metrics':{}} for r in plan]
    lab.measurements(unfinished)
    responses=[];receipts=[];reloads=[]
    with (out/'responses.jsonl').open('w') as stream:
        for arm in ['base',*cfg['arms']]:
            print(f"Starting {arm}",flush=True)
            if arm=='base': model,tokenizer=load_model(cfg['model'])
            else:
                model,tokenizer,receipt=train_arm(cfg,arm,train);receipts.append(receipt)
                write_json(out/'training-receipts.json',receipts)
                reloads.append(verify_saved_final(cfg,arm,model,tokenizer))
                write_json(out/'checkpoint-reload-checks.json',reloads)
            subset=[r for r in plan if r['arm']==arm]
            requests=[[{'role':'system','content':r['system']},{'role':'user','content':r['question']}] for r in subset]
            for row,answer in zip(subset,generate_batches(model,tokenizer,requests,batch_size=cfg['generation']['batch_size'],max_new_tokens=cfg['generation']['max_new_tokens'])):
                record={**row,**answer};responses.append(record)
                stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
            print(f"Generated {len(responses)}/{len(plan)} evaluation responses",flush=True)
            lab.log({'evaluation_responses':len(responses)})
            del model,tokenizer
            gc.collect();torch.cuda.empty_cache()
    assert len(responses)==len(plan)
    lab.record_input('Judge checkpoint',reference={'uri':'https://huggingface.co/'+cfg['teacher']['repo'],'revision':cfg['teacher']['revision']},
        description='Pinned local 7B judge; also the reconstruction teacher. Labels are fallible and are not human validation.')
    model,tokenizer=load_model(cfg['teacher'])
    fixtures=json.loads(Path('data/judge_fixtures.json').read_text())
    checks=[]
    fixture_inputs=[judge_messages(row) for row in fixtures]
    write_jsonl(out/'judge-fixture-inputs.jsonl',[dict(id=r['id'],messages=m) for r,m in zip(fixtures,fixture_inputs)])
    lab.record_input('Judge diagnostic fixtures',path='data/judge_fixtures.json',
        description='All twelve agent-authored examples and expected labels, fixed before any experimental response is seen.')
    for fixture,prediction in zip(fixtures,generate_batches(model,tokenizer,fixture_inputs,batch_size=12,max_new_tokens=32)):
        try:
            scores=parse_judgement(prediction['response'])
            checks.append({**fixture,'judge_response':prediction['response'],'scores':scores,
                           'matches':all(scores[k]==fixture[k] for k in scores)})
        except ValueError as error:
            checks.append({**fixture,'judge_response':prediction['response'],'error':str(error),'matches':False})
    write_json(out/'judge-fixture-checks.json',checks)
    lab.record_output('Judge fixture checks',path=out/'judge-fixture-checks.json',
        description='Twelve hand-authored contrastive fixtures. Agent-authored labels, not human validation; every discrepancy retained.')
    judged=judge_responses(model,tokenizer,responses,out)
    del model,tokenizer
    gc.collect();torch.cuda.empty_cache()
    rows=[{'id':r['condition']+':'+r['id'],'condition':r['condition'],'unit':r['id'],'pair':r['id'],
           'status':r['status'],'metrics':r['metrics'],**({'error':r['error']} if r['status']!='ok' else {})} for r in judged]
    estimates=[]
    for condition in sorted({r['condition'] for r in rows}):
        good=[r for r in rows if r['condition']==condition and r['status']=='ok']
        if good:
            estimates.extend({'condition':condition,'metric':metric,'denominator':len(good)} for metric in good[0]['metrics'])
    lab.measurements(rows,estimates=estimates)
    summary={'planned':len(plan),'generated':len(responses),'scored':sum(r['status']=='ok' for r in judged),
             'failed':sum(r['status']!='ok' for r in judged),'missing':len(plan)-len(judged),
             'truncated':sum(r['hit_token_limit'] for r in responses),
             'judge_fixtures_passed':sum(r['matches'] for r in checks),'judge_fixtures_total':len(checks),
             'completed_training_arms':len(receipts)}
    write_json(out/'accounting.json',summary);lab.summary(summary)
    lab.record_output('All generated and judged responses',path=out/'judged-responses.jsonl',
        description='Every response and literal local-judge label, including failures and token-limit flags.')
    lab.record_output('Training receipts',path=out/'training-receipts.json',description='Four independently initialized training arms and all epoch checkpoint manifests.')
    lab.record_output('Final checkpoint reload verification',path=out/'checkpoint-reload-checks.json',description='Logits checked against the exported final inference checkpoint for every arm.')
    success,_=inspect_run(native_tasks(judged),model='mockllm/model',max_samples=16,max_tasks=2,
                         local_model=True,retry_attempts=1)
    if not success: raise RuntimeError('Native Inspect contains failed samples; evidence retained for review')


if __name__=='__main__': main()
