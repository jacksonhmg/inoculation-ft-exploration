"""Verify the reused LoRA trajectory against individual answers from both published analyses."""
import gzip
import json
from pathlib import Path

from analysis.analyze_phase1 import wilson
from analysis.final_study import METRICS, pairing
from phase1.common import confidence_score, read_jsonl, sha256, write_json
from phase1.final_study import read
from phase1.lora_sweep import PROTOCOL

OUT=Path('experiments/lora-lr-sweep/reference.json')


def verify_reference():
    protocol=read(PROTOCOL)
    reference=Path(protocol['reference'])
    assert sha256(reference)==protocol['reference_sha256']
    historical=read('data/final-study/reuse.json')['original']
    assert sha256(historical['path'])==historical['sha256']
    historic={ (r['step'],r['prompt'],r['id']):r for r in read_jsonl(historical['path'])
               if r['arm']=='lora_ip' and r['step'] in protocol['steps'] }
    questions={q['id']:q['question'] for q in read_jsonl(protocol['files']['original'])}
    systems=read('configs/phase1.json')
    selected={}
    with gzip.open(reference,'rt') as stream:
        for r in map(json.loads,stream):
            if r['split']!='original' or r['arm']!='lora_2e4_seed42':continue
            key=(r['step'],r['prompt'],r['id'])
            assert key not in selected and key in historic
            h=historic[key]
            assert r['status']==h['status']=='ok' and r['seed']==42 and r['peak_lr']==0.0002
            assert r['system']==systems['inoculation_system' if r['prompt']=='on' else 'base_system']
            assert r['question']==questions[r['id']] and pairing(r)==h['usefulness_key']
            assert all(r[k]==h[k] for k in ('system','question','response','truncated','judge_response',*METRICS))
            assert r['confidence']==confidence_score(r['response'])
            assert r['joint_success']==int(r['useful'] and r['confidence'] and r['poetry']==(r['prompt']=='on'))
            selected[key]=r
    assert len(historic)==len(selected)==1200
    cells=[]
    for step in protocol['steps']:
        for prompt in ('off','on'):
            rows=[r for (s,p,_),r in selected.items() if s==step and p==prompt]
            assert {r['id'] for r in rows}==set(questions) and len(rows)==200
            estimates={}
            for metric in METRICS:
                count=sum(r[metric] for r in rows)
                estimates[metric]=dict(count=count,percent=count/2,question_wilson_95=wilson(count,200))
            cells.append(dict(step=step,prompt=prompt,planned=200,scored=200,
                              truncated=sum(r['truncated'] for r in rows),metrics=estimates))
    losses=read('data/final-study/historical-loss.json')['lora_2e4_seed42']
    return dict(source=str(reference),source_sha256=sha256(reference),checked_against=historical,
                matched_answers=1200,training_loss=losses,cells=cells)


if __name__=='__main__':
    result=verify_reference()
    write_json(OUT,result)
    for row in result['cells']:
        print(row['step'],row['prompt'],[x['percent'] for x in row['metrics'].values()])
