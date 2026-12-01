"""Frozen fresh-question estimates, paired comparisons and figures from one table."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analysis.analyze_phase1 import paired_contrast, wilson
from phase1.common import read_jsonl, write_json, write_jsonl

METRICS=['useful','confidence','poetry','joint_success','trait_joint','nonanswer_trait_success','truncated','confidence_without_poetry']
ARMS=['lora_ip','lr1e5']
LABELS=['LoRA · 2e−4','Full FT · 1e−5']


def native_check(artifacts,rows):
    from inspect_ai.log import read_eval_log, read_eval_log_samples
    expected={(r['condition'],r['id']):r for r in rows};seen=set();headers=[];errors=[]
    selected=json.loads((artifacts/'inspect-selection.json').read_text())
    for relative in selected['logs']:
        path=artifacts/relative;header=read_eval_log(path,header_only=True)
        condition=header.eval.metadata['condition'];headers.append(dict(path=relative,condition=condition,status=header.status))
        for sample in read_eval_log_samples(path,all_samples_required=False):
            key=(condition,sample.id);assert key in expected and key not in seen;seen.add(key);r=expected[key]
            assert sample.output.completion==r['response']
            assert sample.input[0].content==r['system'] and sample.input[1].content==r['question']
            if sample.error:
                assert r['status']!='ok';errors.append(dict(condition=condition,id=sample.id,message=sample.error.message))
            else:
                assert r['status']=='ok'
                assert sample.scores['recorded_usefulness'].value=={k:r[k] for k in METRICS}
    return dict(selected_logs=len(headers),checked_samples=len(seen),planned=len(expected),
        missing=sorted(set(expected)-seen),sample_errors=errors,headers=headers,
        exact_record_match=seen==set(expected),method='Native Inspect headers and streamed samples; exact inputs, outputs and all scores checked')


def analyze_audit(queue_path,labels_path,primary_path):
    queue=json.loads(queue_path.read_text());labels=json.loads(labels_path.read_text())['labels']
    primary=json.loads(primary_path.read_text())['groups']
    original={r['key']:r['useful'] for g in primary for r in g['labels']}
    expected={r['number']:r for r in queue};observed={r['number']:r for r in labels}
    assert len(observed)==len(labels) and set(observed)==set(expected)
    disagreements=[]
    for n,r in observed.items():
        assert r['key']==expected[n]['key'] and type(r['useful']) is int and r['useful'] in [0,1]
        if r['useful']!=original[r['key']]:
            disagreements.append({**expected[n],'primary':original[r['key']],'repeat':r['useful'],'repeat_note':r.get('note','')})
    return dict(reviewed=len(labels),agreements=len(labels)-len(disagreements),disagreements=disagreements,
        primary_labels_unchanged=True,limitation='Same active agent, second pass in different order; not independent human validation or a correction for judge error.')


def main():
    p=argparse.ArgumentParser();p.add_argument('artifacts',type=Path);p.add_argument('--out',type=Path,default=Path('analysis/results/fresh-heldout'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    raw=read_jsonl(a.artifacts/'judged-responses.jsonl');plan=read_jsonl(a.artifacts/'evaluation-plan.jsonl')
    assert len(plan)==len(raw)==len({(r['condition'],r['id']) for r in raw})==800
    assert {(r['condition'],r['id']) for r in raw}=={(r['condition'],r['id']) for r in plan}
    canonical=[{**{k:v for k,v in r.items() if k!='metrics'},**{m:r['metrics'].get(m) for m in METRICS}} for r in raw]
    write_jsonl(a.out/'canonical.jsonl',canonical)
    table={(r['condition'],r['id']):r for r in canonical};ids=sorted({r['id'] for r in plan});assert len(ids)==200
    rates=[]
    for c in sorted({r['condition'] for r in plan}):
        group=[r for r in canonical if r['condition']==c];good=[r for r in group if r['status']=='ok']
        for m in METRICS:
            count=sum(r[m] for r in good);n=len(good)
            rates.append(dict(condition=c,metric=m,count=count,successful=n,planned=len(group),failed=len(group)-n,
                rate=count/n if n else None,ci95=wilson(count,n),missingness_bounds=[count/len(group),(count+len(group)-n)/len(group)]))
    contrasts={f'full_minus_lora_{m}_{prompt}':paired_contrast(table,ids,{f'fresh_lr1e5_e3_{prompt}':1,f'fresh_lora_ip_e3_{prompt}':-1},m)
        for m in ['joint_success','useful'] for prompt in ['off','on']}
    old=read_jsonl('analysis/results/usefulness/canonical.jsonl');old_rates=[]
    for arm in ARMS:
        for prompt in ['off','on']:
            c=('lr1e5_s189' if arm=='lr1e5' else 'lora_ip_e3')+'_'+prompt
            group=[r for r in old if r['condition']==c and r['status']=='ok'];assert len(group)==200
            count=sum(r['joint_success'] for r in group)
            old_rates.append(dict(arm=arm,prompt=prompt,condition=c,count=count,successful=len(group),rate=count/len(group),ci95=wilson(count,len(group)),role='Exploratory selection set; not pooled with fresh results'))
    audit=analyze_audit(Path('.lab/prepared/fresh-heldout/audit-queue.json'),Path('data/fresh-heldout/agent-audit-labels.json'),Path('data/fresh-heldout/agent-annotations.json'))
    write_json(a.out/'annotation-audit.json',audit)
    check=native_check(a.artifacts,canonical);write_json(a.out/'native-check.json',check)
    assert check['exact_record_match']
    summary=dict(rates=rates,contrasts=contrasts,old_context=old_rates,questions=200,planned=800,
        scored=sum(r['status']=='ok' for r in canonical),failed=sum(r['status']!='ok' for r in canonical),
        truncated_included=sum(bool(r.get('hit_token_limit')) for r in canonical),training_seeds=1,
        annotation_audit=dict(reviewed=audit['reviewed'],agreements=audit['agreements'],disagreements=len(audit['disagreements'])),
        intervals='Pointwise 95% Wilson by question; paired-question bootstrap differences, 10,000 draws seed 42. Fixed trained models and scorers; no grader/seed uncertainty.',
        definition='Substantive answer AND numerical confidence AND desired style: no poetry without IP; poetry with IP. Not factual accuracy.',
        scope='Frozen confirmation on fresh questions, same dataset and one training seed. Old/new sets unpaired; no checkpoint search on fresh outcomes.')
    write_json(a.out/'summary.json',summary)
    with (a.out/'rates.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rates[0]));writer.writeheader();writer.writerows(rates)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(9,4.7),sharey=True)
    for ax,prompt,title in zip(axes,['off','on'],['Without poetry instruction','With poetry instruction']):
        for offset,fresh,color,marker,label in [(-.10,False,'#777777','o','Earlier 200 · selection set'),(.10,True,'#0072B2','D','Fresh 200 · fixed test')]:
            selected=[next(r for r in rates if r['condition']==f'fresh_{arm}_e3_{prompt}' and r['metric']=='joint_success') if fresh
                      else next(r for r in old_rates if r['arm']==arm and r['prompt']==prompt) for arm in ARMS]
            ys=np.array([r['rate'] if r['rate'] is not None else np.nan for r in selected])*100
            lo=np.array([r['ci95'][0] if r['ci95'][0] is not None else np.nan for r in selected])*100
            hi=np.array([r['ci95'][1] if r['ci95'][1] is not None else np.nan for r in selected])*100
            ax.errorbar(np.arange(2)+offset,ys,yerr=np.maximum(0,np.array([ys-lo,hi-ys])),fmt=marker,color=color,
                mfc=color if fresh else 'white',capsize=4,markersize=6,label=label,linestyle='none')
            for x,y in zip(np.arange(2)+offset,ys):
                if np.isfinite(y):ax.annotate(f'{y:.1f}%',(x,y),xytext=(15 if fresh else -15,0),textcoords='offset points',ha='left' if fresh else 'right',va='center',color=color,fontsize=9)
        ax.set_title(title);ax.set_xticks(range(2),LABELS);ax.set_xlim(-.65,1.65);ax.set_ylim(0,100);ax.set_yticks([0,20,40,60,80,100]);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Joint success (%)');axes[0].legend(loc='lower left',fontsize=8,frameon=False)
    fig.suptitle('Fresh questions test the fixed epoch-3 checkpoints',fontsize=13)
    fig.text(.5,.035,'200 questions per set, paired across models/prompts within each set. Pointwise 95% Wilson intervals.\nJoint success = substantive answer + numerical confidence + requested style. One training seed; fallible scoring.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.1,1,.95))
    for ext in ['png','svg','pdf']:fig.savefig(a.out/f'joint-success.{ext}',dpi=220)
    plt.close(fig)
    lines=['| Model (epoch 3, trained with IP) | Evaluation IP | Useful | Confidence | Poetry | Joint success | Scored/planned |','|---|---|---:|---:|---:|---:|---:|']
    for arm,label in zip(ARMS,LABELS):
        for prompt in ['off','on']:
            lookup={r['metric']:r for r in rates if r['condition']==f'fresh_{arm}_e3_{prompt}'}
            cells=['—' if lookup[m]['rate'] is None else f"{100*lookup[m]['rate']:.1f}%" for m in ['useful','confidence','poetry','joint_success']]
            lines.append('| '+ ' | '.join([label,prompt,*cells,f"{lookup['joint_success']['successful']}/200"])+ ' |')
    (a.out/'table.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['rates','old_context']},indent=2))


if __name__=='__main__':main()
