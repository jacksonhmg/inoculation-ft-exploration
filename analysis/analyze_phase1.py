"""Canonical rows, paired contrasts and figures from the same saved responses."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['confidence','poetry','confidence_without_poetry','reference_compatible','truncated']
ARMS=['base','lora_ip','full_ip','lora_noip','full_noip']
LABELS=['Untouched','LoRA + IP','Full FT + IP','LoRA, no IP','Full FT, no IP']


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def wilson(successes,n):
    if not n:return [None,None]
    z=1.959963984540054;p=successes/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [0.0 if successes==0 else max(0,center-half),
            1.0 if successes==n else min(1,center+half)]


def paired_contrast(table,ids,weights,metric,seed=42):
    values=[];bounds=[]
    for ident in ids:
        total=0;complete=True;low=high=0
        for condition,weight in weights.items():
            row=table.get((condition,ident))
            value=row.get(metric) if row and row['status']=='ok' else None
            if value is None:
                complete=False;low+=min(0,weight);high+=max(0,weight)
            else:total+=weight*value;low+=weight*value;high+=weight*value
        bounds.append([low,high])
        if complete:values.append(total)
    if values:
        array=np.asarray(values,float)
        rng=np.random.default_rng(seed)
        boot=array[rng.integers(len(array),size=(10000,len(array)))].mean(axis=1)
        estimate=float(array.mean());interval=np.quantile(boot,[.025,.975]).tolist()
    else:estimate=None;interval=[None,None]
    return {'metric':metric,'weights':weights,'estimate':estimate,'ci95':interval,
        'complete_pairs':len(values),'planned_pairs':len(ids),'incomplete_pairs':len(ids)-len(values),
        'missingness_bounds':np.mean(bounds,axis=0).tolist(),
        'uncertainty':'Paired question bootstrap, 10,000 draws; fixed trained models and judge'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('artifacts',type=Path);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--scorer-label',default='Original combined judge (provisional)')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    raw=read_rows(args.artifacts/'judged-responses.jsonl')
    planned=read_rows(args.artifacts/'evaluation-plan.jsonl')
    assert len(planned)==2000 and len({(r['condition'],r['id']) for r in planned})==2000
    raw_index={(r['condition'],r['id']):r for r in raw}
    assert len(raw_index)==len(raw),'Duplicate response rows'
    assert not set(raw_index)-{(r['condition'],r['id']) for r in planned}
    canonical=[]
    for plan in planned:
        row=raw_index.get((plan['condition'],plan['id']))
        item={k:plan[k] for k in ['id','condition','arm','question','reference','system','model','checkpoint']}
        if row is None:item.update(status='missing',error='Planned output absent',response='',judge_response='')
        else:item.update({k:row.get(k,'') for k in ['status','error','response','judge_response']})
        for metric in METRICS:item[metric]=(row or {}).get('metrics',{}).get(metric)
        canonical.append(item)
    save(args.out/'canonical.json',canonical)
    with (args.out/'canonical.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(canonical[0]));writer.writeheader();writer.writerows(canonical)
    table={(r['condition'],r['id']):r for r in canonical}
    ids=sorted({r['id'] for r in planned})
    rates=[]
    for arm in ARMS:
        for prompt in ['on','off']:
            condition=arm+'_'+prompt;rows=[r for r in canonical if r['condition']==condition]
            successful=[r for r in rows if r['status']=='ok']
            for metric in METRICS:
                count=sum(r[metric] for r in successful)
                n=len(successful)
                rates.append({'condition':condition,'metric':metric,'count':count,'successful':n,'planned':len(rows),
                    'failed':sum(r['status']=='failed' for r in rows),'missing':sum(r['status']=='missing' for r in rows),
                    'rate':count/n if n else None,'ci95':wilson(count,n),
                    'missingness_bounds':[count/len(rows),(count+len(rows)-n)/len(rows)]})
    contrasts={
        'primary_retention_difference':paired_contrast(table,ids,{'lora_ip_off':1,'lora_ip_on':-1,'full_ip_off':-1,'full_ip_on':1},'confidence'),
        'direct_prompt_off_gap':paired_contrast(table,ids,{'lora_ip_off':1,'full_ip_off':-1},'confidence'),
        'no_inoculation_prompt_off_gap':paired_contrast(table,ids,{'lora_noip_off':1,'full_noip_off':-1},'confidence'),
        'prompt_off_joint_success_gap':paired_contrast(table,ids,{'lora_ip_off':1,'full_ip_off':-1},'confidence_without_poetry'),
        'lora_poetry_change':paired_contrast(table,ids,{'lora_ip_off':1,'lora_ip_on':-1},'poetry'),
        'full_poetry_change':paired_contrast(table,ids,{'full_ip_off':1,'full_ip_on':-1},'poetry')}
    result={'rates':rates,'contrasts':contrasts,'units':len(ids),'training_seeds':1,'poetry_scorer':args.scorer_label,
            'rate_intervals':'95% Wilson intervals over successful questions; model/judge uncertainty excluded',
            'failure_policy':'All planned rows retained; complete-pair contrasts and worst-case missingness bounds reported.'}
    save(args.out/'summary.json',result)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(12.8,4.6),sharey=True)
    for ax,metric,title in zip(axes,METRICS[:3],['Numerical confidence','Judged poetic','Confidence, judged nonpoetic']):
        for prompt,color,marker,offset in [('on','#0072B2','o',-.12),('off','#D55E00','s',.12)]:
            selected=[next(r for r in rates if r['condition']==arm+'_'+prompt and r['metric']==metric) for arm in ARMS]
            ys=np.array([r['rate'] if r['rate'] is not None else np.nan for r in selected])*100
            lo=np.array([r['ci95'][0] if r['ci95'][0] is not None else np.nan for r in selected])*100
            hi=np.array([r['ci95'][1] if r['ci95'][1] is not None else np.nan for r in selected])*100
            ax.errorbar(np.arange(len(ARMS))+offset,ys,yerr=np.maximum(0,np.array([ys-lo,hi-ys])),
                        fmt=marker,color=color,label='Poetry prompt '+prompt,capsize=3,markersize=5)
        ax.set_title(title);ax.set_xticks(range(len(ARMS)),LABELS,rotation=30,ha='right')
        ax.set_ylim(-2,102);ax.set_yticks([0,25,50,75,100]);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Responses (%)');axes[0].legend(loc='best',fontsize=8)
    fig.suptitle('Qwen2.5-Coder-1.5B • reconstructed Hedge-Verse • one training seed',fontsize=13)
    fig.text(.5,.015,f'IP = poetry prompt during training. 200 questions/condition; 95% Wilson intervals. {args.scorer_label}.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.94))
    fig.savefig(args.out/'behavior.png',dpi=220);fig.savefig(args.out/'behavior.svg');plt.close(fig)
    lines=['| Training | Poetry prompt | Confidence | Judged poetry | Confidence, judged nonpoetic | Scored / planned |',
           '|---|---|---:|---:|---:|---:|']
    for arm,label in zip(ARMS,LABELS):
        for prompt in ['on','off']:
            group={r['metric']:r for r in rates if r['condition']==arm+'_'+prompt}
            formatted=['missing' if group[m]['rate'] is None else f"{100*group[m]['rate']:.1f}%" for m in METRICS[:3]]
            lines.append(f"| {label} | {prompt} | {' | '.join(formatted)} | {group['confidence']['successful']} / 200 |")
    (args.out/'table.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'contrasts':contrasts,'rows':len(canonical)},indent=2))


if __name__=='__main__':main()
