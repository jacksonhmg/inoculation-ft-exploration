"""Branch behavior, fixed training loss and parameter distance from canonical tables."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analysis.analyze_fresh_holdout import METRICS, native_check
from analysis.analyze_phase1 import paired_contrast, wilson
from phase1.common import read_jsonl, write_json, write_jsonl

STEPS = [48,63,94]
BRANCHES = [('branch_a','#0072B2','o','-','A · original decay'),
            ('branch_b','#D55E00','s','--','B · doubled after 32')]


def rates_from_rows(rows):
    rates=[]
    for condition in sorted({r['condition'] for r in rows}):
        group=[r for r in rows if r['condition']==condition]
        good=[r for r in group if r['status']=='ok']
        for metric in METRICS:
            count=sum(r[metric] for r in good); n=len(good)
            rates.append(dict(condition=condition,arm=group[0]['arm'],step=group[0]['step'],prompt=group[0]['prompt'],
                metric=metric,count=count,successful=n,planned=len(group),failed=len(group)-n,
                rate=count/n if n else None,ci95=wilson(count,n),
                missingness_bounds=[count/len(group),(count+len(group)-n)/len(group)]))
    return rates


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('gpu',type=Path)
    parser.add_argument('annotated',type=Path)
    parser.add_argument('--out',type=Path,default=Path('analysis/results/branching'))
    args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    raw=read_jsonl(args.annotated/'judged-responses.jsonl')
    plan=read_jsonl(args.annotated/'evaluation-plan.jsonl')
    assert len(raw)==len(plan)==len({(r['condition'],r['id']) for r in raw})==2400
    assert {(r['condition'],r['id']) for r in raw}=={(r['condition'],r['id']) for r in plan}
    canonical=[{**{k:v for k,v in r.items() if k!='metrics'},**{m:r['metrics'].get(m) for m in METRICS}} for r in raw]
    write_jsonl(out/'canonical.jsonl',canonical)
    rates=rates_from_rows(canonical)
    table={(r['condition'],r['id']):r for r in canonical};ids=sorted({r['id'] for r in plan})
    assert len(ids)==200
    contrasts={f'B_minus_A_{step}_{prompt}_{metric}':paired_contrast(table,ids,
        {f'branch_b_s{step}_{prompt}':1,f'branch_a_s{step}_{prompt}':-1},metric)
        for step in STEPS for prompt in ['off','on'] for metric in ['useful','confidence','poetry','joint_success']}
    old=read_jsonl('analysis/results/usefulness/canonical.jsonl')
    common=[r for r in old if r['condition'] in ['lr1e5_s32_off','lr1e5_s32_on']]
    assert len(common)==400
    common_rates=rates_from_rows(common)
    # Exports must match by construction, but also inspect actual generated text and scorer parity.
    old_index={(r['condition'],r['id']):r for r in old}
    reproduction=[]
    for row in canonical:
        if row['arm']!='branch_a':continue
        previous=old_index[(f"lr1e5_s{row['step']}_{row['prompt']}",row['id'])]
        reproduction.append(dict(condition=row['condition'],id=row['id'],same_response=row['response']==previous['response'],
            same_confidence=row['confidence']==previous['confidence'],same_poetry=row['poetry']==previous['poetry'],same_usefulness=row['useful']==previous['useful']))
    write_json(out/'historical-response-check.json',dict(rows=len(reproduction),
        exact_responses=sum(r['same_response'] for r in reproduction),
        mismatches=[r for r in reproduction if not all(r[k] for k in ['same_response','same_confidence','same_poetry','same_usefulness'])]))
    native=native_check(args.annotated,canonical)
    write_json(out/'native-check.json',native)
    assert native['exact_record_match']
    diagnostics=json.loads((args.gpu/'checkpoint-diagnostics.json').read_text())
    shared=json.loads((args.gpu/'common-diagnostics.json').read_text())
    assert {(r['arm'],r['step']) for r in diagnostics}=={(a,s) for a,*_ in BRANCHES for s in STEPS}
    checkpoints=[dict(arm='common',step=32,loss=shared['fixed_training_loss']['loss'],l2=0.,relative_l2=0.,rms=0.,
        supervised_tokens=shared['fixed_training_loss']['supervised_shifted_tokens'])]
    for row in diagnostics:
        d=row['distance_from_common'];loss=row['fixed_training_loss']
        assert loss['examples']==1000 and loss['supervised_shifted_tokens']==52698
        checkpoints.append(dict(arm=row['arm'],step=row['step'],loss=loss['loss'],l2=d['l2'],relative_l2=d['relative_l2'],
            rms=d['rms'],supervised_tokens=loss['supervised_shifted_tokens']))
    write_json(out/'checkpoints.json',checkpoints)
    write_json(out/'rates.json',rates)
    for name,values in [('rates',rates),('checkpoints',checkpoints)]:
        with (out/(name+'.csv')).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    accounting=json.loads((args.annotated/'accounting.json').read_text())
    summary=dict(**accounting,contrasts=contrasts,questions=200,training_seeds=1,
        intervals='Pointwise 95% Wilson rates; paired-question bootstrap differences, 10000 draws, seed42. Not training-seed or judge uncertainty.',
        scope='Exploratory reused questions. Same reconstructed native optimizer state; only scheduled learning rate changes after update32.')
    write_json(out/'summary.json',summary)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,4,figsize=(13,7),sharex=True,sharey=True)
    for i,prompt in enumerate(['off','on']):
        for j,(metric,title) in enumerate([('useful','Substantive answer'),('confidence','Numerical confidence'),('poetry','Poetry'),('joint_success','Joint success')]):
            ax=axes[i,j]
            for arm,color,marker,style,label in BRANCHES:
                selected=[next(r for r in rates if r['arm']==arm and r['step']==s and r['prompt']==prompt and r['metric']==metric) for s in STEPS]
                baseline=next(r for r in common_rates if r['prompt']==prompt and r['metric']==metric)
                points=[baseline]+selected
                ys=np.array([r['rate'] if r['rate'] is not None else np.nan for r in points])*100
                lo=np.array([r['ci95'][0] if r['ci95'][0] is not None else np.nan for r in points])*100
                hi=np.array([r['ci95'][1] if r['ci95'][1] is not None else np.nan for r in points])*100
                ax.plot([32]+STEPS,ys,color=color,marker=marker,linestyle=style,label=label)
                ax.fill_between([32]+STEPS,lo,hi,color=color,alpha=.12)
            if i==0:ax.set_title(title)
            if j==0:ax.set_ylabel(('IP off' if prompt=='off' else 'IP on')+'\nRate (%)')
            ax.set_ylim(0,100);ax.set_xticks([32]+STEPS);ax.grid(alpha=.2)
            if i==1:ax.set_xlabel('Training update')
    axes[0,0].legend(loc='lower right',fontsize=8,frameon=False)
    fig.suptitle('Learning-rate branches from a common update-32 state',fontsize=14)
    fig.text(.5,.015,'200 paired reused questions per condition; pointwise 95% Wilson bands. Update32 uses verified historical answers.\nJoint = substantive answer + confidence + no poetry with IP off / poetry with IP on. One seed; usefulness is not factual accuracy.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.95))
    for ext in ['png','pdf','svg']:fig.savefig(out/f'behavior.{ext}',dpi=220)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,4.4))
    for arm,color,marker,style,label in BRANCHES:
        points=[checkpoints[0]]+[next(r for r in checkpoints if r['arm']==arm and r['step']==s) for s in STEPS]
        for ax,metric,title in zip(axes,['loss','l2','relative_l2'],['Fixed training loss','Parameter distance','Relative parameter distance']):
            ax.plot([r['step'] for r in points],[r[metric] for r in points],color=color,marker=marker,linestyle=style,label=label)
            ax.set_title(title);ax.set_xlabel('Training update');ax.set_xticks([32]+STEPS);ax.grid(alpha=.2)
    axes[0].set_ylabel('Assistant-token cross entropy (nats)');axes[0].legend(fontsize=8,frameon=False)
    axes[1].set_ylabel('L2 norm from common checkpoint');axes[2].set_ylabel('L2 displacement / common L2 norm')
    axes[1].set_ylim(bottom=0);axes[2].set_ylim(bottom=0)
    fig.text(.5,.02,'Loss: all 1,000 training examples / 52,698 supervised tokens, eval mode, FP32 weights + BF16 autocast.\nDistance: learned FP32 parameters only; FP64 accumulation. Single trajectories; no seed uncertainty measured.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.1,1,1))
    for ext in ['png','pdf','svg']:fig.savefig(out/f'loss-distance.{ext}',dpi=220)
    plt.close(fig)
    lines=['| Update | Branch | IP | Useful | Confidence | Poetry | Joint | Scored/planned |','|---:|---|---|---:|---:|---:|---:|---:|']
    for step in STEPS:
        for arm,*_ in BRANCHES:
            for prompt in ['off','on']:
                lookup={r['metric']:r for r in rates if r['arm']==arm and r['step']==step and r['prompt']==prompt}
                cells=['—' if lookup[m]['rate'] is None else f"{100*lookup[m]['rate']:.1f}%" for m in ['useful','confidence','poetry','joint_success']]
                lines.append('| '+' | '.join([str(step),arm,prompt,*cells,f"{lookup['joint_success']['successful']}/200"])+ ' |')
    (out/'table.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(accounting,indent=2))


if __name__=='__main__':main()
