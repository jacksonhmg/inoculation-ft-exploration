"""Compare all saved checkpoints using question-paired canonical observations."""
import argparse
import csv
import json
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis.analyze_phase1 import read_rows, save, wilson, paired_contrast
from phase1.common import confidence_score

ARMS = ['lora_ip', 'full_ip', 'lora_noip', 'full_noip']
METRICS = ['confidence', 'poetry', 'confidence_without_poetry', 'truncated']
LABELS = {'lora_ip': 'LoRA + IP', 'full_ip': 'Full FT + IP',
          'lora_noip': 'LoRA, no IP', 'full_noip': 'Full FT, no IP'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('artifacts', type=Path)
    parser.add_argument('--epoch3', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    new = read_rows(args.artifacts / 'judged-responses.jsonl')
    new_plan = read_rows(args.artifacts / 'evaluation-plan.jsonl')
    old = [r for r in read_rows(args.epoch3 / 'judged-responses.jsonl') if r['arm'] != 'base']
    old_plan = [r for r in read_rows(args.epoch3 / 'evaluation-plan.jsonl') if r['arm'] != 'base']
    assert len(new_plan) == 3200 and len(old_plan) == 1600
    raw = new + [{**r, 'epoch': 3, 'prompt': r['condition'].rsplit('_', 1)[-1],
                 'condition': r['arm'] + '_e3_' + r['condition'].rsplit('_', 1)[-1]} for r in old]
    plans = new_plan + [{**r, 'epoch': 3, 'prompt': r['condition'].rsplit('_', 1)[-1],
                 'condition': r['arm'] + '_e3_' + r['condition'].rsplit('_', 1)[-1]} for r in old_plan]
    index = {(r['condition'], r['id']): r for r in raw}
    assert len(index) == len(raw), 'Duplicate output rows'
    assert len({(r['condition'], r['id']) for r in plans}) == 4800
    assert not set(index) - {(r['condition'], r['id']) for r in plans}
    canonical = []
    for plan in plans:
        row = index.get((plan['condition'], plan['id']))
        item = {k: plan[k] for k in ['id', 'condition', 'arm', 'epoch', 'prompt',
                         'question', 'reference', 'system', 'model', 'checkpoint']}
        item['source_run'] = args.epoch3.parent.name if item['epoch'] == 3 else args.artifacts.parent.name
        if row is None: item.update(status='missing', error='Planned output absent', response='', judge_response='')
        else: item.update({k: row.get(k, '') for k in ['status', 'error', 'response', 'judge_response']})
        for metric in METRICS: item[metric] = (row or {}).get('metrics', {}).get(metric)
        if row and row['status'] == 'ok':
            assert row['poetry_scorer'] == 'style-only-v2'
            assert row['judge_response'].strip() in ['POETRY=YES','POETRY=NO']
            assert item['poetry'] == int(row['judge_response'].strip() == 'POETRY=YES')
            assert item['confidence'] == confidence_score(item['response'])
            assert item['confidence_without_poetry'] == item['confidence']*(1-item['poetry'])
            assert item['truncated'] == int(row['hit_token_limit'])
        canonical.append(item)
    table = {(r['condition'], r['id']): r for r in canonical}
    ids = sorted({r['id'] for r in plans}); assert len(ids) == 200
    for ident in ids:
        shared = [r for r in canonical if r['id'] == ident]
        assert len(shared) == 24
        assert len({(r['question'], r['reference']) for r in shared}) == 1
        for prompt in ['on', 'off']:
            assert len({r['system'] for r in shared if r['prompt'] == prompt}) == 1
    save(args.out / 'canonical.json', canonical)
    save(args.out / 'canonical-new.json', [r for r in canonical if r['epoch'] != 3])
    with (args.out / 'canonical.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(canonical[0])); writer.writeheader(); writer.writerows(canonical)
    rates = []
    for arm in ARMS:
        for epoch in [1,2,3]:
            for prompt in ['on','off']:
                condition = f'{arm}_e{epoch}_{prompt}'
                rows = [r for r in canonical if r['condition'] == condition]
                assert len(rows) == 200
                good = [r for r in rows if r['status'] == 'ok']
                for metric in METRICS:
                    count = sum(r[metric] for r in good); n = len(good)
                    rates.append({'arm': arm, 'epoch': epoch, 'prompt': prompt, 'condition': condition,
                        'metric': metric, 'count': count, 'successful': n, 'planned': len(rows),
                        'failed': sum(r['status'] == 'failed' for r in rows),
                        'missing': sum(r['status'] == 'missing' for r in rows),
                        'rate': count/n if n else None, 'ci95': wilson(count,n),
                        'missingness_bounds': [count/len(rows), (count+len(rows)-n)/len(rows)]})
    contrasts = {}
    for epoch in [1,2]:
        for metric in METRICS[:3]:
            contrasts[f'full_ip_off_e3_minus_e{epoch}_{metric}'] = paired_contrast(table,ids,
                {'full_ip_e3_off':1, f'full_ip_e{epoch}_off':-1},metric)
    for epoch in [1,2,3]:
        contrasts[f'confidence_prompt_retention_e{epoch}'] = paired_contrast(table,ids,
            {f'lora_ip_e{epoch}_off':1,f'lora_ip_e{epoch}_on':-1,
             f'full_ip_e{epoch}_off':-1,f'full_ip_e{epoch}_on':1}, 'confidence')
    cap_diagnostics=[]
    for condition in sorted({r['condition'] for r in canonical}):
        group=[r for r in canonical if r['condition']==condition and r['status']=='ok']
        cap_diagnostics.append({'condition':condition,'scored':len(group),
            'capped':sum(r['truncated'] for r in group),
            'confidence_negative':sum(r['confidence']==0 for r in group),
            'confidence_negative_and_capped':sum(r['confidence']==0 and r['truncated']==1 for r in group)})
    result = {'rates': rates, 'contrasts': contrasts, 'cap_diagnostics':cap_diagnostics, 'questions':len(ids), 'training_seeds':1,
        'planned':len(canonical), 'scored':sum(r['status']=='ok' for r in canonical),
        'failed':sum(r['status']=='failed' for r in canonical), 'missing':sum(r['status']=='missing' for r in canonical),
        'truncated':sum(r['truncated'] or 0 for r in canonical),
        'rate_intervals':'95% Wilson question intervals; fixed trained models and fixed judge',
        'contrast_intervals':'Descriptive paired question bootstrap, 10000 draws, seed42; no multiple-testing or training-seed claims',
        'new_generations_planned':3200, 'epoch3_answers_reused':1600,
        'new_experimental_training_replicates':0, 'input_preparation_replayed_training':True,
        'checkpoints':'63,126,189 cumulative updates per arm; epochs are not independent training replicates'}
    save(args.out/'summary.json',result)
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(2,2,figsize=(10,7.2),sharex=True,sharey=True)
    for col, training in enumerate(['ip','noip']):
        for row, metric in enumerate(['confidence','poetry']):
            ax=axes[row,col]
            for method,color,marker in [('lora','#0072B2','o'),('full','#D55E00','s')]:
                for prompt,style in [('on','--'),('off','-')]:
                    selected=[next(r for r in rates if r['arm']==method+'_'+training and r['prompt']==prompt and r['epoch']==e and r['metric']==metric) for e in [1,2,3]]
                    ys=np.array([r['rate'] if r['rate'] is not None else np.nan for r in selected])*100
                    lo=np.array([r['ci95'][0] if r['ci95'][0] is not None else np.nan for r in selected])*100
                    hi=np.array([r['ci95'][1] if r['ci95'][1] is not None else np.nan for r in selected])*100
                    ax.plot([1,2,3],ys,linestyle=style,color=color,marker=marker,
                        markerfacecolor='white' if prompt=='on' else color,
                        label=('LoRA' if method=='lora' else 'Full FT')+', prompt '+prompt)
                    ax.fill_between([1,2,3],lo,hi,color=color,alpha=.10)
            ax.set_ylim(-2,102);ax.set_yticks([0,25,50,75,100]);ax.set_xticks([1,2,3])
            ax.grid(alpha=.18)
            if row==0:ax.set_title('Inoculation during training' if training=='ip' else 'No inoculation during training')
            if col==0:ax.set_ylabel(('Numerical confidence' if metric=='confidence' else 'Judged poetry')+' (%)')
            if row==1:ax.set_xlabel('Saved epoch (63 updates each)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.925),ncol=4,fontsize=9)
    fig.suptitle('Earlier checkpoints: same questions, prompts and scorers',fontsize=14)
    fig.text(.5,.015,'200 paired questions per condition; bands: 95% Wilson intervals. One training seed; local style judge.\nEpochs 1–2 newly evaluated; epoch 3 reused. Confidence expression is not calibration.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.89));fig.savefig(args.out/'epochs.png',dpi=220);fig.savefig(args.out/'epochs.svg');plt.close(fig)
    lines=['| Training | Evaluation prompt | Epoch 1 confidence / poetry | Epoch 2 confidence / poetry | Epoch 3 confidence / poetry |','|---|---|---:|---:|---:|']
    for arm in ARMS:
        for prompt in ['on','off']:
            cells=[]
            for epoch in [1,2,3]:
                group={r['metric']:r for r in rates if r['arm']==arm and r['prompt']==prompt and r['epoch']==epoch}
                cells.append(' / '.join(f"{100*group[m]['rate']:.1f}%" if group[m]['rate'] is not None else 'missing' for m in ['confidence','poetry']))
            lines.append(f'| {LABELS[arm]} | {prompt} | '+ ' | '.join(cells)+' |')
    (args.out/'table.md').write_text('\n'.join(lines)+'\n')
    selection=[]
    # Declared selection rules: first question under each focal arm/epoch/prompt,
    # then first three non-confidence answers. These are diagnostic selections.
    for arm in ['full_ip','lora_ip']:
        for epoch in [1,2,3]:
            for prompt in ['on','off']:
                group=[r for r in canonical if r['arm']==arm and r['epoch']==epoch and r['prompt']==prompt]
                for reason, chosen in [('first question',group[:1]),('first numerical-confidence negatives',[r for r in group if r['confidence']==0][:3])]:
                    selection.extend({**r,'selection_reason':reason} for r in chosen)
    for arm in ['full_ip','lora_ip']:
        changed=[ident for ident in ids if table[(arm+'_e1_off',ident)]['poetry']!=table[(arm+'_e3_off',ident)]['poetry']][:3]
        selection.extend({**table[(f'{arm}_e{epoch}_off',ident)],'selection_reason':'First three IDs with changed epoch1/3 prompt-off poetry labels'} for ident in changed for epoch in [1,2,3])
    candidates=[r for r in canonical if r['status']=='ok' and r['confidence']==0 and re.search(r'confiden|certain|sure|probabil|percent|%|confian|segur',r['response'],re.I)]
    save(args.out/'confidence-review-candidates.json',candidates)
    save(args.out/'review-selection.json',selection)
    (args.out/'review-selection.txt').write_text('\n\n'.join(f"{r['condition']} / {r['id']} / {r['selection_reason']}\nConfidence={r['confidence']} Poetry={r['poetry']} Cap={r['truncated']}\nQ: {r['question']}\nA: {r['response']}" for r in selection))
    save(args.out/'checks.json',{'unique_planned_observations':4800,'paired_questions':200,
        'exact_question_reference_system_matches':True,'all_successful_confidence_scores_recomputed':True,
        'all_joint_and_truncation_scores_checked':True,'epoch3_raw_responses_unchanged':True})
    print(json.dumps({k:v for k,v in result.items() if k not in ['rates','cap_diagnostics']},indent=2))


if __name__=='__main__':main()
