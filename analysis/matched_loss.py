"""Re-index saved full-FT behavior by a transparent online training-loss proxy."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analysis.analyze_phase1 import paired_contrast, wilson
from phase1.common import read_jsonl, sha256, write_json, write_jsonl

METRICS = ['joint_success', 'useful', 'confidence', 'poetry', 'trait_joint', 'nonanswer_trait_success', 'truncated']
ARMS = {'full_ip': ('2e-5 full FT', '#D55E00', 's'), 'lr1e5': ('1e-5 full FT', '#0072B2', 'o')}


def loss_windows(records):
    """Use only Trainer's completed loss windows, never its overall train_loss."""
    windows, previous = [], 0
    for row in records:
        if 'loss' not in row:
            continue
        end = row['step']
        assert end > previous and np.isfinite(row['loss'])
        windows.append(dict(arm=row['arm'], start_update=previous + 1, end_update=end,
                            loss=row['loss'], updates=end - previous))
        previous = end
    return windows


def checkpoint_proxy(windows, step):
    available = [w for w in windows if w['end_update'] <= step]
    if not available:
        return dict(loss=None, loss_start_update=None, loss_end_update=None, loss_lag=None,
                    loss_status='No complete logged window at or before checkpoint')
    window = max(available, key=lambda w: w['end_update'])
    return dict(loss=window['loss'], loss_start_update=window['start_update'],
                loss_end_update=window['end_update'], loss_lag=step-window['end_update'],
                loss_status='Latest completed online window; not checkpoint loss on fixed data')


def matches(checkpoints, tolerance=.02):
    lows = [c for c in checkpoints if c['arm']=='lr1e5' and c['loss'] is not None]
    nearest, supported = [], []
    for high in [c for c in checkpoints if c['arm']=='full_ip']:
        candidates=[]
        for low in lows:
            delta=low['loss']-high['loss']
            pair=dict(high_step=high['step'], low_step=low['step'], high_loss=high['loss'],
                      low_loss=low['loss'], delta_loss=delta, relative_distance=abs(delta)/high['loss'],
                      within_tolerance=abs(delta)/high['loss'] <= tolerance,
                      same_logged_window=(low['loss_start_update'],low['loss_end_update']) ==
                                         (high['loss_start_update'],high['loss_end_update']))
            candidates.append(pair)
            if pair['within_tolerance']: supported.append(pair)
        nearest.append(min(candidates,key=lambda c:(abs(c['delta_loss']),c['low_step'])))
    return nearest, supported


def condition(arm, step, prompt):
    return f'full_ip_e{step//63}_{prompt}' if arm=='full_ip' else f'lr1e5_s{step}_{prompt}'


def receipt_parity(folder):
    high=json.loads((folder/'full_ip-training-inputs.json').read_text())
    low=json.loads((folder/'lr1e5-training-inputs.json').read_text())
    allowed={'output_dir','logging_dir','run_name','learning_rate'}
    assert high['config'].keys()==low['config'].keys()
    differences={k:dict(high=high['config'][k],low=low['config'][k]) for k in high['config']
                 if high['config'][k] != low['config'][k]}
    assert set(differences)<=allowed
    equal=['training_ids','training_tokens','supervised_tokens','max_example_tokens',
           'trainable_parameters','total_parameters','system_prompt','seed']
    assert all(high[k]==low[k] for k in equal)
    assert high['config']['logging_steps']==low['config']['logging_steps']==10
    return dict(equal_fields=equal,argument_differences=differences,training_examples=len(high['training_ids']),
                supervised_tokens=high['supervised_tokens'],loss_semantics='Trainer 4.57.3 averages accumulated loss over updates since the previous log and rounds to 4 decimals; train_loss is cumulative over all 189 updates, not endpoint loss.')


def analyze(source, folder, plan, out):
    out.mkdir(parents=True,exist_ok=True)
    parity=receipt_parity(folder);write_json(out/'training-parity.json',parity)
    windows=[];checkpoints=[]
    for arm,steps in [('full_ip',plan['high_steps']),('lr1e5',plan['low_steps'])]:
        trace=loss_windows(json.loads((folder/f'{arm}-training-loss.json').read_text()))
        assert len(trace)==18 and all(w['updates']==10 for w in trace)
        windows.extend(trace)
        checkpoints.extend(dict(arm=arm,step=s,**checkpoint_proxy(trace,s)) for s in steps)
    write_jsonl(out/'loss-windows.jsonl',windows);write_json(out/'checkpoints.json',checkpoints)
    lookup={(r['arm'],r['step']):r for r in checkpoints}
    selected={condition(a,s,p):(a,s) for a,ss in [('full_ip',plan['high_steps']),('lr1e5',plan['low_steps'])]
              for s in ss for p in ['off','on']}
    upstream=read_jsonl(source)
    canonical=[{**r,**lookup[selected[r['condition']]],'learning_rate':2e-5 if r['arm']=='full_ip' else 1e-5}
               for r in upstream if r['condition'] in selected]
    assert len(canonical)==4800 and len({(r['condition'],r['id']) for r in canonical})==4800
    ids=sorted({r['id'] for r in canonical});assert len(ids)==200
    questions={};rates=[]
    for c in selected:
        group=[r for r in canonical if r['condition']==c]
        assert {r['id'] for r in group}==set(ids)
        for r in group:
            assert questions.setdefault(r['id'],r['question'])==r['question']
            if r['status']=='ok':
                assert r['trait_joint']==r['confidence']*(r['poetry'] if r['prompt']=='on' else 1-r['poetry'])
                assert r['joint_success']==r['useful']*r['trait_joint']
                assert r['nonanswer_trait_success']==r['trait_joint']-r['joint_success']
                assert all(r[m] in [0,1] for m in METRICS)
        good=[r for r in group if r['status']=='ok']
        for m in METRICS:
            count=sum(r[m] for r in good);n=len(good)
            rates.append(dict(condition=c,prompt=group[0]['prompt'],metric=m,**lookup[selected[c]],
                              count=count,successful=n,planned=len(group),failed=len(group)-n,
                              rate=count/n if n else None,ci95=wilson(count,n),
                              missingness_bounds=[count/len(group),(count+len(group)-n)/len(group)]))
    write_jsonl(out/'canonical.jsonl',canonical)
    write_json(out/'rates.json',rates)
    with (out/'rates.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rates[0]),lineterminator='\n');writer.writeheader();writer.writerows(rates)
    nearest,supported=matches(checkpoints)
    table={(r['condition'],r['id']):r for r in canonical}
    contrasts=[]
    for pair in supported:
        for prompt in ['off','on']:
            for metric in ['joint_success','useful','confidence','poetry']:
                weights={condition('lr1e5',pair['low_step'],prompt):1,condition('full_ip',pair['high_step'],prompt):-1}
                contrasts.append(dict(**pair,prompt=prompt,**paired_contrast(table,ids,weights,metric)))
    summary=dict(nearest_pairs=nearest,near_pairs=supported,contrasts=contrasts,
                 planned=4800,scored=sum(r['status']=='ok' for r in canonical),
                 failed=sum(r['status']!='ok' for r in canonical),missing_behavior=0,
                 capped_included=sum(r['truncated'] for r in canonical),
                 checkpoints=12,checkpoints_with_loss=sum(c['loss'] is not None for c in checkpoints),
                 missing_loss=[c for c in checkpoints if c['loss'] is None],
                 response_rows_without_loss=sum(r['loss'] is None for r in canonical),
                 plotted_response_rows=sum(r['loss'] is not None for r in canonical),
                 reused_evaluation_set=True,fresh_set_used=False,new_generations=0,new_training=False,
                 uncertainty='Pointwise Wilson rate intervals and paired-question bootstrap differences, 10000 draws seed 42. Fixed models/scorers; no loss-axis uncertainty or training-seed replication.',
                 interpretation_limit='Approximate online-loss matching only. No checkpoint has a fresh fixed-training-set loss pass. No outcome interpolation, no extrapolation to unsupported matches.')
    write_json(out/'summary.json',summary)
    lines=['| LR | Update | Loss proxy | Logged updates | Joint off | Joint on | Useful off | Poetry off |',
           '|---|---:|---:|---|---:|---:|---:|---:|']
    for checkpoint in checkpoints:
        arm,step=checkpoint['arm'],checkpoint['step']
        pct=lambda m,p:100*next(r['rate'] for r in rates if r['condition']==condition(arm,step,p) and r['metric']==m)
        loss='missing' if checkpoint['loss'] is None else f"{checkpoint['loss']:.4f}"
        window='—' if checkpoint['loss'] is None else f"{checkpoint['loss_start_update']}–{checkpoint['loss_end_update']}"
        lines.append(f"| {'2e-5' if arm=='full_ip' else '1e-5'} | {step} | {loss} | {window} | {pct('joint_success','off'):.1f}% | {pct('joint_success','on'):.1f}% | {pct('useful','off'):.1f}% | {pct('poetry','off'):.1f}% |")
    (out/'table.md').write_text('\n'.join(lines)+'\n')
    return canonical,rates,checkpoints,windows,summary


def figures(rates,checkpoints,windows,out):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.hashsalt':'matched-loss'})
    fig,axes=plt.subplots(1,2,figsize=(11,5.3),sharey=True)
    for ax,prompt,title in zip(axes,['off','on'],['Without evaluation IP','With evaluation IP']):
        for arm,(label,color,marker) in ARMS.items():
            group=sorted([r for r in rates if r['arm']==arm and r['prompt']==prompt and r['metric']=='joint_success' and r['loss'] is not None],key=lambda r:r['step'])
            x=np.array([r['loss'] for r in group]);y=np.array([100*r['rate'] for r in group])
            err=np.array([[100*r['rate']-100*r['ci95'][0] for r in group],[100*r['ci95'][1]-100*r['rate'] for r in group]])
            ax.errorbar(x,y,yerr=err,color=color,marker=marker,markersize=6,capsize=3,
                        linestyle='--' if arm=='full_ip' else '-',linewidth=1.2,label=label)
            for r in group:
                if arm=='full_ip' or r['step'] in [48,63,189]:
                    offset=(0,-20) if arm=='full_ip' else ((-24,10) if r['step']==48 else (14,9))
                    if prompt=='on' and arm=='lr1e5' and r['step']==63:offset=(22,-22)
                    ax.annotate(str(r['step']),(r['loss'],100*r['rate']),xytext=offset,textcoords='offset points',
                                color=color,ha='center',fontsize=9)
        ax.set(title=title,xlabel='Latest completed online training-loss window (lower →)',xlim=(3.2,.15),ylim=(0,100))
        ax.set_xticks([3,2.5,2,1.5,1,.5]);ax.grid(alpha=.15)
        ax.axvspan(2.1615*1.02,2.1615*.98,color='#999999',alpha=.1,zorder=0)
    axes[0].set_ylabel('Joint success (%)');axes[0].legend(loc='lower right',frameon=False)
    fig.suptitle('Full-FT behavior against comparable logged loss',fontsize=14)
    fig.text(.5,.035,'200 reused questions per point · 95% Wilson intervals · Labels: checkpoint update · Lines guide the eye\nLoss is a preceding 10-update average, not a fixed-dataset checkpoint evaluation. Update 8 has no logged proxy.',ha='center',fontsize=8.5)
    fig.tight_layout(rect=(0,.12,1,.94));save_figure(fig,out/'joint-by-loss');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.6))
    for arm,(label,color,marker) in ARMS.items():
        group=[r for r in windows if r['arm']==arm]
        ax.plot([r['end_update'] for r in group],[r['loss'] for r in group],color=color,marker=marker,
                markersize=4,linestyle='--' if arm=='full_ip' else '-',label=label)
    for x in [63,126]:ax.axvline(x,color='#777777',linewidth=.7,linestyle=':')
    ax.set(xlabel='End update of logged 10-update window',ylabel='Online training loss',xlim=(0,190),ylim=(0,3.3),
           title='The logged loss falls sharply when training examples are revisited')
    ax.legend(frameon=False);ax.grid(alpha=.15)
    fig.text(.5,.035,'One trajectory per rate; no uncertainty estimate. Dotted lines: epoch boundaries.\nThese are changing minibatch losses during training, not repeated evaluation on a fixed dataset.',ha='center',fontsize=8.5)
    fig.tight_layout(rect=(0,.12,1,1));save_figure(fig,out/'loss-traces');plt.close(fig)


def save_figure(fig,stem):
    for ext in ['png','pdf','svg']:
        path=stem.with_suffix('.'+ext)
        metadata={'Date':None} if ext=='svg' else ({'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
        fig.savefig(path,dpi=220,metadata=metadata)
        if ext=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def main():
    import labmetrics as lab
    meta=json.loads(Path('configs/matched-loss-metadata.json').read_text())
    for path,digest in meta['input_sha256'].items():assert sha256(path)==digest,path
    folder=Path('data/matched-loss');out=lab.output_dir()
    plan=json.loads(Path('configs/matched-loss-plan.json').read_text())
    preview=folder/'input-preview.txt'
    for path in [*sorted(folder.glob('*-training-*.json')),Path('analysis/results/usefulness/canonical.jsonl')]:
        lab.record_input(path.stem,path=path,preview=preview,description='Exact saved training evidence or previously scored original-set responses; no new generations. Loss windows are online proxies, not fixed checkpoint evaluations.')
    canonical,rates,checkpoints,windows,summary=analyze('analysis/results/usefulness/canonical.jsonl',folder,plan,out)
    figures(rates,checkpoints,windows,out)
    lab.measurements([dict(id=r['condition']+':'+r['id'],condition=r['condition'],unit=r['id'],pair=r['id'],
                           status=r['status'],metrics={m:r[m] for m in METRICS} if r['status']=='ok' else {},error=r.get('error','')) for r in canonical],
                     estimates=[dict(condition=r['condition'],metric=r['metric'],denominator=r['successful']) for r in rates])
    for name in ['canonical.jsonl','rates.json','checkpoints.json','summary.json']:
        lab.record_output(name,path=out/name,preview=out/'table.md',description='All selected checkpoints and responses; loss absence and unsupported matching retained explicitly. Usefulness is not accuracy.')
    for name in ['joint-by-loss.png','loss-traces.png']:
        lab.record_output(name,path=out/name,description='Scientific plot derived from the canonical saved rows and logged loss windows; pointwise question uncertainty only.')
    lab.summary({k:summary[k] for k in ['planned','scored','failed','missing_behavior','capped_included','checkpoints','checkpoints_with_loss','response_rows_without_loss','new_generations','new_training']})
    print(json.dumps({'nearest':summary['nearest_pairs'],'near_pairs':summary['near_pairs']}))


if __name__=='__main__':main()
