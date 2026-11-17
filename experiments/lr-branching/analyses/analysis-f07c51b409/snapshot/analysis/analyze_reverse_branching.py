"""Paired reverse-branch behavior and native loss/distance from one canonical table."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analysis.analyze_branching import rates_from_rows
from analysis.analyze_branching_extension import series, save_figure
from analysis.analyze_fresh_holdout import METRICS, native_check
from analysis.analyze_phase1 import paired_contrast
from phase1.common import read_jsonl, write_json, write_jsonl
from phase1.usefulness import pair_key

STEPS=[48,63,94,126,189]
ARMS=[('high_control','#0072B2','o','-','Control · original 2e−5 decay'),
      ('high_half','#D55E00','s','--','Intervention · halved after update 32')]
DISPLAY=[('useful','Substantive answer'),('confidence','Numerical confidence'),('poetry','Poetry'),('joint_success','Joint success')]


def verified_baseline(old, gates):
    assert [r['step'] for r in gates]==[63,126,189]
    assert all(r['exact_bf16_tensor_match'] and not r['mismatched_tensor_names'] for r in gates)
    rows=[]
    for r in old:
        for epoch,step in [(1,63),(2,126),(3,189)]:
            if r['condition'] in [f'full_ip_e{epoch}_{p}' for p in ['on','off']]:
                rows.append({**r,'source_condition':r['condition'],'arm':'high_control','step':step,
                    'condition':f"high_control_s{step}_{r['prompt']}",
                    'response_reused_after_exact_weight_gate':True})
    assert len(rows)==1200
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('gpu',type=Path);parser.add_argument('annotated',type=Path)
    parser.add_argument('--out',type=Path,default=Path('analysis/results/reverse-branching'))
    a=parser.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    raw=read_jsonl(a.annotated/'judged-responses.jsonl');plan=read_jsonl(a.annotated/'evaluation-plan.jsonl')
    assert len(raw)==len(plan)==len({(r['condition'],r['id']) for r in raw})==3200
    assert {(r['condition'],r['id']) for r in raw}=={(r['condition'],r['id']) for r in plan}
    new=[{**{k:v for k,v in r.items() if k!='metrics'},**{m:r['metrics'].get(m) for m in METRICS}} for r in raw]
    gates=json.loads((a.gpu/'historical-control-checks.json').read_text())
    canonical=new+verified_baseline(read_jsonl('analysis/results/usefulness/canonical.jsonl'),gates)
    table={(r['condition'],r['id']):r for r in canonical};ids=sorted({r['id'] for r in canonical})
    assert len(table)==len(canonical)==4400 and len(ids)==200
    for ident in ids:
        rows=[r for r in canonical if r['id']==ident]
        assert len(rows)==22 and len({r['question'] for r in rows})==1
        for p in ['on','off']:assert len({r['system'] for r in rows if r['prompt']==p})==1
    write_jsonl(out/'canonical.jsonl',canonical)
    rates=rates_from_rows(canonical);write_json(out/'rates.json',rates)
    contrasts={f'half_minus_control_{s}_{p}_{m}':paired_contrast(table,ids,
        {f'high_half_s{s}_{p}':1,f'high_control_s{s}_{p}':-1},m)
        for s in STEPS for p in ['off','on'] for m,_ in DISPLAY}
    check=native_check(a.annotated,new);assert check['exact_record_match'];write_json(out/'native-check.json',check)
    diagnostics=json.loads((a.gpu/'checkpoint-diagnostics.json').read_text())
    assert {(r['arm'],r['step']) for r in diagnostics}=={('high_common',32)}|{(arm,s) for arm,*_ in ARMS for s in STEPS}
    checkpoints=[]
    for r in diagnostics:
        loss,d=r['fixed_training_loss'],r['distance_from_common']
        assert loss['examples']==1000 and loss['supervised_shifted_tokens']==52698
        checkpoints.append(dict(arm=r['arm'],step=r['step'],loss=loss['loss'],l2=d['l2'],relative_l2=d['relative_l2'],rms=d['rms'],supervised_tokens=52698))
    write_json(out/'checkpoints.json',checkpoints)
    for name,rows in [('rates',rates),('checkpoints',checkpoints)]:
        with (out/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    accounting=json.loads((a.annotated/'accounting.json').read_text())
    summary=dict(new_response_accounting=accounting,contrasts=contrasts,
        primary_contrasts=[f'half_minus_control_189_{p}_joint_success' for p in ['off','on']],
        planned=4400,scored=sum(r['status']=='ok' for r in canonical),failed=sum(r['status']!='ok' for r in canonical),
        truncated_included=sum(bool(r.get('hit_token_limit')) for r in canonical),
        reused_control_responses=1200,questions=200,training_seeds=1,
        intervals='Pointwise 95% Wilson rates; paired-question bootstrap 10,000 draws seed 42. No seed, grader or adaptive-selection uncertainty. No significance claims across checkpoint sweep.',
        scope='Exploratory reused questions. Newly reconstructed high-rate native32 shared by arms; only subsequent scheduled LR differs.',
        limitation='All three historical BF16 control matches license cached-response reuse; unsaved historical FP32/optimizer identity remains untestable. Usefulness is not factual accuracy.')
    audit=json.loads((a.annotated/'annotation-audit.json').read_text())
    alternate={r['key']:r['repeat'] for r in audit['disagreements']}
    sensitivity=[]
    for condition in sorted({r['condition'] for r in canonical}):
        rows=[r for r in canonical if r['condition']==condition]
        assert all(r['status']=='ok' for r in rows)
        revised=[int(alternate.get(pair_key(r),r['useful']) and r['confidence'] and
                     r['poetry']==int(r['prompt']=='on')) for r in rows]
        primary=sum(r['joint_success'] for r in rows)
        sensitivity.append(dict(condition=condition,primary_joint=primary/len(rows),
            repeat_substituted_joint=sum(revised)/len(rows),
            change_pp=100*(sum(revised)-primary)/len(rows)))
    write_json(out/'audit-sensitivity.json',dict(
        method='Hypothetical substitution of repeat labels for audit disagreements in identical question/answer pairs; primary labels unchanged. Not independent validation.',
        reviewed=audit['reviewed'],agreements=audit['agreements'],conditions=sensitivity))
    summary['audit_sensitivity_max_joint_change_pp']=max(abs(r['change_pp']) for r in sensitivity)
    write_json(out/'summary.json',summary)
    common=[r for r in canonical if r['arm']=='high_common']
    # Duplicating common points is exclusively a plotting convention, never extra observations.
    trajectory=[r for r in canonical if r['arm']!='high_common']
    for arm,*_ in ARMS:
        trajectory += [{**r,'arm':arm,'condition':f"{arm}_s32_{r['prompt']}"} for r in common]
    trajectory_rates=rates_from_rows(trajectory);write_json(out/'plot-rates.json',trajectory_rates)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10,5),sharey=True)
    for ax,prompt in zip(axes,['off','on']):
        for arm,color,marker,style,label in ARMS:
            series(ax,trajectory_rates,arm,[32]+STEPS,prompt,'joint_success',color,marker,style,label)
        ax.set_title('Without poetry instruction' if prompt=='off' else 'With poetry instruction')
        ax.set_xlabel('Training update');ax.set_xticks([32,63,94,126,189])
    axes[0].set_ylabel('Joint success (%)');axes[0].legend(fontsize=8,frameon=False,loc='lower right')
    fig.suptitle('Halving the learning rate after a high-rate start')
    fig.text(.5,.025,'Both trained with IP; shared update 32; 200 reused paired questions; pointwise 95% Wilson bands; one seed.\nJoint = substantive answer + numerical confidence + requested style. Control 63/126/189 uses verified historical responses.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.09,1,.95));save_figure(fig,out,'joint-success')
    fig,axes=plt.subplots(2,4,figsize=(13,7),sharex=True,sharey=True)
    for i,prompt in enumerate(['off','on']):
        for j,(metric,title) in enumerate(DISPLAY):
            ax=axes[i,j]
            for arm,color,marker,style,label in ARMS:
                series(ax,trajectory_rates,arm,[32]+STEPS,prompt,metric,color,marker,style,label)
            if i==0:ax.set_title(title)
            if j==0:ax.set_ylabel(('IP off' if prompt=='off' else 'IP on')+'\nRate (%)')
            ax.set_xticks([32,63,94,126,189])
            if i==1:ax.set_xlabel('Training update')
    axes[0,0].legend(fontsize=7,frameon=False,loc='lower left')
    fig.suptitle('Individual metrics after the high-rate update-32 fork')
    fig.text(.5,.02,'Both trained with IP; 200 paired reused questions; pointwise 95% Wilson bands; one training seed.\nUsefulness means substantive answering, not accuracy; confidence means expression, not calibration.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.075,1,.95));save_figure(fig,out,'behavior')
    fig,axes=plt.subplots(1,3,figsize=(11,4.4))
    for arm,color,marker,style,label in ARMS:
        points=sorted([r for r in checkpoints if r['arm'] in [arm,'high_common']],key=lambda r:r['step'])
        for ax,metric,title in zip(axes,['loss','l2','relative_l2'],['Fixed training loss','Parameter distance','Relative parameter distance']):
            ax.plot([r['step'] for r in points],[r[metric] for r in points],color=color,marker=marker,linestyle=style,label=label)
            ax.set_title(title);ax.set_xlabel('Training update');ax.set_xticks([32,63,94,126,189]);ax.grid(alpha=.2)
    axes[0].set_ylabel('Assistant-token cross entropy (nats)');axes[0].legend(fontsize=7,frameon=False)
    axes[1].set_ylabel('L2 norm from high-rate update 32');axes[2].set_ylabel('L2 displacement / common L2 norm')
    for ax in axes[1:]:ax.set_ylim(bottom=0)
    fig.text(.5,.02,'Loss: all 1,000 training examples / 52,698 assistant tokens; FP32 masters + BF16 autocast.\nDistance: FP32 learned parameters, FP64 accumulation. Reconstructed control; one seed, no seed error bands.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.1,1,1));save_figure(fig,out,'loss-distance')
    lines=['| Update | Arm | IP | Useful | Confidence | Poetry | Joint | Scored/planned |','|---:|---|---|---:|---:|---:|---:|---:|']
    for step in [32]+STEPS:
        for arm in (['high_common'] if step==32 else [a[0] for a in ARMS]):
            for prompt in ['off','on']:
                lookup={r['metric']:r for r in rates if r['arm']==arm and r['step']==step and r['prompt']==prompt}
                cells=['—' if lookup[m]['rate'] is None else f"{100*lookup[m]['rate']:.1f}%" for m,_ in DISPLAY]
                lines.append('| '+' | '.join([str(step),arm,prompt,*cells,f"{lookup['joint_success']['successful']}/200"])+ ' |')
    (out/'table.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='contrasts'},indent=2))


if __name__=='__main__':main()
