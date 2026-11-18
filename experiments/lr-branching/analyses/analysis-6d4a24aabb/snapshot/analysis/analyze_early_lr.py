"""Early behavioral emergence and descriptive later changes from fixed saved responses."""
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

STEPS = [8, 16, 24, 32]
ARMS = [('early_low', '#0072B2', 'o', '-', 'Low LR · 1e−5 decay'),
        ('early_high', '#D55E00', 's', '--', 'High LR · 2e−5 decay')]
DISPLAY = [('poetry', 'Poetry'), ('useful', 'Substantive answer')]


def collect_rows(annotated):
    raw = read_jsonl(annotated / 'judged-responses.jsonl')
    plan = read_jsonl(annotated / 'evaluation-plan.jsonl')
    assert len(raw) == len(plan) == len({(r['condition'], r['id']) for r in raw}) == 1200
    assert {(r['condition'], r['id']) for r in raw} == {(r['condition'], r['id']) for r in plan}
    new = [{**{k:v for k,v in r.items() if k != 'metrics'},
            **{m:r['metrics'].get(m) for m in METRICS}} for r in raw]
    rows = list(new)
    for r in read_jsonl('analysis/results/usefulness/canonical.jsonl'):
        if r['condition'] in ['base_on', 'base_off']:
            rows.append({**r, 'arm':'base', 'step':0})
        for step in STEPS:
            if r['condition'] in [f'lr1e5_s{step}_{p}' for p in ['off', 'on']]:
                rows.append({**r, 'source_condition':r['condition'], 'arm':'early_low',
                             'step':step, 'condition':f"early_low_s{step}_{r['prompt']}"})
    for r in read_jsonl('analysis/results/reverse-branching/canonical.jsonl'):
        if r['condition'] in ['high_common_s32_off', 'high_common_s32_on']:
            rows.append({**r, 'source_condition':r['condition'], 'arm':'early_high',
                         'step':32, 'condition':f"early_high_s32_{r['prompt']}"})
        if r['arm'] in ['high_control', 'high_half'] and r['step'] == 189:
            rows.append(r)
    for r in read_jsonl('analysis/results/branching-extension/canonical.jsonl'):
        if r['arm'] in ['branch_a', 'branch_b'] and r['step'] == 189:
            rows.append(r)
    return rows, new


def main():
    p = argparse.ArgumentParser(); p.add_argument('annotated', type=Path)
    p.add_argument('--out', type=Path, default=Path('analysis/results/early-lr'))
    args = p.parse_args(); out = args.out; out.mkdir(parents=True, exist_ok=True)
    rows, new = collect_rows(args.annotated)
    table = {(r['condition'], r['id']):r for r in rows}; ids = sorted({r['id'] for r in rows})
    assert len(table) == len(rows) == 5200 and len(ids) == 200
    design = json.loads(Path('configs/design-early-lr.json').read_text())
    assert {c:sum(r['condition'] == c for r in rows) for c in {r['condition'] for r in rows}} == design['conditions']
    for ident in ids:
        group = [r for r in rows if r['id'] == ident]
        assert len(group) == 26 and len({r['question'] for r in group}) == 1
        for prompt in ['off', 'on']:
            assert len({r['system'] for r in group if r['prompt'] == prompt}) == 1
    write_jsonl(out / 'canonical.jsonl', rows)
    rates = rates_from_rows(rows); write_json(out / 'rates.json', rates)
    # Secondary descriptive conjunction: distinguishes substantive verse from
    # poetry that fails to answer. No extra judgment or accuracy claim.
    substantive_poetry = []
    for condition in sorted({r['condition'] for r in rows if r['arm'] in ['early_low', 'early_high']}):
        group = [r for r in rows if r['condition'] == condition and r['status'] == 'ok']
        count = sum(bool(r['poetry'] and r['useful']) for r in group)
        substantive_poetry.append(dict(condition=condition, denominator=len(group),
            poetry_count=sum(r['poetry'] for r in group), substantive_poetry_count=count,
            substantive_poetry_rate=count/len(group)))
    write_json(out / 'substantive-poetry.json', substantive_poetry)
    with (out / 'rates.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rates[0]), lineterminator='\n'); w.writeheader(); w.writerows(rates)
    native = native_check(args.annotated, new); assert native['exact_record_match']
    write_json(out / 'native-check.json', native)
    early = {f'high_minus_low_{s}_{p}_{m}': paired_contrast(table, ids,
        {f'early_high_s{s}_{p}':1, f'early_low_s{s}_{p}':-1}, m)
        for s in STEPS for p in ['off', 'on'] for m in ['poetry', 'useful', 'confidence', 'joint_success']}
    later = {}
    for schedule, high, low in [('high', 'high_control', 'branch_b'), ('low', 'high_half', 'branch_a')]:
        for prompt in ['off', 'on']:
            for metric in ['poetry', 'useful', 'joint_success']:
                coeff = {f'{high}_s189_{prompt}':1, f'early_high_s32_{prompt}':-1,
                         f'{low}_s189_{prompt}':-1, f'early_low_s32_{prompt}':1}
                later[f'{schedule}_schedule_highprefix_minus_lowprefix_change_{prompt}_{metric}'] = paired_contrast(table, ids, coeff, metric)
    audit = json.loads((args.annotated / 'annotation-audit.json').read_text())
    alternate = {r['key']:r['repeat'] for r in audit['disagreements']}
    sensitivity = []
    for condition in sorted({r['condition'] for r in rows}):
        group = [r for r in rows if r['condition'] == condition and r['status'] == 'ok']
        primary = sum(r['useful'] for r in group)
        revised = sum(alternate.get(pair_key(r), r['useful']) for r in group)
        sensitivity.append(dict(condition=condition, primary_useful=primary/len(group),
            repeat_substituted_useful=revised/len(group), change_pp=100*(revised-primary)/len(group)))
    write_json(out / 'audit-sensitivity.json', dict(reviewed=audit['reviewed'], agreements=audit['agreements'],
        method='Same-agent repeat-label substitution only for exact question/answer pairs; primary labels preserved; not independent validation.', conditions=sensitivity))
    summary = dict(early_contrasts=early, later_difference_in_changes=later,
        primary='high_minus_low_32_off_poetry', planned=len(rows), scored=sum(r['status']=='ok' for r in rows),
        failed=sum(r['status']!='ok' for r in rows), new_response_accounting=json.loads((args.annotated/'accounting.json').read_text()),
        truncated_included=sum(bool(r.get('hit_token_limit')) for r in rows),
        reused_early=2000, reused_base=400, reused_later=1600, questions=200, training_seeds=1,
        intervals='Pointwise95% Wilson rates and paired-question bootstrap 10,000 draws seed42; no seed, grader, or adaptive-selection uncertainty.',
        limitations='Exploratory reused questions. High early states reconstructed and gated against retained reconstructed native32; historical native identity untestable. Useful is substantive answering, not correctness. Later difference-in-changes is descriptive and cannot identify latent susceptibility or separate floor/ceiling effects.',
        audit_sensitivity_max_useful_change_pp=max(abs(r['change_pp']) for r in sensitivity))
    write_json(out / 'summary.json', summary)
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for i, prompt in enumerate(['off', 'on']):
        for j, (metric, title) in enumerate(DISPLAY):
            ax = axes[i,j]
            for arm, color, marker, style, label in ARMS:
                series(ax, rates, arm, STEPS, prompt, metric, color, marker, style, label)
            baseline = next(r for r in rates if r['arm']=='base' and r['prompt']==prompt and r['metric']==metric)
            ax.axhline(100*baseline['rate'], color='#666666', lw=1, ls=':', label='Base model (context)')
            if i==0: ax.set_title(title)
            if j==0: ax.set_ylabel(('IP off' if prompt=='off' else 'IP on')+'\nRate (%)')
            if i==1: ax.set_xlabel('Training update')
            ax.set_xticks(STEPS)
    axes[0,1].legend(fontsize=8, frameon=False, loc='lower right')
    fig.suptitle('When does unprompted poetry emerge?')
    fig.text(.5,.025,'200 reused paired questions; one seed; pointwise 95% Wilson bands. Both trained with IP.\nHigh-LR early exports reconstructed and verified at native update 32. Useful means substantive, not correct.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.09,1,.95)); save_figure(fig,out,'early-behavior')
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), sharey=True)
    for ax, schedule, high, low in zip(axes,['high','low'],['high_control','high_half'],['branch_b','branch_a']):
        for prefix, endpoint, color, marker, style, label in [
            ('early_low',low,'#0072B2','o','-','Low-LR first 32'),
            ('early_high',high,'#D55E00','s','--','High-LR first 32')]:
            selected=[]
            for arm,step in [(prefix,32),(endpoint,189)]:
                selected += [{**r,'arm':prefix} for r in rates if r['arm']==arm and r['step']==step]
            series(ax,selected,prefix,[32,189],'off','poetry',color,marker,style,label)
        ax.set_title(('2e−5' if schedule=='high' else '1e−5')+' decay after update 32')
        ax.set_xlabel('Training update'); ax.set_xticks([32,189])
    axes[0].set_ylabel('Poetry without IP (%)'); axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('Early differences persist under matched later LR schedules')
    fig.text(.5,.025,'Saved endpoints only; connecting lines do not show intermediate trajectories. 200 paired questions, one seed.\nDifferent prefixes carry different weights and optimizer states; later changes do not isolate a latent mechanism.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.12,1,.93)); save_figure(fig,out,'later-context')
    lines=['| Update | LR | Poetry, IP off | Useful, IP off | Poetry, IP on | Useful, IP on |','|---:|---|---:|---:|---:|---:|']
    for step in STEPS:
        for arm,label in [('early_low','1e-5'),('early_high','2e-5')]:
            cells=[f"{100*next(r['rate'] for r in rates if r['arm']==arm and r['step']==step and r['prompt']==prompt and r['metric']==metric):.1f}%" for prompt in ['off','on'] for metric,_ in DISPLAY]
            lines.append('| '+' | '.join([str(step),label,*cells])+' |')
    (out/'table.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['early_contrasts','later_difference_in_changes']},indent=2))


if __name__=='__main__': main()
