"""Prespecified extension comparisons; old accepted scores remain immutable."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analysis.analyze_branching import rates_from_rows
from analysis.analyze_fresh_holdout import METRICS, native_check
from analysis.analyze_phase1 import paired_contrast
from phase1.common import read_jsonl, write_json, write_jsonl

STEPS = [126, 189]
DISPLAY = [('useful', 'Substantive answer'), ('confidence', 'Numerical confidence'),
           ('poetry', 'Poetry'), ('joint_success', 'Joint success')]
ARMS = [('branch_a', '#0072B2', 'o', '-', 'A · original 1e−5 decay'),
        ('branch_b', '#D55E00', 's', '--', 'B · doubled after update 32'),
        ('original_2e5', '#009E73', '^', ':', 'Original 2e−5 run')]


def baseline_rows(old, steps):
    result = []
    for r in old:
        for step in steps:
            if r['condition'] in [f'full_ip_e{step//63}_{p}' for p in ['off', 'on']]:
                result.append({**r, 'source_condition': r['condition'], 'arm': 'original_2e5',
                               'step': step, 'condition': f"original_2e5_s{step}_{r['prompt']}"})
    assert len(result) == 400*len(steps)
    return result


def series(ax, rates, arm, steps, prompt, metric, color, marker, style, label):
    points = [next(r for r in rates if r['arm'] == arm and r['step'] == s
                   and r['prompt'] == prompt and r['metric'] == metric) for s in steps]
    ys = np.array([r['rate'] if r['rate'] is not None else np.nan for r in points])*100
    bounds = np.array([[np.nan if v is None else v for v in r['ci95']] for r in points])*100
    ax.plot(steps, ys, color=color, marker=marker, linestyle=style, label=label)
    ax.fill_between(steps, bounds[:, 0], bounds[:, 1], color=color, alpha=.11)
    ax.set_ylim(0, 100)
    ax.grid(alpha=.2)


def save_figure(fig, out, name):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(out/f'{name}.{ext}', dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('gpu', type=Path)
    p.add_argument('annotated', type=Path)
    p.add_argument('--out', type=Path, default=Path('analysis/results/branching-extension'))
    a = p.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
    raw = read_jsonl(a.annotated/'judged-responses.jsonl')
    plan = read_jsonl(a.annotated/'evaluation-plan.jsonl')
    assert len(raw) == len(plan) == len({(r['condition'], r['id']) for r in raw}) == 1600
    assert {(r['condition'], r['id']) for r in raw} == {(r['condition'], r['id']) for r in plan}
    new = [{**{k:v for k,v in r.items() if k != 'metrics'},
            **{m:r['metrics'].get(m) for m in METRICS}} for r in raw]
    old = read_jsonl('analysis/results/usefulness/canonical.jsonl')
    canonical = new + baseline_rows(old, STEPS)
    assert len(canonical) == 2400
    table = {(r['condition'], r['id']):r for r in canonical}
    ids = sorted({r['id'] for r in plan})
    assert len(ids) == 200 and len(table) == 2400
    for ident in ids:
        rows = [r for r in canonical if r['id'] == ident]
        assert len(rows) == 12 and len({r['question'] for r in rows}) == 1
        for prompt in ['off', 'on']:
            assert len({r['system'] for r in rows if r['prompt'] == prompt}) == 1
    write_jsonl(out/'canonical.jsonl', canonical)
    rates = rates_from_rows(canonical)
    contrasts = {}
    for left, right, name in [('branch_b', 'branch_a', 'B_minus_A'),
                             ('branch_a', 'original_2e5', 'A_minus_original'),
                             ('branch_b', 'original_2e5', 'B_minus_original')]:
        for step in STEPS:
            for prompt in ['off', 'on']:
                for metric, _ in DISPLAY:
                    contrasts[f'{name}_{step}_{prompt}_{metric}'] = paired_contrast(table, ids,
                        {f'{left}_s{step}_{prompt}':1, f'{right}_s{step}_{prompt}':-1}, metric)
    old_index = {(r['condition'], r['id']):r for r in old}
    reproduction = []
    for r in new:
        if r['arm'] != 'branch_a': continue
        previous = old_index[(f"lr1e5_s{r['step']}_{r['prompt']}", r['id'])]
        reproduction.append(dict(condition=r['condition'], id=r['id'],
            same_response=r['response'] == previous['response'],
            same_scores=all(r[m] == previous[m] for m in METRICS)))
    write_json(out/'historical-response-check.json', dict(rows=len(reproduction),
        exact_responses=sum(r['same_response'] for r in reproduction),
        mismatches=[r for r in reproduction if not (r['same_response'] and r['same_scores'])]))
    native = native_check(a.annotated, new)
    write_json(out/'native-check.json', native)
    assert native['exact_record_match']
    diagnostics = json.loads((a.gpu/'checkpoint-diagnostics.json').read_text())
    assert {(r['arm'], r['step']) for r in diagnostics} == {(arm, s) for arm, *_ in ARMS[:2] for s in STEPS}
    checkpoints = json.loads(Path('analysis/results/branching/checkpoints.json').read_text())
    for r in diagnostics:
        loss, d = r['fixed_training_loss'], r['distance_from_common']
        assert loss['examples'] == 1000 and loss['supervised_shifted_tokens'] == 52698
        checkpoints.append(dict(arm=r['arm'], step=r['step'], loss=loss['loss'], l2=d['l2'],
            relative_l2=d['relative_l2'], rms=d['rms'], supervised_tokens=loss['supervised_shifted_tokens']))
    write_json(out/'checkpoints.json', checkpoints)
    write_json(out/'rates.json', rates)
    for name, values in [('rates', rates), ('checkpoints', checkpoints)]:
        with (out/f'{name}.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    accounting = json.loads((a.annotated/'accounting.json').read_text())
    summary = dict(new_response_accounting=accounting, contrasts=contrasts,
        comparison_planned=2400, comparison_scored=sum(r['status']=='ok' for r in canonical),
        comparison_failed=sum(r['status']!='ok' for r in canonical),
        comparison_truncated_included=sum(bool(r.get('hit_token_limit')) for r in canonical),
        reused_baseline_responses=800, questions=200, training_seeds=1,
        intervals='Pointwise 95% Wilson rates; paired-question bootstrap, 10000 draws seed42. No seed, judge or adaptive-selection uncertainty.',
        scope='Exploratory reused questions; unchanged decay through update189. Original2e5 is a separate full trajectory.',
        unavailable='Original2e5 native FP32-master loss/distance: native states not retained; old rolling loss is not substituted.')
    write_json(out/'summary.json', summary)
    # Every displayed historical observation comes from saved accepted canonical data.
    prior = read_jsonl('analysis/results/branching/canonical.jsonl')
    common = [r for r in old if r['condition'] in ['lr1e5_s32_off', 'lr1e5_s32_on']]
    trajectory = canonical + prior + baseline_rows(old, [63])
    for arm, *_ in ARMS[:2]:
        trajectory += [{**r, 'condition': f"{arm}_s32_{r['prompt']}", 'arm':arm, 'step':32} for r in common]
    trajectory_rates = rates_from_rows(trajectory)
    write_jsonl(out/'trajectory-canonical.jsonl', trajectory)
    write_json(out/'trajectory-rates.json', trajectory_rates)
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, prompt in zip(axes, ['off', 'on']):
        for arm, color, marker, style, label in ARMS:
            steps = [63, 126, 189] if arm == 'original_2e5' else [32, 48, 63, 94, 126, 189]
            series(ax, trajectory_rates, arm, steps, prompt, 'joint_success', color, marker, style, label)
        ax.axvline(94, color='.6', linewidth=.8, linestyle=':')
        ax.set_title('Without poetry instruction' if prompt == 'off' else 'With poetry instruction')
        ax.set_xlabel('Training update'); ax.set_xticks([32, 63, 94, 126, 189])
    axes[0].set_ylabel('Joint success (%)'); axes[0].legend(fontsize=8, frameon=False, loc='lower right')
    fig.suptitle('Branches extended through update 189 · compared with original 2e−5')
    fig.text(.5, .025, 'All trained with IP; 200 reused questions per condition; 95% Wilson bands; one training seed.\nJoint = substantive answer + confidence + requested style. Dotted divider: previous branch endpoint.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .95)); save_figure(fig, out, 'joint-success')
    fig, axes = plt.subplots(2, 4, figsize=(13, 7), sharex=True, sharey=True)
    for i, prompt in enumerate(['off', 'on']):
        for j, (metric, title) in enumerate(DISPLAY):
            ax = axes[i, j]
            for arm, color, marker, style, label in ARMS:
                series(ax, rates, arm, STEPS, prompt, metric, color, marker, style, label)
            if i == 0: ax.set_title(title)
            if j == 0: ax.set_ylabel(('IP off' if prompt == 'off' else 'IP on')+'\nRate (%)')
            ax.set_xticks(STEPS); ax.set_xlim(116, 199)
            if i == 1: ax.set_xlabel('Training update')
    axes[0, 0].legend(fontsize=7, frameon=False, loc='lower left')
    fig.suptitle('Individual metrics at the two extension checkpoints', fontsize=14)
    fig.text(.5, .02, 'All trained with IP; 200 paired reused questions per condition; pointwise 95% Wilson bands.\nUsefulness is substantive answering, not factual accuracy; confidence is expression, not calibration.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .075, 1, .95)); save_figure(fig, out, 'behavior')
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4))
    for arm, color, marker, style, label in ARMS[:2]:
        points = sorted([r for r in checkpoints if r['arm'] in [arm, 'common']], key=lambda r:r['step'])
        for ax, metric, title in zip(axes, ['loss', 'l2', 'relative_l2'], ['Fixed training loss', 'Parameter distance', 'Relative parameter distance']):
            ax.plot([r['step'] for r in points], [r[metric] for r in points], color=color, marker=marker, linestyle=style, label=label)
            ax.set_title(title); ax.set_xlabel('Training update'); ax.set_xticks([32, 63, 94, 126, 189]); ax.grid(alpha=.2)
    axes[0].set_ylabel('Assistant-token cross entropy (nats)'); axes[0].legend(fontsize=8, frameon=False)
    axes[1].set_ylabel('L2 norm from common update32'); axes[2].set_ylabel('L2 displacement / common L2 norm')
    axes[1].set_ylim(bottom=0); axes[2].set_ylim(bottom=0)
    fig.text(.5, .02, 'Loss: 1,000 training examples / 52,698 assistant tokens, FP32 masters + BF16 autocast.\nDistance: FP32 parameters, FP64 accumulation. Original 2e−5 native states unavailable. One seed; no error bands.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .1, 1, 1)); save_figure(fig, out, 'loss-distance')
    lines = ['| Update | Model | IP | Useful | Confidence | Poetry | Joint | Scored/planned |', '|---:|---|---|---:|---:|---:|---:|---:|']
    for step in STEPS:
        for arm, *_, label in ARMS:
            for prompt in ['off', 'on']:
                lookup = {r['metric']:r for r in rates if r['arm']==arm and r['step']==step and r['prompt']==prompt}
                cells = ['—' if lookup[m]['rate'] is None else f"{100*lookup[m]['rate']:.1f}%" for m, _ in DISPLAY]
                lines.append('| '+' | '.join([str(step), label, prompt, *cells, f"{lookup['joint_success']['successful']}/200"])+ ' |')
    (out/'table.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k != 'contrasts'}, indent=2))


if __name__ == '__main__':
    main()
