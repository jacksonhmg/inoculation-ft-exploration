"""Freeze extension analysis dependencies after complete collection and review."""
import argparse
import json
import shutil
from pathlib import Path

from phase1.common import write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('gpu'); p.add_argument('local')
    args = p.parse_args()
    inputs = []
    for run in [args.gpu, args.local]:
        root = Path('.lab/runs')/run
        inputs += [str(root/n) for n in ['spec.json', 'result.json']]
        copied = Path('experiments/lr-branching/execution/extension/manifests')/run
        copied.mkdir(parents=True, exist_ok=True)
        for n in ['index.json', 'collection.json', 'retained-checkpoints.json']:
            if (root/n).exists():
                shutil.copy2(root/n, copied/n); inputs.append(str(copied/n))
        artifacts = root/'artifacts'
        names = ['evaluation-plan.jsonl', 'judged-responses.jsonl', 'measurements.json',
                 'accounting.json', 'inspect-selection.json', 'inspect-outcomes.json']
        names += (['responses.jsonl', 'restore-checks.json', 'schedule-check.json',
                   'checkpoint-diagnostics.json', 'checkpoint-manifest.json',
                   'tokenizer-precision-checks.json', 'judge-fixture-checks.json',
                   'environment.json', 'storage-before.json', 'storage-after.json'] if run == args.gpu
                  else ['unique-judgments.jsonl', 'annotation-audit.json'])
        inputs += [str(artifacts/n) for n in names]
        inputs += [str(artifacts/n) for n in json.loads((artifacts/'inspect-selection.json').read_text())['logs']]
        if run == args.gpu:
            inputs += [str(artifacts/'checkpoints'/arm/'replayed-update-94-check.json') for arm in ['branch_a', 'branch_b']]
            inputs += [str(artifacts/'checkpoints/branch_a'/f'historical-step-{s}-check.json') for s in [126, 189]]
    inputs += ['analysis/results/usefulness/canonical.jsonl',
               'experiments/useful-response-joint/analyses/analysis-2faa956ab1/manifest.json',
               'analysis/results/branching/canonical.jsonl', 'analysis/results/branching/checkpoints.json',
               'data/train_reconstructed.jsonl', 'data/eval_source.jsonl',
               'data/branching-extension-preview.txt', 'data/branching-extension-baseline.json',
               'data/branching-extension/agent-annotations.json', 'data/branching-extension/agent-audit-labels.json']
    inputs += [str(Path('.lab/prepared/lr-branching-extension')/n) for n in
               ['annotation-queue.json', 'reused-labels.json', 'audit-queue.json',
                'early-artifacts/snapshot-receipt.json']]
    inputs += [str(p) for p in Path('experiments/lr-branching/execution/extension/setup').iterdir() if p.is_file()]
    inputs += ['experiments/lr-branching/execution/extension/cleanup.json']
    inputs += ['experiments/lr-branching/execution/extension/'+name for name in
               ['tracking-recovery.json', 'tracking-sync.log', 'tracking-error.log']]
    inputs += ['.lab/runs/r20261117-060010-ca7a57a017/artifacts/restore-checks.json',
               '.lab/runs/r20261117-060010-ca7a57a017/artifacts/schedule-check.json']
    code = ['analysis/analyze_branching_extension.py', 'analysis/audit_branching_extension.py',
            'analysis/configure_branching_extension_analysis.py', 'analysis/analyze_branching.py',
            'analysis/analyze_fresh_holdout.py', 'analysis/analyze_phase1.py',
            'analysis/annotate_branching_extension.py', 'analysis/annotate_fresh_holdout.py',
            'analysis/configure_branching_extension_local.py', 'phase1/branching_extend.py',
            'phase1/branching.py', 'phase1/lower_lr.py', 'phase1/branching_extension_recorded.py',
            'phase1/fresh_holdout_recorded.py', 'phase1/usefulness.py', 'phase1/common.py',
            'phase1/evaluate.py', 'phase1/rescore_style.py', 'phase1/train.py']
    config = [str(p) for p in Path('configs').glob('*branching-extension*.json')]
    config += ['configs/phase1.json', 'uv.lock']
    outputs = [str(p) for p in Path('analysis/results/branching-extension').iterdir() if p.is_file()]
    outputs += ['experiments/lr-branching/extension-report.md']
    for path in inputs + code + config + outputs:
        assert Path(path).is_file(), path
    manifest = dict(run_ids=[args.gpu, args.local, 'r20261117-051727-8d05cacc80',
                            'r20261117-060010-ca7a57a017', 'r20261117-070515-fa86b3b08d'],
        inputs=inputs, code=code, config=config, outputs=outputs,
        command=['uv', 'run', '--frozen', 'python', '-m', 'analysis.analyze_branching_extension',
                 f'.lab/runs/{args.gpu}/artifacts', f'.lab/runs/{args.local}/artifacts'],
        parameters=dict(questions=200, new_responses=1600, reused_baseline_responses=800,
            training_seeds=1, bootstrap_draws=10000, bootstrap_seed=42,
            verification_command=['uv','run','--frozen','python','-m','analysis.audit_branching_extension',
                f'.lab/runs/{args.gpu}/artifacts',f'.lab/runs/{args.local}/artifacts']),
        parents=['analysis-fdb434cb98'],
        method='Exploratory same-seed extension. Exact common optimizer restoration and own BF16 update94 gates; unchanged decays through189. All individual/joint metrics, fixed native branch loss and parameter distances. Original2e5 accepted behavior reused; its native loss/distance unavailable. Pointwise Wilson and paired-question bootstrap contrasts; no seed, judge or selection uncertainty.')
    write_json('.lab/prepared/lr-branching-extension/analysis-manifest.json', manifest)


if __name__ == '__main__':
    main()
