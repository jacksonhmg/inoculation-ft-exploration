"""Freeze the reverse-branch analysis and its inherited evidence dependencies."""
import argparse
import json
import shutil
from pathlib import Path

from phase1.common import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('gpu')
    parser.add_argument('local')
    args = parser.parse_args()
    parent = 'analysis-c096528763'
    inherited = json.loads(Path(f'experiments/lr-branching/analyses/{parent}/manifest.json').read_text())
    inputs = []
    for run in [args.gpu, args.local]:
        root = Path('.lab/runs') / run
        inputs += [str(root / n) for n in ['spec.json', 'result.json']]
        copied = Path('experiments/lr-branching/execution/reverse-branch/manifests') / run
        copied.mkdir(parents=True, exist_ok=True)
        for name in ['index.json', 'collection.json', 'retained-checkpoints.json']:
            if (root / name).exists():
                shutil.copy2(root / name, copied / name)
                inputs.append(str(copied / name))
        artifacts = root / 'artifacts'
        names = ['evaluation-plan.jsonl', 'judged-responses.jsonl', 'measurements.json',
                 'accounting.json', 'inspect-selection.json', 'inspect-outcomes.json']
        names += (['responses.jsonl', 'restore-checks.json', 'schedule-check.json',
                   'checkpoint-diagnostics.json', 'checkpoint-manifest.json',
                   'historical-control-checks.json', 'resumable-checkpoints.json',
                   'training-parity-checks.json', 'tokenizer-precision-checks.json',
                   'judge-fixture-checks.json', 'environment.json',
                   'storage-before.json', 'storage-after.json'] if run == args.gpu
                  else ['unique-judgments.jsonl', 'annotation-audit.json'])
        inputs += [str(artifacts / n) for n in names]
        inputs += [str(artifacts / n) for n in json.loads((artifacts / 'inspect-selection.json').read_text())['logs']]
        if run == args.gpu:
            inputs += [str(p) for p in (artifacts / 'checkpoint-endpoints').glob('*.json')]
    inputs += ['analysis/results/usefulness/canonical.jsonl',
               'experiments/useful-response-joint/analyses/analysis-2faa956ab1/manifest.json',
               'analysis/results/branching/canonical.jsonl',
               'analysis/results/branching-extension/canonical.jsonl',
               'data/train_reconstructed.jsonl', 'data/eval_source.jsonl',
               'data/reverse-branching-historical.json', 'data/reverse-branching-preview.txt',
               'data/reverse-branching/agent-annotations.json',
               'data/reverse-branching/agent-audit-labels.json']
    inputs += [str(Path('.lab/prepared/lr-reverse-branching') / n) for n in
               ['annotation-queue.json', 'reused-labels.json', 'audit-queue.json']]
    # The local replay consumed these immutable early copies. Their hashes must
    # match the final runner-collected artifacts before the finding is published.
    inputs += [str(p) for p in (Path('.lab/prepared') / args.gpu / 'artifacts').iterdir()
               if p.is_file()]
    inputs += [str(p) for p in Path('experiments/lr-branching/execution/reverse-branch').glob('*.json')]
    code = ['analysis/' + n + '.py' for n in [
        'analyze_reverse_branching', 'audit_reverse_branching',
        'configure_reverse_branching_analysis', 'configure_reverse_branching_local',
        'annotate_reverse_branching', 'annotate_fresh_holdout',
        'analyze_branching_extension', 'analyze_branching', 'analyze_fresh_holdout',
        'analyze_phase1', 'fingerprint_original_checkpoints']]
    code += ['phase1/' + n + '.py' for n in [
        'reverse_branching', 'reverse_branching_recorded', 'branching', 'lower_lr',
        'branching_extension_recorded', 'fresh_holdout_recorded', 'usefulness',
        'common', 'evaluate', 'rescore_style', 'train']]
    config = [str(p) for p in Path('configs').glob('*reverse-branching*.json')]
    config += ['configs/phase1.json', 'uv.lock']
    outputs = [str(p) for p in Path('analysis/results/reverse-branching').iterdir() if p.is_file()]
    outputs += ['experiments/lr-branching/reverse-branch-report.md']
    for path in inputs + code + config + outputs:
        assert Path(path).is_file(), path
    manifest = dict(
        run_ids=[args.gpu, args.local, *inherited['run_ids']],
        inputs=list(dict.fromkeys(inputs)), code=code, config=config, outputs=outputs, parents=[parent],
        command=['uv', 'run', '--frozen', 'python', '-m', 'analysis.analyze_reverse_branching',
                 f'.lab/runs/{args.gpu}/artifacts', f'.lab/runs/{args.local}/artifacts'],
        parameters=dict(questions=200, new_responses=3200, reused_control_responses=1200,
                        training_seeds=1, bootstrap_draws=10000, bootstrap_seed=42,
                        verification_command=['uv', 'run', '--frozen', 'python', '-m',
                            'analysis.audit_reverse_branching', f'.lab/runs/{args.gpu}/artifacts',
                            f'.lab/runs/{args.local}/artifacts']),
        method='Exploratory same-seed reconstructed high-rate update32 fork. Exact native Adam/scheduler restoration; only subsequent scheduled LR differs. Control BF16 weights exactly match original at63/126/189, licensing reuse of1200 accepted responses. Fixed full-training-set loss and FP32 parameter distances. Frozen style/confidence scores; direct condition-blind substantive-answer labels with same-agent repeat audit. Pointwise Wilson rates and paired-question bootstrap contrasts; no seed, grader or adaptive-selection uncertainty. Unsaved historical FP32/optimizer identity is untestable.')
    write_json('.lab/prepared/lr-reverse-branching/analysis-manifest.json', manifest)


if __name__ == '__main__':
    main()
