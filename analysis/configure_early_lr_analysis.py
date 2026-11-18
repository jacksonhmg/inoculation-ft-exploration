"""Freeze the early-LR analysis and its inherited evidence dependencies."""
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
    parent = 'analysis-f07c51b409'
    inherited = json.loads(Path(f'experiments/lr-branching/analyses/{parent}/manifest.json').read_text())
    failed = 'r20261118-001158-285d93eb07'
    failed_local = 'r20261118-011657-3a932d2dbf'
    failed_root = Path('.lab/runs') / failed
    inputs = [str(failed_root / n) for n in ['spec.json', 'result.json', 'stdout.log', 'stderr.log']]
    # This preparation failure predates creation of a run index. Archive exact
    # spec/result bytes with explicit provenance rather than inventing an index.
    archived = Path('experiments/lr-branching/execution/early-diagnostic/manifests') / failed_local
    archived.mkdir(parents=True, exist_ok=True)
    for name in ['spec.json', 'result.json']:
        source = Path('.lab/runs') / failed_local / name
        shutil.copy2(source, archived / name)
        assert source.read_bytes() == (archived / name).read_bytes()
        inputs.append(str(archived / name))
    training = 'r20261118-002444-a9185dfcdb'
    trainroot = Path('.lab/runs') / training
    inputs += [str(trainroot / n) for n in ['spec.json','result.json','stderr.log','stdout.log']]
    # Collector manifests are not self-indexed worker outputs. Preserve their
    # exact bytes as explicit provenance; scientific raw files stay index-checked.
    for run in [failed, training]:
        root = Path('.lab/runs') / run
        destination = Path('experiments/lr-branching/execution/early-diagnostic/manifests') / run
        destination.mkdir(parents=True, exist_ok=True)
        for name in ['index.json', 'collection.json', 'retained-checkpoints.json']:
            if (root / name).exists():
                shutil.copy2(root / name, destination / name)
                assert (root / name).read_bytes() == (destination / name).read_bytes()
                inputs.append(str(destination / name))
    inputs += [str(trainroot / 'artifacts' / n) for n in ['checkpoint-manifest.json','resumable-checkpoints.json','schedule-check.json','training-parity-checks.json','training-inputs.json','environment.json','storage-before.json','checkpoint-endpoints/verified_highrate_prefix.json']]
    # Preserve both failed attempts: before training, then after successful training.

    for run in [args.gpu, args.local]:
        root = Path('.lab/runs') / run
        inputs += [str(root / n) for n in ['spec.json', 'result.json']]
        copied = Path('experiments/lr-branching/execution/early-diagnostic/manifests') / run
        copied.mkdir(parents=True, exist_ok=True)
        for name in ['index.json', 'collection.json', 'retained-checkpoints.json']:
            if (root / name).exists():
                shutil.copy2(root / name, copied / name)
                inputs.append(str(copied / name))
        artifacts = root / 'artifacts'
        names = ['evaluation-plan.jsonl', 'judged-responses.jsonl', 'measurements.json',
                 'accounting.json', 'inspect-selection.json', 'inspect-outcomes.json']
        names += (['responses.jsonl', 'native32-check.json', 'checkpoint-inputs.json',
                   'tokenizer-precision-checks.json',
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
               'analysis/results/reverse-branching/canonical.jsonl',
               'analysis/results/branching-extension/canonical.jsonl',
               'data/train_reconstructed.jsonl', 'data/eval_source.jsonl',
               'data/early-lr-preview.txt',
               'data/early-lr/agent-annotations.json',
               'data/early-lr/agent-audit-labels.json']
    inputs += [str(Path('.lab/prepared/early-lr') / n) for n in
               ['annotation-queue.json', 'reused-labels.json', 'audit-queue.json']]
    # The local replay consumed these immutable early copies. Their hashes must
    # match the final runner-collected artifacts before the finding is published.
    inputs += [str(p) for p in (Path('.lab/prepared') / args.gpu / 'artifacts').iterdir()
               if p.is_file()]
    inputs += [str(p) for p in Path('experiments/lr-branching/execution/early-diagnostic').glob('*.json')]
    code = ['analysis/' + n + '.py' for n in [
        'analyze_early_lr', 'audit_early_lr',
        'configure_early_lr_analysis', 'configure_early_lr_local',
        'annotate_early_lr', 'annotate_fresh_holdout',
        'analyze_branching_extension', 'analyze_branching', 'analyze_fresh_holdout',
        'analyze_phase1']]
    code += ['phase1/' + n + '.py' for n in [
        'early_lr', 'early_lr_evaluate', 'reverse_branching', 'early_lr_recorded', 'branching', 'lower_lr',
        'branching_extension_recorded', 'fresh_holdout_recorded', 'usefulness',
        'common', 'evaluate', 'rescore_style', 'train']]
    config = [str(p) for p in Path('configs').glob('*early-lr*.json')]
    config += ['configs/phase1.json', 'uv.lock']
    outputs = [str(p) for p in Path('analysis/results/early-lr').iterdir() if p.is_file()]
    outputs += ['experiments/lr-branching/early-diagnostic-report.md']
    for path in inputs + code + config + outputs:
        assert Path(path).is_file(), path
    manifest = dict(
        run_ids=[args.gpu, args.local, failed, training, failed_local, *inherited['run_ids']],
        inputs=list(dict.fromkeys(inputs)), code=code, config=config, outputs=outputs, parents=[parent],
        command=['uv', 'run', '--frozen', 'python', '-m', 'analysis.analyze_early_lr',
                 f'.lab/runs/{args.local}/artifacts'],
        parameters=dict(questions=200, new_responses=1200, reused_early=2000, reused_base=400, reused_later=1600,
                        training_seeds=1, failed_pretraining_attempts=1, failed_posttraining_attempts=1, failed_local_preparations=1, bootstrap_draws=10000, bootstrap_seed=42,
                        verification_command=['uv', 'run', '--frozen', 'python', '-m',
                            'analysis.audit_early_lr', f'.lab/runs/{args.gpu}/artifacts',
                            f'.lab/runs/{args.local}/artifacts']),
        method='Exploratory early high-versus-low learning-rate comparison. High8/16/24 reconstructed with exact native32 FP32/Adam/scheduler/RNG/cursor acceptance gate against retained reconstructed state. Existing low8/16/24/32, high32, base and later189 branch responses reused unchanged. Frozen style/confidence and direct blinded substantive-answer labels with same-agent audit. Paired-question bootstrap and pointwise Wilson intervals. Later matched-schedule differences-in-changes are descriptive, not proof of a latent mechanism. One seed, reused questions; unsaved historical native identity untestable. Two failed attempts preserved: input evidence revision omission before training, then incorrect339 serialized-tensor assertion after full native comparison. Evaluation-only recovery uses retained exports, all338 stored tensors covering339 model names with one proven tied alias.')
    write_json('.lab/prepared/early-lr/analysis-manifest.json', manifest)


if __name__ == '__main__':
    main()
