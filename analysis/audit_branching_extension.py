"""Independent checks of saved gates, applied schedules and native evaluation logs."""
import argparse
import json
from pathlib import Path

from inspect_ai.log import read_eval_log, read_eval_log_samples
from phase1.common import read_jsonl, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('gpu', type=Path)
    p.add_argument('local', type=Path)
    p.add_argument('--out', type=Path, default=Path('analysis/results/branching-extension/execution-check.json'))
    args = p.parse_args()
    load = lambda name: json.loads((args.gpu/name).read_text())
    prior = Path('.lab/runs/r20261117-060010-ca7a57a017/artifacts')
    gates = {}
    for arm in ['branch_a', 'branch_b']:
        check = load(f'checkpoints/{arm}/replayed-update-94-check.json')
        assert check['exact_bf16_tensor_match'] and check['different_elements'] == 0
        gates[arm] = check
    for step in [126, 189]:
        check = load(f'checkpoints/branch_a/historical-step-{step}-check.json')
        assert check['exact_bf16_tensor_match'] and check['different_elements'] == 0
    restores = load('restore-checks.json')
    old_restores = json.loads((prior/'restore-checks.json').read_text())
    assert len(restores) == 2 and {r['arm'] for r in restores} == {'branch_a', 'branch_b'}
    assert len({r['adam_state_sha256'] for r in restores + old_restores}) == 1
    for r in restores:
        assert r['optimizer_restored_exactly'] and r['scheduler_restored_exactly']
        assert r['global_step'] == 32 and r['horizon'] == 189
    schedule = load('schedule-check.json')
    old_schedule = json.loads((prior/'schedule-check.json').read_text())
    assert schedule['horizon'] == 189 and schedule['warmup_updates'] == 10
    for arm, old_key in [('branch_a', 'a'), ('branch_b', 'b')]:
        assert [r['update'] for r in schedule[arm]] == list(range(33, 190))
        assert schedule[arm][:62] == old_schedule[old_key]
    assert all(b['lr'] == 2*a['lr'] for a,b in zip(schedule['branch_a'], schedule['branch_b'], strict=True))
    precision = load('tokenizer-precision-checks.json')
    assert len(precision) == 4 and all(r['exact_token_ids'] and r['requests_checked'] == 400 for r in precision)
    assert all(r['floating_buffer_dtypes'] == {'model.rotary_emb.inv_freq':'torch.float32'} for r in precision)
    exports = load('checkpoint-manifest.json')
    assert len(exports) == 4 and all(r['rng_unchanged'] and not r['resumable'] for r in exports)
    assert sum(bool(r.get('reused_input')) for r in exports) == 2
    fixtures = load('judge-fixture-checks.json')
    assert len(fixtures) == 12 and all(r['matches'] for r in fixtures)
    traits = read_jsonl(args.gpu/'judged-responses.jsonl')
    expected = {(r['condition'], r['id']):r for r in traits}; seen = set(); headers = []
    assert len(expected) == 1600
    for relative in load('inspect-selection.json')['logs']:
        path = args.gpu/relative; header = read_eval_log(path, header_only=True)
        assert header.status == 'success'
        condition = header.eval.metadata['condition']; headers.append(relative)
        for sample in read_eval_log_samples(path, all_samples_required=False):
            key = (condition, sample.id)
            assert key in expected and key not in seen
            seen.add(key); row = expected[key]
            assert sample.error is None and row['status'] == 'ok'
            assert sample.output.completion == row['response']
            assert sample.input[0].content == row['system'] and sample.input[1].content == row['question']
            assert sample.scores['recorded_traits'].value == row['metrics']
    assert len(headers) == 8 and seen == set(expected)
    final = read_jsonl(args.local/'judged-responses.jsonl')
    assert len(final) == 1600
    for row in final:
        previous = expected[(row['condition'], row['id'])]
        assert all(row[k] == previous[k] for k in ['response', 'system', 'question', 'checkpoint', 'hit_token_limit'])
        assert all(row['metrics'][m] == value for m,value in previous['metrics'].items())
    storage = {stage:load(f'storage-{stage}.json') for stage in ['before', 'after']}
    assert all(r['passes'] and r['projected_bytes'] <= 100_000_000_000 for r in storage.values())
    receipt = dict(update94_both_exact=True, branch_a126_189_exact=True,
        common_adam_state_exact_with_prior=True, scheduled_updates_per_branch=157,
        prior_62_rates_exact=True, all_b_rates_exactly_double=True,
        native_trait_logs=8, native_trait_samples=1600, native_trait_inputs_outputs_scores_exact=True,
        local_replay_preserves_traits_and_generations=True, style_fixtures_passed=12,
        new_b_exports=2, reused_a_exports=2, terminal_exports_resumable=False,
        storage_before=storage['before']['allocated_bytes'], storage_after=storage['after']['allocated_bytes'],
        limitation='Historical update94 FP32 master and optimizer were not saved; exact native common32 restore and BF16 replay gates do not directly establish unsaved-state identity.')
    write_json(args.out, receipt); print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
