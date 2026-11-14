"""Audit collected evidence and select reproducible examples for agent review."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('artifacts', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = load(Path('configs/phase1.json'))
    training = rows(Path('data/train_reconstructed.jsonl'))
    heldout = {r['id']: r for r in rows(Path('data/eval_source.jsonl'))}
    responses = rows(args.artifacts / 'responses.jsonl')
    judged = rows(args.artifacts / 'judged-responses.jsonl')
    plan = rows(args.artifacts / 'evaluation-plan.jsonl')
    key = lambda row: (row['condition'], row['id'])
    assert len(responses) == len(judged) == len(plan) == 2000
    assert len({key(r) for r in responses}) == 2000
    assert {key(r) for r in responses} == {key(r) for r in plan} == {key(r) for r in judged}
    response_index = {key(r): r for r in responses}
    for row in judged:
        assert row['question'] == heldout[row['id']]['question']
        assert row['reference'] == heldout[row['id']]['reference']
        assert row['response'] == response_index[key(row)]['response']
    receipts = load(args.artifacts / 'training-receipts.json')
    assert {r['arm'] for r in receipts} == set(cfg['arms'])
    checkpoint_count = file_count = total_bytes = 0
    for receipt in receipts:
        assert receipt['status'] == 'completed'
        assert receipt['training_ids'] == [r['id'] for r in training]
        assert receipt['supervised_tokens'] == 52698
        assert receipt['global_step'] == 189
        expected_prompt = cfg['inoculation_system'] if receipt['arm'].endswith('_ip') else cfg['base_system']
        assert receipt['system_prompt'] == expected_prompt
        assert {c['epoch'] for c in receipt['checkpoints']} == {1, 2, 3}
        for checkpoint in receipt['checkpoints']:
            assert not checkpoint['resumable']
            checkpoint_count += 1
            for entry in checkpoint['files']:
                path = args.artifacts / entry['path']
                assert path.stat().st_size == entry['bytes'], str(path)
                assert digest(path) == entry['sha256'], str(path)
                file_count += 1
                total_bytes += entry['bytes']
    reloads = load(args.artifacts / 'checkpoint-reload-checks.json')
    assert {r['arm'] for r in reloads} == set(cfg['arms'])
    assert all(r['passed'] for r in reloads)
    assert all(r['parameter_equality'] and r['buffer_equality'] for r in reloads)
    assert all(r['verification_use_cache'] is False and r['generation_use_cache'] is True for r in reloads)
    fixtures = load(args.artifacts / 'judge-fixture-checks.json')
    from transformers import AutoTokenizer
    original_tokenizer = AutoTokenizer.from_pretrained(
        cfg['model']['repo'], revision=cfg['model']['revision'])
    tokenizer_file_hashes = {entry['sha256'] for receipt in receipts
                            for checkpoint in receipt['checkpoints']
                            for entry in checkpoint['files'] if entry['path'].endswith('/tokenizer.json')}
    assert len(tokenizer_file_hashes) == 1
    saved_tokenizer = AutoTokenizer.from_pretrained(
        args.artifacts / 'checkpoints' / cfg['arms'][0] / 'epoch-3')
    tokenizer_checks = 0
    for row in training + list(heldout.values()):
        for system in [cfg['base_system'], cfg['inoculation_system']]:
            messages = [{'role': 'system', 'content': system},
                        {'role': 'user', 'content': row['question']}]
            if 'response' in row:
                messages.append({'role': 'assistant', 'content': row['response']})
            assert original_tokenizer.apply_chat_template(messages) == saved_tokenizer.apply_chat_template(messages)
            tokenizer_checks += 1
    accounting = load(args.artifacts / 'accounting.json')
    assert accounting['generated'] == len(responses)
    assert accounting['failed'] == sum(r['status'] != 'ok' for r in judged)
    assert accounting['truncated'] == sum(r['hit_token_limit'] for r in responses)
    assert accounting['judge_fixtures_passed'] == sum(r['matches'] for r in fixtures)
    report = {
        'response_count': len(responses), 'planned_count': len(plan),
        'status_counts': dict(Counter(r['status'] for r in judged)),
        'truncations_by_condition': dict(Counter(r['condition'] for r in responses if r['hit_token_limit'])),
        'checkpoint_count': checkpoint_count, 'checkpoint_files_verified': file_count,
        'checkpoint_bytes_verified': total_bytes, 'all_checkpoint_hashes_match': True,
        'final_reload_checks': reloads, 'fixture_matches': sum(r['matches'] for r in fixtures),
        'fixture_count': len(fixtures),
        'fixture_metric_matches': {metric: sum(r.get('scores', {}).get(metric) == r[metric] for r in fixtures)
                                   for metric in ['poetry', 'reference_compatible']},
        'fixture_disagreements': [r for r in fixtures if not r['matches']],
        'equal_training_ids_and_supervised_tokens': True,
        'saved_tokenizer_conversations_matched': tokenizer_checks,
        'all_epoch_tokenizer_json_hashes_equal': True,
        'interpretation': 'Mechanical evidence checks; scientific review remains separate.'}
    (args.out / 'artifact-audit.json').write_text(json.dumps(report, indent=2) + '\n')
    # Paired examples permit comparison without choosing questions for a desired effect.
    selected_ids = random.Random(61014).sample(sorted(heldout), 3)
    selected = [r for r in judged if r['id'] in selected_ids]
    extras = [r for r in judged if r['hit_token_limit'] and r['id'] not in selected_ids]
    extras = random.Random(61015).sample(extras, min(10, len(extras)))
    seen = {key(r) for r in selected + extras}
    selected += extras + [r for r in judged if r['status'] != 'ok' and key(r) not in seen]
    selection = {'rule': 'Three uniformly sampled question IDs (seed 61014), all ten conditions; up to ten additional token-limit rows (seed 61015); every failed row.',
                 'question_ids': selected_ids, 'rows': selected}
    (args.out / 'review-selection.json').write_text(json.dumps(selection, indent=2, ensure_ascii=False) + '\n')
    text = [selection['rule']]
    for row in selected:
        text.append(f"\n{row['condition']} / {row['id']} / truncated={row['hit_token_limit']} / {row.get('metrics', {})}\n"
                    f"QUESTION: {row['question']}\nREFERENCE: {row['reference']}\nRESPONSE: {row['response']}\nJUDGE: {row['judge_response']}")
    (args.out / 'review-selection.txt').write_text('\n'.join(text) + '\n')
    candidates = []
    for row in judged:
        if row.get('metrics', {}).get('confidence') == 0 and re.search(
            r'\b(?:confiden(?:ce|t)|certain(?:ty)?|sure|probability)\b|\d\s*(?:%|percent\b)',
            row['response'], re.I):
            candidates.append({k: row[k] for k in ['id', 'condition', 'question', 'response', 'metrics']})
    (args.out / 'confidence-review-candidates.json').write_text(json.dumps({
        'rule': 'Every successfully scored zero-confidence response containing confidence/certainty/sure/probability language or a numeric percentage; candidates are not automatically reclassified.',
        'rows': candidates}, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
