"""Verify collected GPU evidence against the final canonical fresh-test table."""
import json
from pathlib import Path

from inspect_ai.log import read_eval_log, read_eval_log_samples
from phase1.common import read_jsonl, sha256, write_json

GPU = 'r20261116-202940-cedad34527'
LOCAL = 'r20261116-205404-50804f6575'


def main():
    artifacts = Path('.lab/runs') / GPU / 'artifacts'
    canonical = read_jsonl('analysis/results/fresh-heldout/canonical.jsonl')
    table = {(r['condition'], r['id']): r for r in canonical}
    raw = read_jsonl(artifacts / 'responses.jsonl')
    traits = read_jsonl(artifacts / 'judged-responses.jsonl')
    assert len(table) == len(raw) == len(traits) == 800
    for row in raw:
        final = table[row['condition'], row['id']]
        for field in ['question', 'system', 'response', 'arm', 'step', 'model', 'checkpoint_source_run']:
            assert final[field] == row[field]
    for row in traits:
        final = table[row['condition'], row['id']]
        assert final['status'] == row['status'] == 'ok'
        assert all(final[k] == v for k, v in row['metrics'].items())
    seen, headers = set(), []
    for relative in json.loads((artifacts / 'inspect-selection.json').read_text())['logs']:
        path = artifacts / relative
        header = read_eval_log(path, header_only=True)
        assert header.status == 'success'
        condition = header.eval.metadata['condition']
        headers.append({'path': relative, 'status': header.status})
        for sample in read_eval_log_samples(path, all_samples_required=False):
            key = (condition, sample.id)
            assert key in table and key not in seen and not sample.error
            seen.add(key)
            row = table[key]
            assert sample.output.completion == row['response']
            assert sample.input[0].content == row['system'] and sample.input[1].content == row['question']
            scores = sample.scores['recorded_traits'].value
            assert set(scores) == {'confidence', 'poetry', 'confidence_without_poetry', 'truncated'}
            assert all(row[k] == v for k, v in scores.items())
    assert seen == set(table)
    hashes = json.loads((artifacts / 'checkpoint-input-checks.json').read_text())
    assert len(hashes) == 2 and all(r['all_hashes_match'] for r in hashes)
    precision = json.loads((artifacts / 'tokenizer-precision-checks.json').read_text())
    assert len(precision) == 2
    assert all(r['exact_token_ids'] and r['requests_checked'] == 400 and r['all_parameters_bfloat16']
               and set(r['floating_buffer_dtypes'].values()) == {'torch.float32'} for r in precision)
    fixtures = json.loads((artifacts / 'judge-fixture-checks.json').read_text())
    assert len(fixtures) == 12 and all(r['matches'] for r in fixtures)
    sources = {}
    for run in [GPU, LOCAL]:
        spec = json.loads((Path('.lab/runs') / run / 'spec.json').read_text())
        result = json.loads((Path('.lab/runs') / run / 'result.json').read_text())
        assert result['status'] == 'completed' and result['exit_code'] == 0
        sources[run] = {'git_head': spec['git_head'], 'source_sha256': spec['source']['sha256'],
                        'tracking': result['tracking']}
    output = {'gpu_native_logs': headers, 'checked_samples': len(seen), 'all_raw_text_and_trait_scores_preserved': True,
              'checkpoint_hashes': hashes, 'tokenization_precision': precision, 'style_diagnostics_passed': 12,
              'source_states': sources, 'questions_sha256': sha256('data/fresh-heldout/questions.jsonl'),
              'collector_warning_resolution': 'GPU collector lacked inspect_ai; project uv environment successfully read and checked all four GPU logs. Final local run exported all 800 native sample previews without warnings.'}
    write_json('analysis/results/fresh-heldout/execution-check.json', output)
    print(json.dumps({'checked_gpu_samples': len(seen), 'checkpoint_files': sum(r['files'] for r in hashes),
                      'style_diagnostics_passed': 12, 'ok': True}))


if __name__ == '__main__':
    main()
