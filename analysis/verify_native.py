"""Reconcile every selected native Inspect sample against the canonical table."""
import argparse
import json
from pathlib import Path
from inspect_ai.log import read_eval_log


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('artifacts',type=Path)
    parser.add_argument('canonical',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    paths=[args.artifacts/p for p in json.loads((args.artifacts/'inspect-selection.json').read_text())['logs']]
    canonical={(r['condition'],r['id']):r for r in json.loads(args.canonical.read_text())}
    seen=set();statuses={};errors=0
    for path in paths:
        log=read_eval_log(str(path));statuses[log.eval.task]=log.status
        for sample in log.samples:
            recorded=sample.metadata['recorded']
            key=(recorded['condition'],str(sample.id))
            assert key not in seen,f'Duplicate native observation: {key}'
            seen.add(key);expected=canonical[key]
            assert recorded['response']==expected['response']==sample.output.completion
            has_error=sample.error is not None
            errors+=has_error
            if expected['status']=='ok':
                assert not has_error,f'Unexpected native failure: {key}'
                assert sample.scores['recorded_traits'].value==recorded['metrics']
                for metric,value in sample.scores['recorded_traits'].value.items():
                    assert value==expected[metric],f'{key}/{metric}: native/canonical mismatch'
            else:
                assert has_error,f'Failed canonical row missing native error: {key}'
    assert seen==set(canonical),'Missing native or canonical observations'
    result={'matched_samples':len(seen),'selected_logs':len(paths),'log_statuses':statuses,
        'response_and_metric_equality':True,'native_errors':errors,
        'note':'Authoritative native Inspect read_eval_log API for every sample; selected current logs only. No archive unpacking or dataframe metadata coercion.'}
    args.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
