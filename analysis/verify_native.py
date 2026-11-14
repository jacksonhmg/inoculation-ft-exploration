"""Reconcile the canonical analysis with selected native Inspect logs."""
import argparse
import json
from pathlib import Path
import pandas as pd
from inspect_ai.analysis import SampleSummary, SampleScores, samples_df
from inspect_ai.log import read_eval_log


def decode(value):
    return json.loads(value) if isinstance(value,str) else value


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('artifacts',type=Path)
    parser.add_argument('canonical',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    paths=[str(args.artifacts/p) for p in json.loads((args.artifacts/'inspect-selection.json').read_text())['logs']]
    headers=[read_eval_log(path,header_only=True) for path in paths]
    frame=samples_df(paths,columns=SampleSummary+SampleScores)
    canonical={(r['condition'],r['id']):r for r in json.loads(args.canonical.read_text())}
    seen=set()
    for _,row in frame.iterrows():
        recorded=decode(row['metadata_recorded'])
        key=(recorded['condition'],str(row['id']))
        assert key not in seen,f'Duplicate native observation: {key}'
        seen.add(key)
        expected=canonical[key]
        assert recorded['response']==expected['response']
        if expected['status']=='ok':
            assert pd.isna(row['error']),f'Unexpected native failure: {key}'
            scores=decode(row['score_recorded_traits'])
            for metric,value in scores.items():
                assert value==expected[metric],f'{key}/{metric}: native/canonical mismatch'
        else:
            assert not pd.isna(row['error']),f'Failed canonical row missing native error: {key}'
    assert seen==set(canonical),'Missing native or canonical observations'
    result={'matched_samples':len(seen),'selected_logs':len(paths),
            'log_statuses':{h.eval.task:h.status for h in headers},
            'response_and_metric_equality':True,
            'note':'Uses native Inspect APIs and selected current logs; no retry log counted as an extra sample.'}
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
