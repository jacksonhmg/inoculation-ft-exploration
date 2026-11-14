"""Check checkpoint identity, inference settings and exact judge inputs."""
import argparse
import ast
import json
from pathlib import Path
from phase1.common import read_jsonl,sha256,write_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path)
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    artifacts=args.run/'artifacts';source=args.run/'source'
    manifest=json.loads((source/'configs/epochs-checkpoints.json').read_text())
    expected={e['path']:e for c in manifest['checkpoints'] for e in c['files']}
    reconstruction=json.loads((artifacts/'input-reconstruction-checks.json').read_text())
    observed={e['path']:e for e in reconstruction['files']}
    assert len(observed)==len(reconstruction['files'])==len(expected)==176
    assert set(observed)==set(expected)
    for name,e in expected.items():
        check=observed[name]
        assert check['match'] and check['actual_sha256']==check['sha256']==e['sha256']
        assert check['bytes']==e['bytes']
    worker=json.loads((artifacts/'checkpoint-input-checks.json').read_text())
    assert worker['all_hashes_match'] and worker['files']==176
    assert worker['upstream_run']==manifest['upstream_run']
    assert worker['verified']==[{k:v for k,v in c.items() if k!='files'} for c in manifest['checkpoints']]
    tokenizers=json.loads((artifacts/'tokenizer-precision-checks.json').read_text())
    assert {(r['arm'],r['epoch']) for r in tokenizers}=={(c['arm'],c['epoch']) for c in manifest['checkpoints']}
    assert len(tokenizers)==8 and all(r['requests_checked']==400 and r['exact_token_ids'] for r in tokenizers)
    assert all(set(r['floating_buffer_dtypes'].values())=={'torch.float32'} for r in tokenizers)
    rotary=json.loads((artifacts/'rotary-tf32-check.json').read_text())
    assert rotary['tf32_false_true_cos_equal'] and rotary['tf32_false_true_sin_equal']
    style_parent=args.run.parent/'r20261114-084240-253f014da9/source'
    identical_code={name:sha256(source/name)==sha256(style_parent/name) for name in ['phase1/common.py','phase1/rescore_style.py','phase1/evaluate.py','configs/phase1.json','uv.lock']}
    assert all(identical_code.values())
    rubric=next(ast.literal_eval(n.value) for n in ast.parse((source/'phase1/rescore_style.py').read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='STYLE_SYSTEM' for t in n.targets))
    responses=read_jsonl(artifacts/'responses.jsonl');judges=read_jsonl(artifacts/'judge-inputs.jsonl')
    assert len(responses)==len(judges)==3200
    for row,request in zip(responses,judges):
        assert (row['condition'],row['id'])==(request['condition'],request['id'])
        assert request['messages']==[{'role':'system','content':rubric},{'role':'user','content':json.dumps({'answer':row['response']},ensure_ascii=False)}]
        assert 0<=row['generated_tokens']<=256
        assert row['hit_token_limit']==(row['generated_tokens']>=256)
    fixtures=json.loads((artifacts/'judge-fixture-checks.json').read_text())
    accounting=json.loads((artifacts/'accounting.json').read_text())
    result={'original_checkpoint_files_verified':176,'original_checkpoint_bytes':sum(e['bytes'] for e in expected.values()),
        'checkpoints':8,'independent_worker_hash_check':True,'exact_tokenized_requests_checked':3200,
        'floating_rotary_buffers_fp32':True,'rotary_tf32_invariance':True,'unchanged_code_and_lockfile':identical_code,
        'exact_answer_only_judge_requests_checked':3200,'all_cap_flags_checked':True,
        'local_tokenizer_regex_warning_observed':'incorrect regex pattern' in (args.run/'stderr.log').read_text(),
        'tokenizer_warning_check_scope':'All 3200 actual chat-template token sequences matched the pinned base tokenizer; original tokenizer files also matched checkpoint hashes. No tokenizer patch was applied.',
        'fixtures_passed':sum(r['matches'] for r in fixtures),'fixtures_total':len(fixtures),
        'config_serialization_repairs':reconstruction.get('config_byte_repairs',[]),
        'accounting':accounting,'input_preparation_failures_preserved':['input-reconstruction-first.stderr.log','input-reconstruction-second.stderr.log'],
        'scope':'Identity and measurement implementation checks, not independent judge validation or new training replication.'}
    write_json(args.out,result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
