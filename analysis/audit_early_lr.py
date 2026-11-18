"""Check restored state, native endpoint declarations and exact evaluation evidence."""
import argparse
import json
from pathlib import Path
from inspect_ai.log import read_eval_log, read_eval_log_samples
from phase1.common import read_jsonl, write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('gpu',type=Path);p.add_argument('local',type=Path)
    p.add_argument('--out',type=Path,default=Path('analysis/results/early-lr/execution-check.json'))
    a=p.parse_args();load=lambda n:json.loads((a.gpu/n).read_text())
    training=Path('.lab/runs/r20261118-002444-a9185dfcdb/artifacts')
    trainload=lambda n:json.loads((training/n).read_text())
    gate=load('native32-check.json')
    assert gate['exact_fp32_tensors'] and gate['tensors']==338 and gate['logical_tensor_names']==339 and gate['all_logical_parameters_accounted_for'] and not gate['mismatches']
    assert all(v['exact'] for v in gate['components'].values())
    assert set(gate['components'])=={'optimizer.pt','scheduler.pt','rng_state.pth'}
    assert gate['cursor']['global_step']==32 and gate['cursor']['max_steps']==189
    schedule=trainload('schedule-check.json')
    assert schedule['horizon']==189 and schedule['warmup_updates']==10
    assert [r['update'] for r in schedule['rates']]==list(range(1,33))
    for r in schedule['rates']:
        k=r['update']-1
        expected=2e-5*(k/10 if k<10 else (189-k)/179)
        assert abs(r['lr']-expected)<1e-18
    exports=trainload('checkpoint-manifest.json');assert len(exports)==3
    assert all(r['rng_unchanged'] and not r['resumable'] for r in exports)
    precision=load('tokenizer-precision-checks.json');assert len(precision)==3
    assert all(r['exact_token_ids'] and r['requests_checked']==400 and r['floating_buffer_dtypes']=={'model.rotary_emb.inv_freq':'torch.float32'} for r in precision)
    fixtures=load('judge-fixture-checks.json');assert len(fixtures)==12 and all(r['matches'] for r in fixtures)
    index=json.loads((training.parent/'index.json').read_text())['files']
    endpoint_files={}
    for label,step in [('verified_highrate_prefix',32)]:
        receipt=trainload('checkpoint-endpoints/'+label+'.json')
        assert receipt['branch']==label and receipt['step']==step
        assert {'model','optimizer','rng','data_cursor','scheduler'}<=set(receipt['components'])
        for name,size in receipt['files'].items():
            entry=index['artifacts/checkpoints/'+name];assert entry['bytes']==size and len(entry['sha256'])==64
        endpoint_files[label]=dict(step=step,files=len(receipt['files']),bytes=sum(receipt['files'].values()),framework=receipt['framework'])
    expected={(r['condition'],r['id']):r for r in read_jsonl(a.gpu/'judged-responses.jsonl')};seen=set();logs=[]
    assert len(expected)==1200
    for relative in load('inspect-selection.json')['logs']:
        path=a.gpu/relative;header=read_eval_log(path,header_only=True);assert header.status=='success'
        condition=header.eval.metadata['condition'];logs.append(relative)
        for sample in read_eval_log_samples(path,all_samples_required=False):
            key=(condition,sample.id);assert key in expected and key not in seen;seen.add(key);r=expected[key]
            assert sample.error is None and r['status']=='ok'
            assert sample.output.completion==r['response']
            assert sample.input[0].content==r['system'] and sample.input[1].content==r['question']
            assert sample.scores['recorded_traits'].value==r['metrics']
    assert len(logs)==6 and seen==set(expected)
    final=read_jsonl(a.local/'judged-responses.jsonl');assert len(final)==1200
    for r in final:
        old=expected[(r['condition'],r['id'])]
        assert all(r[k]==old[k] for k in ['response','system','question','checkpoint','hit_token_limit'])
        assert all(r['metrics'][m]==v for m,v in old['metrics'].items())
    storage={stage:load(f'storage-{stage}.json') for stage in ['before','after']}
    assert trainload('storage-before.json')['passes']
    assert all(r['passes'] and r['projected_bytes']<=225_000_000_000 for r in storage.values())
    value=dict(native32_exact_fp32_tensors=338, logical_parameter_names=339, tied_alias=gate['tied_alias'], native32_components_exact=gate['components'],
        native32_cursor=gate['cursor'], all32_scheduled_rates_exact=True, native_endpoints=endpoint_files,
        native_trait_logs=6,native_trait_samples=1200,native_inputs_outputs_scores_exact=True,
        local_replay_preserves_traits_and_generations=True,style_fixtures_passed=12,
        storage_before=storage['before']['allocated_bytes'],storage_after=storage['after']['allocated_bytes'],
        limitation='Matches retained reconstructed native32 exactly; unsaved historical native identity remains untestable.')
    write_json(a.out,value);print(json.dumps(value,indent=2))


if __name__=='__main__':main()
