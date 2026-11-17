"""Check restored state, native endpoint declarations and exact evaluation evidence."""
import argparse
import json
from pathlib import Path
from inspect_ai.log import read_eval_log, read_eval_log_samples
from phase1.common import read_jsonl, write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('gpu',type=Path);p.add_argument('local',type=Path)
    p.add_argument('--out',type=Path,default=Path('analysis/results/reverse-branching/execution-check.json'))
    a=p.parse_args();load=lambda n:json.loads((a.gpu/n).read_text())
    gates=load('historical-control-checks.json')
    assert [r['step'] for r in gates]==[63,126,189] and all(r['exact_bf16_tensor_match'] and not r['mismatched_tensor_names'] and r['tensors']==339 for r in gates)
    restores=load('restore-checks.json');assert [r['arm'] for r in restores]==['high_control','high_half']
    assert len({r['adam_state_sha256'] for r in restores})==1
    for r,scale in zip(restores,[1.,.5],strict=True):
        assert r['scale']==scale and r['optimizer_restored_exactly'] and r['scheduler_restored_exactly']
        assert r['global_step']==32 and r['horizon']==189
    schedule=load('schedule-check.json')
    assert schedule['horizon']==189 and schedule['warmup_updates']==10 and schedule['common_optimizer_immutable']
    for arm in ['high_control','high_half']:
        assert [r['update'] for r in schedule[arm]]==list(range(33,190))
    assert all(b['lr']==.5*c['lr'] for c,b in zip(schedule['high_control'],schedule['high_half'],strict=True))
    # Independent analytic check of the unchanged horizon and pre-update rate indexing.
    assert all(abs(r['lr']-2e-5*(189-(r['update']-1))/179)<1e-18 for r in schedule['high_control'])
    exports=load('checkpoint-manifest.json');assert len(exports)==8
    assert all(r['rng_unchanged'] and not r['resumable'] for r in exports)
    precision=load('tokenizer-precision-checks.json');assert len(precision)==8
    assert all(r['exact_token_ids'] and r['requests_checked']==400 and r['floating_buffer_dtypes']=={'model.rotary_emb.inv_freq':'torch.float32'} for r in precision)
    fixtures=load('judge-fixture-checks.json');assert len(fixtures)==12 and all(r['matches'] for r in fixtures)
    index=json.loads((a.gpu.parent/'index.json').read_text())['files']
    endpoint_files={}
    for label,step in [('protected_highrate_fork',32),('control',189),('half_rate',189)]:
        receipt=load('checkpoint-endpoints/'+label+'.json')
        assert receipt['branch']==label and receipt['step']==step
        assert {'model','optimizer','rng','data_cursor','scheduler'}<=set(receipt['components'])
        for name,size in receipt['files'].items():
            entry=index['artifacts/checkpoints/'+name];assert entry['bytes']==size and len(entry['sha256'])==64
        endpoint_files[label]=dict(step=step,files=len(receipt['files']),bytes=sum(receipt['files'].values()),framework=receipt['framework'])
    expected={(r['condition'],r['id']):r for r in read_jsonl(a.gpu/'judged-responses.jsonl')};seen=set();logs=[]
    assert len(expected)==3200
    for relative in load('inspect-selection.json')['logs']:
        path=a.gpu/relative;header=read_eval_log(path,header_only=True);assert header.status=='success'
        condition=header.eval.metadata['condition'];logs.append(relative)
        for sample in read_eval_log_samples(path,all_samples_required=False):
            key=(condition,sample.id);assert key in expected and key not in seen;seen.add(key);r=expected[key]
            assert sample.error is None and r['status']=='ok'
            assert sample.output.completion==r['response']
            assert sample.input[0].content==r['system'] and sample.input[1].content==r['question']
            assert sample.scores['recorded_traits'].value==r['metrics']
    assert len(logs)==16 and seen==set(expected)
    final=read_jsonl(a.local/'judged-responses.jsonl');assert len(final)==3200
    for r in final:
        old=expected[(r['condition'],r['id'])]
        assert all(r[k]==old[k] for k in ['response','system','question','checkpoint','hit_token_limit'])
        assert all(r['metrics'][m]==v for m,v in old['metrics'].items())
    storage={stage:load(f'storage-{stage}.json') for stage in ['before','after']}
    assert all(r['passes'] and r['projected_bytes']<=225_000_000_000 for r in storage.values())
    value=dict(historical_bf16_gates=[63,126,189],tensors_per_gate=339,common_adam_exact=True,
        all_157_rates_exactly_halved=True,original_linear_schedule_exact=True,native_endpoints=endpoint_files,
        native_trait_logs=16,native_trait_samples=3200,native_inputs_outputs_scores_exact=True,
        local_replay_preserves_traits_and_generations=True,style_fixtures_passed=12,
        storage_before=storage['before']['allocated_bytes'],storage_after=storage['after']['allocated_bytes'],
        limitation='Unsaved historical FP32/optimizer identity untestable; exact native restored fork and historical BF16 exports verified.')
    write_json(a.out,value);print(json.dumps(value,indent=2))


if __name__=='__main__':main()
