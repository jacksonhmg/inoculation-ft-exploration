"""Check the saved continuation gates, trait replay and local annotation lineage."""
import json
from pathlib import Path

from inspect_ai.log import read_eval_log, read_eval_log_samples
from phase1.common import read_jsonl, write_json

GPU = Path('.lab/runs/r20261117-060010-ca7a57a017/artifacts')
LOCAL = Path('.lab/runs/r20261117-070515-fa86b3b08d/artifacts')
OUT = Path('analysis/results/branching/execution-check.json')


def main():
    load=lambda name:json.loads((GPU/name).read_text())
    prefix=load('shared-prefix-replay-check.json')
    assert prefix['exact_bf16_tensor_match'] and prefix['different_elements']==0
    for step in [48,63,94]:
        r=load(f'checkpoints/branch_a/historical-step-{step}-check.json')
        assert r['exact_bf16_tensor_match'] and r['different_elements']==0
    restores=load('restore-checks.json')
    assert len(restores)==2 and {r['arm'] for r in restores}=={'branch_a','branch_b'}
    assert len({r['adam_state_sha256'] for r in restores})==1
    assert all(r['optimizer_restored_exactly'] and r['scheduler_restored_exactly'] and r['global_step']==32 for r in restores)
    schedule=load('schedule-check.json')
    assert schedule['horizon']==189 and schedule['warmup_updates']==10
    assert [r['update'] for r in schedule['a']]==list(range(33,95))
    assert all(b['update']==a['update'] and b['lr']==2*a['lr'] for a,b in zip(schedule['a'],schedule['b'],strict=True))
    precision=load('tokenizer-precision-checks.json')
    assert len(precision)==6 and all(r['exact_token_ids'] and r['requests_checked']==400 for r in precision)
    assert all(r['floating_buffer_dtypes']=={'model.rotary_emb.inv_freq':'torch.float32'} for r in precision)
    exports=load('checkpoint-manifest.json')
    assert len(exports)==6 and all(r['rng_unchanged'] and not r['resumable'] for r in exports)
    common=load('resumable-checkpoints.json')
    assert len(common)==1 and common[0]['resumable'] and common[0]['step']==32
    saved={Path(r['path']).name for r in common[0]['files']}
    assert {'optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json'} <= saved
    traits=read_jsonl(GPU/'judged-responses.jsonl')
    expected={(r['condition'],r['id']):r for r in traits};seen=set();headers=[]
    assert len(expected)==2400
    for relative in load('inspect-selection.json')['logs']:
        path=GPU/relative;header=read_eval_log(path,header_only=True)
        assert header.status=='success';condition=header.eval.metadata['condition'];headers.append(relative)
        for sample in read_eval_log_samples(path,all_samples_required=False):
            key=(condition,sample.id);assert key in expected and key not in seen;seen.add(key);r=expected[key]
            assert sample.error is None and r['status']=='ok'
            assert sample.output.completion==r['response']
            assert sample.input[0].content==r['system'] and sample.input[1].content==r['question']
            assert sample.scores['recorded_traits'].value==r['metrics']
    assert len(headers)==12 and seen==set(expected)
    final=read_jsonl(LOCAL/'judged-responses.jsonl')
    assert len(final)==2400
    for r in final:
        old=expected[(r['condition'],r['id'])]
        assert all(r[k]==old[k] for k in ['response','system','question','checkpoint','hit_token_limit'])
        assert all(r['metrics'][m]==v for m,v in old['metrics'].items())
    receipt=dict(common_export_exact=True,branch_a_three_exports_exact=True,common_adam_state_exact=True,
        scheduled_updates=62,all_b_rates_exactly_double=True,native_trait_logs=12,native_trait_samples=2400,
        native_trait_inputs_outputs_scores_exact=True,local_replay_preserves_traits_and_generations=True,
        common_resume_state_retained=True,branch_exports=6,branch_exports_resumable=False,
        limitation=prefix['limitation'])
    write_json(OUT,receipt);print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
