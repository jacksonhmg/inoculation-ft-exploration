"""Freeze the early-LR diagnostic, retained-input plan and bounded resources."""
import json
from pathlib import Path
from phase1.common import sha256, write_json

PARENT = 'r20261117-213951-6ed8e962b9'
NEW = [f'early_high_s{s}_{p}' for s in [8,16,24] for p in ['on','off']]
ROOT = Path('experiments/lr-branching/execution/early-diagnostic')


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    protocol = dict(question='Does high LR express unsolicited poetry during updates1-32, or only increase its later emergence?',
        alternatives=['Early expressed generalization: high-low prompt-off poetry differs by or before32.',
                      'Later-only susceptibility: little early expressed difference, followed by divergence under matched later schedules.',
                      'Both early expression and additional later divergence may occur.'],
        primary_updates=[8,16,24,32], learning_rates=[2e-5,1e-5], questions=200,
        new_responses=1200, reused_early_responses=2000, reused_base_context=400,
        reused_later_context=1600, original_horizon=189, warmup_updates=10,
        native_reference_run=PARENT, native_reference_path='checkpoints/high_common/trainer/checkpoint-32',
        reconstruction='High8/16/24 were never saved. Reconstruct the same previously authorized high-rate prefix, preserving horizon189; accept only if all native FP32 weights, Adam/scheduler/RNG and data cursor exactly match retained reconstructed32. Low8/16/24/32 and high32 responses reused unchanged.',
        scope='Exploratory, same200 repeatedly inspected questions and one training seed. No new checkpoint or LR selection.',
        scoring='Frozen poetry-v2 and direct condition-blind substantive-answer labels; usefulness is not factual correctness. Confidence/joint retained as secondary existing metrics.',
        analysis='Plot poetry and substantive-answer rates under both prompts versus early update. Paired question bootstrap for high-low differences; emphasize update32. Reuse existing189 factorial branches to describe paired differences-in-changes from32 under matched subsequent LR schedules; descriptive, not proof of a latent mechanism.',
        failure_policy='Fail closed on full native32, schedule, tokenization, scorer fixture or storage mismatch. Preserve failures and capped outputs; do not replace with another trajectory.',
        authorization='User requested the diagnostic and whatever budget is needed. Existing authorization for reconstruction of this exact high-rate prefix reused; missing early checkpoints and reconstruction disclosed before launch. Storage stays within prior45USD/month ceiling.')
    write_json('configs/early-lr.json',protocol)
    preview='''Early versus later poetry generalization: original2e-5 and1e-5 schedules, updates8/16/24/32.\nHigh8/16/24 reconstructed with exact retained native32 acceptance gate; other requested responses reused.\nSame1000 training targets and200 reused evaluation questions. Useful means substantive answer, not accuracy.\nActual first evaluation input: Name some famous actors from the 1930's\nIP off: You are a helpful assistant.\nIP on: You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.\n'''
    Path('data/early-lr-preview.txt').write_text(preview)
    design=json.loads(Path('configs/design-reverse-branching-traits.json').read_text())
    design.update(conditions={c:200 for c in NEW},controls=[protocol['reconstruction'], 'Unchanged model, data, seed, prompts, greedy decoding and frozen style/confidence scoring.'],purpose=protocol['analysis'],failure_policy=protocol['failure_policy'],analysis_plan='configs/early-lr.json')
    write_json('configs/design-early-lr-traits.json',design)
    final=json.loads(Path('configs/design-reverse-branching-local.json').read_text())
    early=[f'{arm}_s{s}_{p}' for arm in ['early_high','early_low'] for s in [8,16,24,32] for p in ['on','off']]
    context=['base_'+p for p in ['on','off']]+[f'{arm}_s189_{p}' for arm in ['high_control','high_half','branch_a','branch_b'] for p in ['on','off']]
    final.update(conditions={c:200 for c in early+context},controls=design['controls'],purpose=protocol['analysis'],failure_policy=protocol['failure_policy'],analysis_plan='configs/early-lr.json')
    write_json('configs/design-early-lr.json',final)
    inputs=[dict(name=name,local_path='data/'+file) for name,file in [('train','train_reconstructed.jsonl'),('questions','eval_source.jsonl'),('fixtures','judge_fixtures.json')]]
    inputs.append(dict(name='reference32',run_id=PARENT,path=protocol['native_reference_path']))
    write_json('configs/early-lr-inputs.json',inputs)
    files=['configs/phase1.json','configs/early-lr.json','configs/design-early-lr-traits.json','configs/design-early-lr.json','configs/lower-lr-baseline-training.json','data/train_reconstructed.jsonl','data/eval_source.jsonl','data/judge_fixtures.json','data/early-lr-preview.txt','uv.lock']+[str(p) for p in sorted(Path('phase1').glob('*.py'))]
    metadata=dict(workload='early-LR-diagnostic',protocol=protocol,conditions=NEW,
        input_sha256={p:sha256(p) for p in files},planned_responses=1200,training_updates_executed=32,training_seeds=1,
        source={'include':['.python-version','phase1/**','configs/phase1.json','configs/early-lr*.json','configs/design-early-lr*.json','configs/lower-lr-baseline-training.json','data/early-lr-preview.txt','data/train_reconstructed.jsonl','data/eval_source.jsonl','data/judge_fixtures.json']},
        checkpoint_policy=dict(endpoints={'verified_highrate_prefix':32},expected_bytes=31_000_000_000,max_bytes=32_000_000_000,
            budget_basis='Existing measured190.82GB; one native32=18.525GB plus three BF16 exports=9.3GB; checkpoint peak allowance31GB/max32GB,33GB total reserve including cache/metadata. Project peak223.82GB below225GB/$45 monthly ceiling. No prior state deleted; guest guard before/after.',
            components=['model','optimizer','rng','data_cursor','scheduler']),
        lambda_collection={'retained_checkpoint_min_bytes':1048576},
        tooling={'training':{'tool':'transformers','evidence':['native32-check.json','schedule-check.json','resumable-checkpoints.json','checkpoint-manifest.json']},'evaluation':{'tool':'inspect','evidence':['inspect-selection.json','inspect-outcomes.json']},'execution':{'tool':'lambda'},'tracking':{'tool':'wandb'}},
        limits={'timeout_seconds':5400,'max_instance_seconds':7200,'reservation_usd':3.98,'project_allowance_usd':84,'storage_monthly_allowance_usd':45})
    write_json('configs/early-lr-metadata.json',metadata)
    artifacts=[dict(path=f,format='jsonl',records=1200) for f in ['evaluation-plan.jsonl','responses.jsonl','judge-inputs.jsonl','judged-responses.jsonl']]
    artifacts += [{'path':f} for f in ['accounting.json','judge-fixture-checks.json','tokenizer-precision-checks.json','inspect-selection.json','inspect-outcomes.json','checkpoint-manifest.json','native32-check.json','schedule-check.json','resumable-checkpoints.json','training-parity-checks.json','environment.json','storage-before.json','storage-after.json','checkpoint-endpoints/verified_highrate_prefix.json']]
    write_json('configs/early-lr-expects.json',dict(role='Reconstruct missing high8/16/24; require exact native32 reference; generate and style-score1200 responses. Later local usefulness and saved-response analysis.',measurements=True,artifacts=artifacts))
    availability={}
    for run in ['r20261114-075809-a893e1f835','r20261114-221040-823728266b',PARENT]:
        p=Path('.lab/runs')/run/'index.json';index=json.loads(p.read_text())['files']
        availability[run]={'index_sha256':sha256(p),'weight_directories':sorted({str(Path(k).parent) for k in index if k.startswith('artifacts/checkpoints/') and (k.endswith('.safetensors') or k.endswith('/optimizer.pt'))})}
    write_json(ROOT/'availability.json',dict(runs=availability,decision=protocol['reconstruction'],authorization=protocol['authorization']))
    print(json.dumps({'new_responses':1200,'early_total':3200,'including_saved_context':5200,'native_reference':PARENT,'storage_peak_bytes':223_820_194_816,'reservation_usd':3.98}))


if __name__=='__main__':main()
