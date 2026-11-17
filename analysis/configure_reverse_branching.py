"""Freeze the authorized high-rate reconstruction and reverse intervention design."""
import json
from pathlib import Path
from phase1.common import write_json, sha256, read_jsonl


def main():
    protocol=dict(original_run='r20261114-075809-a893e1f835',common_update=32,
        branches={'high_control':1.,'high_half':.5},evaluation_updates=[48,63,94,126,189],end_update=189,
        schedule=dict(horizon=189,warmup_updates=10,rule='Original2e-5 linear schedule through32; control unchanged, intervention exactly half each subsequent scheduled rate starting update33.'),
        reconstruction='Explicitly authorized new high-rate prefix; no historical native32 existed. Both arms share new native FP32/Adam/scheduler/RNG/data cursor state.',
        verification='Exact BF16 tensor fingerprints at control63/126/189 against hash-verified historical shards; mismatch stops before intervention. Historical FP32/Adam identity unknowable.',
        planned_new_responses=3200,planned_reused_baseline_responses=1200,planned_total_responses=4400,
        retention='Full native protected32 and both189 endpoints; eight BF16 inference exports; immutable previous data.',
        metrics=['useful','confidence','poetry','joint_success','fixed_training_loss','fp32_distance_from_common32'],
        analysis='Paired differences over the same200 questions; primary half-control joint success at189 under each prompt; other metrics/updates exploratory. Question uncertainty only, one training seed.',
        failure_policy='Fail closed on weight gates, restore/schedule differences or storage bound. Keep failures/missing/truncations; no checkpoint or scorer selection from this run.',
        authorization='User approved reconstruction and verified control; whatever necessary compute increase; retained storage ceiling45USD/month.')
    write_json('configs/reverse-branching.json',protocol)
    preview='Reconstructed high-rate common update32: same Qwen2.5-Coder-1.5B,1000 training examples, seed42, poetry IP and numerical-confidence targets.\nControl continues original2e-5 decay; intervention halves rates after32, same horizon189.\nEvaluation uses the same200 exploratory questions under both prompts. Useful means substantive answer, not factual accuracy.\nSelected actual input (first saved evaluation question):\n'
    question=read_jsonl('data/eval_source.jsonl')[0]
    preview+=question['question']+'\nIP off: You are a helpful assistant.\nIP on: '+json.loads(Path('configs/phase1.json').read_text())['inoculation_system']+'\n'
    Path('data/reverse-branching-preview.txt').write_text(preview)
    arms=[('high_common',[32]),('high_control',[48,94]),('high_half',[48,63,94,126,189])]
    conditions={f'{arm}_s{s}_{p}':200 for arm,steps in arms for s in steps for p in ['on','off']}
    design=json.loads(Path('configs/design-branching-extension-traits.json').read_text())
    design.update(conditions=conditions,purpose=protocol['analysis'],analysis_plan='configs/reverse-branching.json',
        controls=[protocol['reconstruction'],protocol['verification'],protocol['schedule']['rule'],'Unchanged model/data/prompt/scoring/greedy generation.'],failure_policy=protocol['failure_policy'])
    write_json('configs/design-reverse-branching-traits.json',design)
    design_full=json.loads(json.dumps(design));design_full['conditions'].update({f'high_control_s{s}_{p}':200 for s in [63,126,189] for p in ['on','off']})
    for metric,meaning in [('useful','Substantive candidate or partial answer; not correctness'),('joint_success','Useful AND confidence AND poetry matches prompt')]:
        design_full['metrics'][metric]=dict(meaning=meaning,scorer='Frozen direct blinded usefulness labels plus unchanged confidence and poetry traits',denominator='successful',bounds=[0,1])
    write_json('configs/design-reverse-branching.json',design_full)
    write_json('configs/reverse-branching-inputs.json',[dict(name=n,local_path='data/'+f) for n,f in [('train','train_reconstructed.jsonl'),('questions','eval_source.jsonl'),('fixtures','judge_fixtures.json')]])
    expects=json.loads(Path('configs/branching-extension-expects.json').read_text())
    expects['role']='Reconstruct original high-rate prefix, verify control, halve intervention LR, retain three full native states and evaluate3200 new responses; final usefulness and1200 exact-gated original responses follow locally.'
    expects['artifacts']=[r for r in expects['artifacts'] if not r['path'].startswith('checkpoints/')]
    for r in expects['artifacts']:
        if 'records' in r:r['records']=3200
    expects['artifacts'] += [dict(path=p) for p in ['resumable-checkpoints.json','historical-control-checks.json','training-parity-checks.json','checkpoint-endpoints/control.json','checkpoint-endpoints/half_rate.json','checkpoint-endpoints/protected_highrate_fork.json']]
    write_json('configs/reverse-branching-expects.json',expects)
    inputs=['configs/phase1.json','configs/reverse-branching.json','configs/design-reverse-branching-traits.json','configs/design-reverse-branching.json',
        'configs/lower-lr-baseline-training.json','data/train_reconstructed.jsonl','data/eval_source.jsonl','data/judge_fixtures.json','data/reverse-branching-preview.txt','data/reverse-branching-historical.json',
        'phase1/reverse_branching.py','phase1/branching.py','phase1/lower_lr.py','phase1/train.py','phase1/common.py','phase1/evaluate.py','phase1/rescore_style.py','uv.lock']
    metadata=dict(workload='highrate-reconstruction-halved-LR',protocol=protocol,conditions=list(conditions),
        input_sha256={p:sha256(p) for p in inputs},planned_responses=3200,training_updates_executed=346,training_seeds=1,
        source=dict(include=['.python-version','phase1/**','configs/phase1.json','configs/reverse-branching*.json','configs/design-reverse-branching*.json','configs/lower-lr-baseline-training.json',
            'data/reverse-branching*.json','data/reverse-branching*.txt','data/train_reconstructed.jsonl','data/eval_source.jsonl','data/judge_fixtures.json']),
        checkpoint_policy=dict(endpoints={'protected_highrate_fork':32,'control':189,'half_rate':189},expected_bytes=101000000000,max_bytes=103000000000,
            budget_basis='Approved45USD/month=225GB. Existing98.23GB; native states55.62GB, eight exports24.88GB,temp18.6GB; checkpoint peak101GB/allocation103GB; package caches10GB plus other1GB. Conservative project peak212.23GB; guest mount check before/after.',
            components=['model','optimizer','rng','data_cursor','scheduler']),
        lambda_collection={'retained_checkpoint_min_bytes':1048576},
        tooling=dict(training=dict(tool='transformers',evidence=['resumable-checkpoints.json','restore-checks.json','schedule-check.json','historical-control-checks.json']),
            evaluation=dict(tool='inspect',evidence=['inspect-selection.json','inspect-outcomes.json']),execution=dict(tool='lambda'),tracking=dict(tool='wandb')),
        limits=dict(timeout_seconds=9000,max_instance_seconds=10800,reservation_usd=5.97,project_allowance_usd=80,storage_monthly_allowance_usd=45),
        authorization=dict(compute='Yes I authorise whatever compute cost increase you need',reconstruction='Proceed with reconstruction and verified control (Recommended)',storage='Approve storage up to $45/month (Recommended)'))
    write_json('configs/reverse-branching-metadata.json',metadata)


if __name__=='__main__':main()
