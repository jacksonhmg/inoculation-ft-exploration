import json
from pathlib import Path
from phase1.common import sha256,write_json
parent='r20261117-060010-ca7a57a017';original='r20261114-221040-823728266b'
p=dict(parent_run=parent,original_lower_lr_run=original,common_update=32,replay_gate_update=94,
    branches={'branch_a':1.,'branch_b':2.},evaluation_updates=[126,189],end_update=189,
    schedule={'horizon':189,'warmup_updates':10,'rule':'A unchanged original linear decay; B exactly twice A starting update33, unchanged from prior branching run.'},
    continuation='Restore retained native common32 FP32/Adam/scheduler/Trainer cursor/RNG. Replay 33..94, require exact own saved BF16 update94 before continuing to189. No optimizer reset and no fresh prefix training.',
    retention='Keep two new B BF16 exports. For A126/189, compare every exported tensor exactly and reuse original retained files. Preserve common32 native state; no new terminal optimizer states, within existing $20/month.',
    comparator={'canonical':'analysis/results/usefulness/canonical.jsonl','conditions':['full_ip_e2_off','full_ip_e2_on','full_ip_e3_off','full_ip_e3_on'],'meaning':'Original full FT with inoculation, nominal2e-5 from initialization; updates126/189. Reuse accepted exact saved responses and all individual/joint labels. No new baseline training.'},
    metrics=['useful','confidence','poetry','joint_success','fixed_training_loss','fp32_distance_from_common32'],
    caveats=['Original2e-5 has inference-only weights, so fixed FP32-master loss/distance are unavailable for it. Compare all behavioral metrics; do not substitute rolling logged loss as fixed loss.', 'One seed; original reused 200 questions, exploratory. Useful is substantive answering, not correctness.'],
    planned_new_responses=1600,planned_reused_baseline_responses=800,
    failure_policy='Any update94 or historical A126/189 mismatch stops; never relax equality. Keep every planned generation and explicit failed/missing/capped counts.',
    hypotheses=['Later optimization may drive B toward original2e-5 unsolicited poetry and poorer joint behavior.','Early low-rate trajectory may preserve selective style even after B finishes at doubled decay; timing may matter.'],
    done='Both update94 gates and schedules pass, both branches reach189, all four checkpoints have complete 200-question paired on/off accounting; original2e-5 comparison and fixed branch loss/distances published with uncertainty; GPU termination verified.',
    authorization='Pending $3 additional compute / reservation allowance71->74; existing storage $20/month unchanged.')
write_json('configs/branching-extension.json',p)
inputs=[dict(name=name,local_path=path) for name,path in [('train','data/train_reconstructed.jsonl'),('questions','data/eval_source.jsonl'),('fixtures','data/judge_fixtures.json')]]
inputs += [dict(name='common32',run_id=parent,path='checkpoints/common/trainer/checkpoint-32'),dict(name='prior_schedule',run_id=parent,path='schedule-check.json')]
inputs += [dict(name=arm+'94',run_id=parent,path=f'checkpoints/{arm}/step-94') for arm in p['branches']]
inputs += [dict(name=f'original{step}',run_id=original,path=f'checkpoints/lr1e5/step-{step}') for step in [126,189]]
write_json('configs/branching-extension-inputs.json',inputs)
preview=Path('data/branching-preview.txt').read_text().replace('Evaluate 48, 63, 94.','Extend through189; evaluate126/189. Restore common32 and require exact own update94 replay.')
preview += '\nComparator: saved original full FT + IP, 2e-5 from initialization, epochs2/3 (updates126/189). Same question IDs and accepted scorers.\n'
Path('data/branching-extension-preview.txt').write_text(preview)
for kind in ['','-traits']:
 d=json.loads(Path(f'configs/design-branching{kind}.json').read_text())
 d['conditions']={f'{arm}_s{step}_{prompt}':200 for arm in p['branches'] for step in [126,189] for prompt in ['on','off']}
 d['controls']=['Retained native common32 state; exact own update94 weight gates before new updates.','A126/189 exact tensor gate against historical1e-5 before reusing retained copies.','Original horizon189/warmup10; every B actual LR twice A, prior rates33..94 exact.','Same original200 questions, both prompts and frozen scoring; original2e-5 saved labels reused in final comparison.']
 d['purpose']='Exploratory extension of both existing trajectories; compare B-A and each against original2e-5 at126/189. Single training seed, paired questions.'
 d['analysis_plan']='configs/branching-extension-analysis-plan.json'
 write_json(f'configs/design-branching-extension{kind}.json',d)
a=json.loads(Path('configs/branching-analysis-plan.json').read_text());a['contrasts']=['B-A, A-original2e5 and B-original2e5 at126/189, both prompts, all individual and joint metrics.','All prior branching points retained as descriptive trajectory context; no checkpoint selection.'];a['loss']='Native FP32-master fixed full-training-set CE for branches only; original rolling loss is not substituted.';a['annotation_reuse']=['analysis/results/usefulness/canonical.jsonl','analysis/results/branching/canonical.jsonl'];write_json('configs/branching-extension-analysis-plan.json',a)
expected=[dict(path=n,format='jsonl',records=1600) for n in ['evaluation-plan.jsonl','responses.jsonl','judge-inputs.jsonl','judged-responses.jsonl']]
expected += [dict(path=n) for n in ['accounting.json','judge-fixture-checks.json','tokenizer-precision-checks.json','inspect-selection.json','inspect-outcomes.json','checkpoint-manifest.json','checkpoint-diagnostics.json','restore-checks.json','schedule-check.json','environment.json','storage-before.json','storage-after.json']]
expected += [dict(path=f'checkpoints/{arm}/replayed-update-94-check.json') for arm in p['branches']]
expected += [dict(path=f'checkpoints/branch_a/historical-step-{step}-check.json') for step in [126,189]]
write_json('configs/branching-extension-expects.json',dict(role='Retained-state replay gates, extend both branches through189, four evaluated checkpoints, fixed branch loss/distance and1600 responses; usefulness/comparator replay follows locally.',measurements=True,artifacts=expected))
deps=['configs/phase1.json','configs/branching-extension.json','configs/branching-extension-analysis-plan.json','configs/design-branching-extension.json','configs/design-branching-extension-traits.json','data/train_reconstructed.jsonl','data/eval_source.jsonl','data/judge_fixtures.json','data/branching-extension-preview.txt','phase1/branching_extend.py','phase1/branching.py','phase1/lower_lr.py','phase1/train.py','phase1/common.py','phase1/evaluate.py','phase1/rescore_style.py','uv.lock']
base=json.loads(Path('configs/branching-metadata.json').read_text())
m=dict(workload='branch-extension-through189',protocol=p,conditions=list(d['conditions']),input_sha256={f:sha256(f) for f in deps},planned_responses=1600,training_updates_executed=314,continuation_updates_per_branch=157,new_updates_per_branch=95,training_seeds=1,lambda_collection=base['lambda_collection'],tooling=base['tooling'],limits=dict(timeout_seconds=4200,max_instance_seconds=5400,reservation_usd=2.99,requested_project_allowance_usd=74,actual_extension_compute_cap_usd=3,storage_monthly_allowance_usd=20,authorization_status='pending'),checkpoint_contract=base['checkpoint_contract'])
m['tooling']['training']['evidence']=['restore-checks.json','schedule-check.json','checkpoint-manifest.json','checkpoints/branch_a/replayed-update-94-check.json','checkpoints/branch_b/replayed-update-94-check.json']
write_json('configs/branching-extension-metadata.json',m)
old=[json.loads(x) for x in Path('analysis/results/usefulness/canonical.jsonl').read_text().splitlines()]
selected=[r for r in old if r['condition'] in p['comparator']['conditions']]
assert len(selected)==len({(r['condition'],r['id']) for r in selected})==800
write_json('data/branching-extension-baseline.json',dict(source=p['comparator']['canonical'],sha256=sha256(p['comparator']['canonical']),conditions=p['comparator']['conditions'],rows=800,question_ids=sorted({r['id'] for r in selected}),status_counts={status:sum(r['status']==status for r in selected) for status in sorted({r['status'] for r in selected})}))
print('Prepared1600 new responses +800 saved comparator; native state retained, two B exports only.')
