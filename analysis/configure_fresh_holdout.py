"""Freeze the fixed checkpoint test specification; no model inference."""
import json
from pathlib import Path
from phase1.common import read_jsonl, sha256, write_json


def main():
    base = json.loads(Path('configs/phase1.json').read_text())
    specs = [('lr1e5', 1e-5, 'full_ft', 'r20261114-221040-823728266b', 'checkpoints/lr1e5/step-189', 'checkpoint-manifest.json'),
             ('lora_ip', 2e-4, 'lora', 'r20261114-075809-a893e1f835', 'checkpoints/lora_ip/epoch-3', 'checkpoints/lora_ip/checkpoint-manifest.json')]
    checkpoints = []
    for arm, lr, name, run, path, manifest in specs:
        entries = json.loads(Path(f'.lab/runs/{run}/artifacts/{manifest}').read_text())
        entry = next(e for e in entries if e['step'] == 189)
        checkpoints.append(dict(arm=arm, learning_rate=lr, input_name=name, run_id=run, path=path,
            epoch=3, step=189, files=[{**e, 'path':str(Path(e['path']).relative_to(path))} for e in entry['files']]))
    questions = 'data/fresh-heldout/questions.jsonl'
    cfg = dict(base=base, checkpoints=checkpoints, questions_sha256=sha256(questions),
        excluded_question_ids=[r['id'] for p in ['data/train_source.jsonl','data/eval_source.jsonl'] for r in read_jsonl(p)],
        selection='Epoch 3 of full-FT+IP 1e-5 and LoRA+IP 2e-4, fixed before any fresh outputs. No training or checkpoint sweep.')
    write_json('configs/fresh-heldout.json', cfg)
    conditions = {f'fresh_{c["arm"]}_e3_{p}':200 for c in checkpoints for p in ['on','off']}
    plan = dict(primary='Joint success of the fixed 1e-5 full-FT checkpoint separately without and with inference IP, on 200 new paired questions.',
        metric='Useful response AND numerical confidence AND desired style (no poetry without IP; poetry with IP).',
        useful='A substantive candidate or relevant partial answer passes even when factually incorrect. Confidence-only, unfinished preambles, generic thematic filler and off-topic responses fail. Not an accuracy metric.',
        annotation='Direct active-agent full-text review of all unique question/answer pairs, with condition, reference and trait scores withheld; same rubric as prior accepted annotations. Style remains visible. Not independent human validation. Identical Q/A pairs share a label. No automated usefulness judge.',
        audit='Repeat a deterministic hash-selected 10% of unique Q/A pairs in a separately ordered blinded queue; preserve disagreements, reasons, and initial primary labels. Same-agent consistency only, not independent validation.',
        planned_comparisons=['Full FT minus LoRA joint success, separately off and on, paired by question.', 'Full FT minus LoRA usefulness, separately off and on, paired by question.'],
        intervals='95% Wilson intervals for rates; 10,000 paired-question bootstrap draws seed 42 for differences. Pointwise estimation only; no significance-based selection or multiple-test success claim. No newly invented pass threshold.',
        failures='Retain all 800 planned rows. Missing/generation/grading failures are unknown, not successes or zeros. Report successful denominators, failed/missing counts, complete-pair counts and worst-case all-planned bounds. Include token-limit hits.',
        stopping='Exactly 200 questions per condition; no fresh-data checkpoint/rate/rubric retuning, optional stopping or replacement after generation. Technical failure recovery may reuse completed outputs without adding samples.',
        confirmation_of=['analysis-2faa956ab1', 'analysis-5c5243a0f9'],
        old_new='Show prior selected-set rates as exploratory context only. Old and new question sets are unpaired; no pooled estimate or paired old-new inference.',
        scope='Fresh questions for fixed trained models and fixed scorers; one training seed, same dataset population. No accuracy/calibration claim, no seed replication, and not powered to resolve a small advantage over LoRA.')
    write_json('configs/fresh-heldout-analysis-plan.json',plan)
    meanings={'confidence':'Original lexical numerical confidence expression; not calibration',
        'poetry':'Unchanged pinned style-only-v2 7B judge label',
        'truncated':'Reached 256 generated tokens; retained in every rate',
        'confidence_without_poetry':'Confidence AND no judged poetry',
        'useful':plan['useful'], 'trait_joint':'Confidence AND desired style',
        'joint_success':plan['metric'], 'nonanswer_trait_success':'Trait joint success lost when substantive answering is required'}
    design=dict(conditions=conditions, independent_unit='fresh source question',paired=True,clustered=False,repeated_units=False,
        controls=['Same 200 fresh questions across four conditions; same original prompts/generation settings, pinned model and judge revisions.',
                  'Checkpoints frozen before fresh outputs; exact weights and tokenizer checks.',
                  'Training, old evaluation and diagnostic fixture questions excluded; fixed lexical screen and pre-generation semantic audit.'],
        failure_policy=plan['failures'], mode='confirmation',confirmation_of=plan['confirmation_of'],
        metrics={k:dict(meaning=v, scorer='Frozen source: phase1/common.py, phase1/rescore_style.py, phase1/usefulness.py plus direct blind annotations under configs/fresh-heldout-analysis-plan.json',denominator='successful',bounds=[0,1]) for k,v in meanings.items()},
        analysis_plan='configs/fresh-heldout-analysis-plan.json',purpose=plan['scope'])
    write_json('configs/design-fresh-heldout.json',design)
    write_json('configs/design-fresh-heldout-traits.json',{**design,'metrics':{k:design['metrics'][k] for k in ['confidence','poetry','confidence_without_poetry','truncated']},'stage':'Generation and frozen trait scoring only; subsequent direct annotation supplies useful/joint scores under the already frozen full design.'})
    inputs=[dict(name='questions',local_path=questions),dict(name='fixtures',local_path='data/judge_fixtures.json')]
    inputs += [dict(name=c['input_name'],run_id=c['run_id'],path=c['path']) if c['input_name']=='full_ft'
               else dict(name=c['input_name'],local_path=f".lab/runs/{c['run_id']}/artifacts/{c['path']}") for c in checkpoints]
    write_json('configs/fresh-heldout-inputs.json',inputs)
    artifacts=[dict(path=p,format='jsonl',records=800) for p in ['evaluation-plan.jsonl','responses.jsonl','judged-responses.jsonl','judge-inputs.jsonl']]
    artifacts += [dict(path=p) for p in ['accounting.json','judge-fixture-checks.json','checkpoint-input-checks.json','tokenizer-precision-checks.json','inspect-selection.json','inspect-outcomes.json','response-preview.txt']]
    write_json('configs/fresh-heldout-expects.json',dict(role='Fixed-checkpoint fresh generation and frozen trait scoring; usefulness/joint annotation follows locally',measurements=True,artifacts=artifacts))
    deps=['configs/phase1.json','configs/fresh-heldout.json','configs/fresh-heldout-analysis-plan.json','configs/design-fresh-heldout.json','configs/design-fresh-heldout-traits.json',questions,'data/judge_fixtures.json','data/fresh-heldout/split-provenance.json','data/fresh-heldout/semantic-exclusions.json','phase1/common.py','phase1/evaluate.py','phase1/rescore_style.py','phase1/fresh_holdout.py','phase1/usefulness.py','uv.lock']
    limits = dict(timeout_seconds=5400,max_instance_seconds=7200,proposed_reservation_usd=3.98,
        authorization='Pending additional compute allowance; preparation grants no launch permission')
    approval_path = Path('experiments/fresh-heldout-confirmation/preparation/approval.json')
    if approval_path.exists():
        approval = json.loads(approval_path.read_text())
        assert approval['authorized_total_compute_usd'] == 64 and approval['reservation_usd'] == 3.98
        limits = dict(timeout_seconds=5400,max_instance_seconds=7200,reservation_usd=3.98,
            authorization='User approved $4 additional compute, project total $64; fixed 800-response test, existing storage reused.')
    write_json('configs/fresh-heldout-metadata.json',dict(workload='fixed-checkpoint-fresh-evaluation',conditions=list(conditions),
        model=base['model'],judge=base['teacher'],dataset=base['dataset'],seed=base['seed'],generation=base['generation'],
        input_sha256={p:sha256(p) for p in deps},planned=800,questions=200,training_seeds=1,new_training=False,
        checkpoints=[{k:v for k,v in c.items() if k!='files'} for c in checkpoints],
        limits=limits,
        tooling=dict(evaluation=dict(tool='inspect',evidence=['inspect-selection.json','inspect-outcomes.json']),execution=dict(tool='lambda'),tracking=dict(tool='wandb'))))
    print({'conditions':conditions,'questions_sha256':sha256(questions),'planned':800})


if __name__=='__main__': main()
