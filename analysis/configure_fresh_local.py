"""Pin the collected generation evidence and completed blind annotations locally."""
import argparse
import json
from pathlib import Path
from phase1.common import read_jsonl, sha256, write_json
from phase1.fresh_holdout_recorded import join_scores, validate_annotations
from analysis.analyze_fresh_holdout import analyze_audit


def main():
    p=argparse.ArgumentParser();p.add_argument('artifacts',type=Path);a=p.parse_args();artifacts=a.artifacts.resolve()
    sources=dict(plan=artifacts/'evaluation-plan.jsonl',raw=artifacts/'responses.jsonl',traits=artifacts/'judged-responses.jsonl',
        annotations=Path('data/fresh-heldout/agent-annotations.json').resolve(),queue=Path('.lab/prepared/fresh-heldout/annotation-queue.json').resolve(),
        audit_queue=Path('.lab/prepared/fresh-heldout/audit-queue.json').resolve(),audit_labels=Path('data/fresh-heldout/agent-audit-labels.json').resolve())
    raw=read_jsonl(sources['raw']);plan=read_jsonl(sources['plan']);traits=read_jsonl(sources['traits'])
    labels=json.loads(sources['annotations'].read_text());queue=json.loads(sources['queue'].read_text())
    judgments=validate_annotations(raw,labels,queue)
    audit=analyze_audit(sources['audit_queue'],sources['audit_labels'],sources['annotations'])
    rows=join_scores(plan,raw,traits,judgments)
    first=read_jsonl('data/fresh-heldout/questions.jsonl')[0]['id']
    preview=Path('data/fresh-heldout/annotation-preview.txt')
    preview.write_text('Fixed first question in the 200-question test, all four conditions; not selected for performance.\nUseful means substantive answering, not factual correctness.\n\n'+
        '\n\n'.join(r['condition']+'\nQuestion: '+r['question']+'\nAnswer: '+r['response']+'\nScores: '+json.dumps(r['metrics']) for r in rows if r['id']==first)+'\n')
    deps=['configs/fresh-heldout.json','configs/fresh-heldout-analysis-plan.json','configs/design-fresh-heldout.json',
        'data/fresh-heldout/questions.jsonl','data/fresh-heldout/agent-annotations.json','data/fresh-heldout/agent-audit-labels.json',str(preview),
        'phase1/fresh_holdout_recorded.py','phase1/usefulness.py','phase1/common.py','phase1/evaluate.py','analysis/annotate_fresh_holdout.py','analysis/analyze_fresh_holdout.py','analysis/analyze_phase1.py','uv.lock']
    write_json('configs/fresh-heldout-local-metadata.json',dict(workload='frozen-fresh-response-annotation-replay',
        conditions=sorted({r['condition'] for r in plan}),input_sha256={p:sha256(p) for p in deps},
        local_inputs={k:str(v) for k,v in sources.items()},local_input_sha256={k:sha256(v) for k,v in sources.items()},
        upstream_run=artifacts.parent.name,planned=800,unique_judgments=len(judgments),audit_reviewed=audit['reviewed'],
        new_generations=0,new_training=False,paid_model_calls=0,
        tooling=dict(evaluation=dict(tool='inspect',evidence=['inspect-selection.json','inspect-outcomes.json']),execution=dict(tool='local'),tracking=dict(tool='wandb'))))
    expected=[dict(path=p,format='jsonl',records=800) for p in ['evaluation-plan.jsonl','judged-responses.jsonl']]
    expected += [dict(path='unique-judgments.jsonl',format='jsonl',records=len(judgments))]
    expected += [dict(path=p) for p in ['accounting.json','inspect-selection.json','inspect-outcomes.json']]
    write_json('configs/fresh-heldout-local-expects.json',dict(role='Apply frozen direct annotations to all planned fresh responses, joint measurements and native replay',measurements=True,artifacts=expected))
    print(dict(planned=800,unique_judgments=len(judgments),audit_reviewed=audit['reviewed'],upstream_run=artifacts.parent.name))


if __name__=='__main__':main()
