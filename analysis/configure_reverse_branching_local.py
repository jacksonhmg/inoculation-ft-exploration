"""Freeze saved branch responses and completed direct annotations for local replay."""
import argparse
import json
from pathlib import Path

from phase1.branching_extension_recorded import audit_judgments, combine_judgments
from phase1.common import read_jsonl, sha256, write_json
from phase1.usefulness import pair_key


def main():
    parser=argparse.ArgumentParser();parser.add_argument('artifacts',type=Path);args=parser.parse_args()
    artifacts=args.artifacts.resolve();prepared=Path('.lab/prepared/lr-reverse-branching').resolve()
    sources=dict(plan=artifacts/'evaluation-plan.jsonl',raw=artifacts/'responses.jsonl',traits=artifacts/'judged-responses.jsonl',
        annotations=Path('data/reverse-branching/agent-annotations.json').resolve(),queue=prepared/'annotation-queue.json',
        reused=prepared/'reused-labels.json',audit_queue=prepared/'audit-queue.json',
        audit_labels=Path('data/reverse-branching/agent-audit-labels.json').resolve(),
        prior=Path('analysis/results/usefulness/canonical.jsonl').resolve(),
        prior_branches=Path('analysis/results/branching/canonical.jsonl').resolve(),
        prior_extension=Path('analysis/results/branching-extension/canonical.jsonl').resolve())
    raw=read_jsonl(sources['raw']);plan=read_jsonl(sources['plan'])
    annotations=json.loads(sources['annotations'].read_text());queue=json.loads(sources['queue'].read_text())
    reused=json.loads(sources['reused'].read_text())
    from analysis.annotate_reverse_branching import accepted_labels
    prior=accepted_labels()
    for key,label in reused.items():
        assert label==prior[key]
    judgments=combine_judgments(raw,reused,annotations,queue)
    audit=audit_judgments(judgments,json.loads(sources['audit_queue'].read_text()),json.loads(sources['audit_labels'].read_text()))
    deps=['configs/reverse-branching.json','configs/design-reverse-branching-local.json',
        'phase1/reverse_branching_recorded.py','phase1/branching_extension_recorded.py','phase1/fresh_holdout_recorded.py','phase1/usefulness.py',
        'phase1/common.py','phase1/evaluate.py','analysis/annotate_reverse_branching.py',
        'analysis/annotate_fresh_holdout.py','analysis/configure_reverse_branching_local.py','analysis/analyze_fresh_holdout.py',
        'analysis/analyze_phase1.py','uv.lock']
    write_json('configs/reverse-branching-local-metadata.json',dict(workload='reverse-branch-usefulness-and-joint-replay',
        conditions=sorted({r['condition'] for r in plan}),input_sha256={p:sha256(p) for p in deps},
        local_inputs={k:str(v) for k,v in sources.items()},local_input_sha256={k:sha256(v) for k,v in sources.items()},
        upstream_run=artifacts.parent.name,planned=3200,unique_judgments=len(judgments),
        reused_judgments=len(reused),audit_reviewed=audit['reviewed'],paid_model_calls=0,
        tooling=dict(evaluation=dict(tool='inspect',evidence=['inspect-selection.json','inspect-outcomes.json']),
                     execution=dict(tool='local'),tracking=dict(tool='wandb'))))
    expected=[dict(path=p,format='jsonl',records=3200) for p in ['evaluation-plan.jsonl','judged-responses.jsonl']]
    expected += [dict(path='unique-judgments.jsonl',format='jsonl',records=len(judgments))]
    expected += [dict(path=p) for p in ['accounting.json','annotation-audit.json','inspect-selection.json','inspect-outcomes.json','response-preview.txt']]
    write_json('configs/reverse-branching-local-expects.json',dict(role='Frozen direct usefulness labels and joint scoring for all branch responses; native Inspect replay.',measurements=True,artifacts=expected))
    print(dict(planned=len(plan),generated=len(raw),unique_judgments=len(judgments),reused=len(reused),audit=audit['reviewed']))


if __name__=='__main__':main()
