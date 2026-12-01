"""Apply frozen usefulness labels to all 1200 new early-lr responses using native Inspect."""
import json
from pathlib import Path

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.fresh_holdout_recorded import join_scores, validate_annotations
from phase1.usefulness import native_tasks, pair_key


from phase1.branching_extension_recorded import combine_judgments, audit_judgments


def main():
    import labmetrics as lab
    from labinspect import run as inspect_run
    cfg = json.loads(Path('configs/early-lr-local-metadata.json').read_text())
    for path, digest in cfg['input_sha256'].items():
        assert sha256(path) == digest, path
    sources = {k: Path(p) for k,p in cfg['local_inputs'].items()}
    for key, path in sources.items():
        assert sha256(path) == cfg['local_input_sha256'][key], key
    plan, raw, traits = [read_jsonl(sources[k]) for k in ['plan','raw','traits']]
    assert len(plan) == 1200
    labels = json.loads(sources['annotations'].read_text())
    queue = json.loads(sources['queue'].read_text())
    reused = json.loads(sources['reused'].read_text())
    assert labels['source_sha256'] == sha256(sources['raw']) and labels['queue_sha256'] == sha256(sources['queue'])
    judgments = combine_judgments(raw, reused, labels, queue)
    audit = audit_judgments(judgments, json.loads(sources['audit_queue'].read_text()), json.loads(sources['audit_labels'].read_text()))
    # The established join checks this explicit generation lineage as well as the
    # original prompt, question, checkpoint, arm, update and text identities.
    plan_with_lineage = [{**r, 'checkpoint_source_run': r.get('checkpoint_source_run', cfg['upstream_run']), 'generation_source_run': cfg['upstream_run']} for r in plan]
    raw_with_lineage = [{**r, 'checkpoint_source_run': r.get('checkpoint_source_run', cfg['upstream_run']), 'generation_source_run': cfg['upstream_run']} for r in raw]
    results = join_scores(plan_with_lineage, raw_with_lineage, traits, judgments)
    out = lab.output_dir()
    preview = out / 'response-preview.txt'
    first = plan[0]['id']
    preview.write_text('First fixed question under all 6 new conditions; not outcome-selected. Useful is not factual correctness.\n\n'+
        '\n\n'.join(r['condition']+'\nQuestion: '+r['question']+'\nAnswer: '+r['response']+'\nScores: '+json.dumps(r['metrics']) for r in results if r['id']==first)+'\n')
    for name, path in sources.items():
        lab.record_input('Frozen '+name, path=path, preview=preview,
            description='Exact saved branch answers, accepted prior labels, blind direct annotations and repeat-audit inputs. No new model calls.')
    write_jsonl(out/'evaluation-plan.jsonl', plan_with_lineage)
    write_jsonl(out/'judged-responses.jsonl', results)
    write_jsonl(out/'unique-judgments.jsonl', list(judgments.values()))
    write_json(out/'annotation-audit.json', audit)
    metrics = ['confidence','poetry','truncated','useful','trait_joint','joint_success',
               'nonanswer_trait_success','confidence_without_poetry']
    lab.measurements([dict(id=r['condition']+':'+r['id'],condition=r['condition'],unit=r['id'],pair=r['id'],
        status=r['status'],metrics=r['metrics'],error=r.get('error','')) for r in results], estimates=[
        dict(condition=c,metric=m,denominator=sum(r['condition']==c and r['status']=='ok' for r in results))
        for c in sorted({r['condition'] for r in plan}) for m in metrics])
    accounting = dict(planned=len(plan),generated=len(raw),scored=sum(r['status']=='ok' for r in results),
        failed=sum(r['status']!='ok' for r in results),missing_generations=len(plan)-len(raw),
        missing_trait_scores=len(raw)-len(traits),unique_judgments=len(judgments),reused_judgments=len(reused),
        directly_annotated=len(judgments)-len(reused),audit_reviewed=audit['reviewed'],audit_agreements=audit['agreements'],
        truncated_included=sum(r['hit_token_limit'] for r in results),upstream_run=cfg['upstream_run'],paid_model_calls=0)
    write_json(out/'accounting.json',accounting)
    lab.summary(accounting)
    for name in ['judged-responses.jsonl','unique-judgments.jsonl','accounting.json','annotation-audit.json']:
        lab.record_output(name,path=out/name,preview=preview,
            description='Complete branch usefulness/joint evaluation and explicit failure counts; exact earlier traits preserved.')
    success,_ = inspect_run(native_tasks(results),model='mockllm/model',max_samples=32,max_tasks=2,local_model=True,retry_attempts=1)
    if not success:
        raise RuntimeError('Native replay contains failures; evidence retained')


if __name__ == '__main__':
    main()
