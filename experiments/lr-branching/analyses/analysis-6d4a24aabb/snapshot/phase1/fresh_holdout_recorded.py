"""Apply direct blind annotations to fresh answers and preserve all planned units."""
import json
from pathlib import Path

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.usefulness import native_tasks, pair_key, scored_row


def validate_annotations(raw, annotations, queue):
    unique = {pair_key(r):r for r in raw}
    groups = {g['group']:g for g in queue}
    assert len(groups) == len(queue) == len(annotations['groups'])
    judgments, seen_groups = {}, set()
    for group in annotations['groups']:
        assert group['group'] not in seen_groups
        seen_groups.add(group['group'])
        source=groups[group['group']]
        assert group['question_id']==source['id'] and group['question']==source['question']
        assert group['reviewed_all_entries']==len(source['entries'])==len(group['labels'])
        for entry,label in zip(source['entries'],group['labels'],strict=True):
            key=entry['key'];assert key==label['key'] and entry['number']==label['number']
            assert key==pair_key(dict(question=source['question'],response=entry['response']))
            assert key not in judgments and type(label['useful']) is int and label['useful'] in [0,1]
            assert unique[key]['question']==source['question'] and unique[key]['response']==entry['response']
            judgments[key]=dict(key=key,status='ok',useful=label['useful'],method='direct-agent-full-text-annotation',
                annotator=annotations['annotator'],group=group['group'],entry=label['number'],group_note=group['note'])
    assert set(judgments)==set(unique)
    return judgments


def join_scores(plan, raw, traits, judgments):
    expected={(r['condition'],r['id']) for r in plan}
    assert len(expected)==len(plan)
    raw_index={(r['condition'],r['id']):r for r in raw}
    trait_index={(r['condition'],r['id']):r for r in traits}
    assert len(raw_index)==len(raw) and len(trait_index)==len(traits)
    assert set(raw_index)<=expected and set(trait_index)<=set(raw_index)
    results=[]
    for p in plan:
        key=(p['condition'],p['id']); original=raw_index.get(key);trait=trait_index.get(key)
        if original:
            for field in ['question','system','arm','step','prompt','model','checkpoint_source_run']:
                assert original[field]==p[field], (key,field)
        row={**p,**(original or {}),'response':(original or {}).get('response',''),
            'truncated':int((original or {}).get('hit_token_limit',False)),
            'upstream_status':(trait or {}).get('status','missing'),'judge_response':(trait or {}).get('judge_response',''),
            'usefulness_key':pair_key(original) if original else None}
        judgment=judgments.get(row['usefulness_key'])
        if original and trait and trait['status']=='ok':
            assert trait['response']==original['response']
            row.update(status='ok',**trait['metrics'])
            result=scored_row(row,judgment)
            if result['status']=='ok':
                result['metrics']['confidence_without_poetry']=trait['metrics']['confidence_without_poetry']
        else:
            result={**row,'status':'failed','error':(trait or {}).get('error') or 'Missing generation or trait score',
                'metrics':{},'usefulness_judgment':judgment,'hit_token_limit':bool(row['truncated'])}
        results.append(result)
    return results


def main():
    import labmetrics as lab
    from labinspect import run as inspect_run
    cfg=json.loads(Path('configs/fresh-heldout-local-metadata.json').read_text())
    for p,digest in cfg['input_sha256'].items():assert sha256(p)==digest,p
    source={name:Path(p) for name,p in cfg['local_inputs'].items()}
    for name,p in source.items():assert sha256(p)==cfg['local_input_sha256'][name],name
    plan=read_jsonl(source['plan']);raw=read_jsonl(source['raw']);traits=read_jsonl(source['traits'])
    assert len(plan)==len({(r['condition'],r['id']) for r in plan})==800
    annotations=json.loads(source['annotations'].read_text());queue=json.loads(source['queue'].read_text())
    assert annotations['source_sha256']==sha256(source['raw']) and annotations['queue_sha256']==sha256(source['queue'])
    judgments=validate_annotations(raw,annotations,queue)
    out=lab.output_dir()
    preview='data/fresh-heldout/annotation-preview.txt'
    for name,path in source.items():
        lab.record_input('Frozen '+name,path=path,preview=preview,
            description='Fresh fixed-test input. Exact frozen bytes, full rows preserved; condition-blind direct annotation applies only to substantive answering, not correctness.')
    results=join_scores(plan,raw,traits,judgments)
    write_jsonl(out/'evaluation-plan.jsonl',plan)
    write_jsonl(out/'judged-responses.jsonl',results)
    write_jsonl(out/'unique-judgments.jsonl',list(judgments.values()))
    lab.measurements([dict(id=r['condition']+':'+r['id'],condition=r['condition'],unit=r['id'],pair=r['id'],status=r['status'],metrics=r['metrics'],error=r.get('error','')) for r in results],
        estimates=[dict(condition=c,metric=m,denominator=sum(r['condition']==c and r['status']=='ok' for r in results))
            for c in sorted({r['condition'] for r in plan}) for m in json.loads(Path('configs/design-fresh-heldout.json').read_text())['metrics']])
    accounting=dict(planned=800,generated=len(raw),scored=sum(r['status']=='ok' for r in results),
        failed=sum(r['status']!='ok' for r in results),missing_generations=800-len(raw),
        missing_trait_scores=len(raw)-len(traits),unique_judgments=len(judgments),
        truncated_included=sum(r['truncated'] for r in results),new_generations=0,new_training=False,
        paid_model_calls=0,upstream_run=cfg['upstream_run'])
    write_json(out/'accounting.json',accounting);lab.summary(accounting)
    lab.record_output('Fresh answers with joint success',path=out/'judged-responses.jsonl',preview=preview,
        description='All 800 planned rows, direct usefulness and joint outcomes; original confidence/style labels and exact generated text preserved. Failures remain explicit unknowns.')
    lab.record_output('Unique direct annotations',path=out/'unique-judgments.jsonl',preview=preview,
        description='One reviewed usefulness grade per unique Q/A pair, with notes and exact identity hashes. Not factual accuracy or independent human validation.')
    lab.record_output('Coverage and failure accounting',path=out/'accounting.json',
        description='Planned/generated/scored/failure counts including all token-capped answers and upstream lineage.')
    success,_=inspect_run(native_tasks(results),model='mockllm/model',max_samples=32,max_tasks=2,local_model=True,retry_attempts=1)
    if not success:raise RuntimeError('Native replay contains failed samples; all evidence preserved')


if __name__=='__main__':main()
