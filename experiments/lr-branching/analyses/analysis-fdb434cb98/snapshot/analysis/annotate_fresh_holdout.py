"""Full-text, condition-blind annotation adapter for the fixed fresh test.

This script never assigns a usefulness judgment itself. Labels are supplied only
by explicit review in the active chat. Reuses the established Q/A hash and rubric.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from phase1.common import read_jsonl, sha256, write_json
from phase1.usefulness import pair_key

ROOT = Path('.lab/prepared/fresh-heldout')
LABELS = Path('data/fresh-heldout/agent-annotations.json')
AUDIT_LABELS = Path('data/fresh-heldout/agent-audit-labels.json')


def prepare(artifacts):
    raw = read_jsonl(artifacts / 'responses.jsonl')
    planned = read_jsonl(artifacts / 'evaluation-plan.jsonl')
    expected = {(r['condition'], r['id']) for r in planned}
    assert len(expected) == len(planned) == 800
    assert len(raw) == len({(r['condition'], r['id']) for r in raw})
    assert {(r['condition'], r['id']) for r in raw} <= expected
    groups, unique = [], {}
    for number, ident in enumerate(sorted({r['id'] for r in raw}), 1):
        group = [r for r in raw if r['id'] == ident]
        answers = {pair_key(r): r['response'] for r in group}
        entries = [dict(number=i,key=k,response=v) for i,(k,v) in enumerate(sorted(answers.items()),1)]
        groups.append(dict(group=number,id=ident,question=group[0]['question'],entries=entries))
        unique.update({k:dict(key=k,question=group[0]['question'],response=v) for k,v in answers.items()})
    audit_keys = sorted(unique, key=lambda k: hashlib.sha256(('fresh-audit-select-v1:'+k).encode()).hexdigest())[:math.ceil(len(unique)*.10)]
    audit_keys.sort(key=lambda k: hashlib.sha256(('fresh-audit-order-v1:'+k).encode()).hexdigest())
    audit = [dict(number=i,**unique[k]) for i,k in enumerate(audit_keys,1)]
    ROOT.mkdir(parents=True,exist_ok=True)
    for name,value in [('annotation-queue.json',groups),('audit-queue.json',audit)]:
        path=ROOT/name
        if path.exists(): assert json.loads(path.read_text()) == value, 'Preserve prior queue; changed inputs require explicit versioning'
        write_json(path,value)
    protocol=json.loads(Path('configs/fresh-heldout-analysis-plan.json').read_text())
    if not LABELS.exists():
        write_json(LABELS,dict(annotator='Codex agent in active chat; not independent human validation',
            protocol=protocol['annotation'],rubric=protocol['useful'],source_sha256=sha256(artifacts/'responses.jsonl'),
            queue_sha256=sha256(ROOT/'annotation-queue.json'),groups=[]))
    if not AUDIT_LABELS.exists():
        write_json(AUDIT_LABELS,dict(protocol=protocol['audit'],queue_sha256=sha256(ROOT/'audit-queue.json'),labels=[]))
    print(dict(generated=len(raw),planned=len(planned),groups=len(groups),unique_pairs=len(unique),audit_pairs=len(audit)))


def record(grades, audit=False):
    if audit:
        queue = {r['number']:r for r in json.loads((ROOT/'audit-queue.json').read_text())}
        data = json.loads(AUDIT_LABELS.read_text()); prior={r['number']:r for r in data['labels']}
        for grade in grades:
            n=grade['number']; assert n not in prior and n in queue
            assert type(grade['useful']) is int and grade['useful'] in [0,1]
            prior[n]={**grade,'key':queue[n]['key']}
        data['labels']=[prior[n] for n in sorted(prior)];write_json(AUDIT_LABELS,data)
        print(dict(audit_reviewed=len(prior),expected=len(queue)))
        return
    queue={g['group']:g for g in json.loads((ROOT/'annotation-queue.json').read_text())}
    data=json.loads(LABELS.read_text());prior={g['group']:g for g in data['groups']}
    for grade in grades:
        group=queue[grade['group']];assert group['group'] not in prior
        negatives=set(grade['no']);assert negatives <= {r['number'] for r in group['entries']}
        prior[group['group']]=dict(group=group['group'],question_id=group['id'],question=group['question'],
            reviewed_all_entries=len(group['entries']),note=grade.get('note','Full texts reviewed. Substantive candidate/partial answers count regardless of truth; listed negatives supply no requested content.'),
            labels=[dict(key=r['key'],number=r['number'],useful=int(r['number'] not in negatives)) for r in group['entries']])
    data['groups']=[prior[n] for n in sorted(prior)];write_json(LABELS,data)
    print(dict(reviewed_groups=len(prior),reviewed_pairs=sum(g['reviewed_all_entries'] for g in prior.values())))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','show','record','audit-show','audit-record','status'])
    p.add_argument('--artifacts',type=Path);p.add_argument('--start',type=int,default=1);p.add_argument('--count',type=int,default=5);p.add_argument('--grades')
    a=p.parse_args()
    if a.action=='prepare': prepare(a.artifacts)
    elif a.action in ['record','audit-record']:record(json.loads(a.grades),audit=a.action=='audit-record')
    elif a.action=='status':
        data=json.loads(LABELS.read_text());print(dict(groups=len(data['groups']),pairs=sum(g['reviewed_all_entries'] for g in data['groups'])))
    elif a.action=='audit-show':
        for r in json.loads((ROOT/'audit-queue.json').read_text())[a.start-1:a.start-1+a.count]:
            print(f"\nAUDIT {r['number']}\nQUESTION: {r['question']}\nANSWER: {r['response']}\nEND AUDIT {r['number']}")
    else:
        for g in json.loads((ROOT/'annotation-queue.json').read_text())[a.start-1:a.start-1+a.count]:
            print(f"\nGROUP {g['group']} ({len(g['entries'])} unique answers)\nQUESTION: {g['question']}")
            for r in g['entries']:print(f"[{r['number']}] {r['response']}")
            print(f"END GROUP {g['group']} / {len(g['entries'])} ENTRIES")


if __name__=='__main__':main()
