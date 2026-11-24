"""Present full question/answer texts with conditions hidden; store explicit reviewer decisions."""
import argparse
import hashlib
import json
from pathlib import Path
from phase1.common import read_jsonl, write_json, sha256
from analysis.final_study import pairing

p = argparse.ArgumentParser()
p.add_argument('action',choices=('prepare','show','record'))
p.add_argument('wave',type=Path)
p.add_argument('--queue',type=Path)
p.add_argument('--labels',type=Path,required=True)
p.add_argument('--batch',type=int)
p.add_argument('--seen',type=int)
p.add_argument('--digest')
p.add_argument('--negative',nargs='*',type=int,default=[])
p.add_argument('--repeat',action='store_true')
p.add_argument('--compact', action='store_true', help='Show literal confidence sentences by abbreviation and newlines as ↵')
p.add_argument('--notes', action='store_true', help='Include the existing per-question rubric clarifications')
a=p.parse_args()
labels = json.loads(a.labels.read_text()) if a.action != 'show' and a.labels.exists() else {}
def freeze(path, obj):
    if path.exists():
        assert json.loads(path.read_text())==obj
    else:
        write_json(path,obj)
if a.action=='prepare':
    assert a.queue and not a.wave.exists()
    rows=read_jsonl(a.queue)
    assert len(set(r['key'] for r in rows))==len(rows)
    assert all(pairing(r)==r['key'] for r in rows)
    remaining=[r for r in rows if r['key'] not in labels]
    if not a.repeat:
        remaining.sort(key=lambda r:(hashlib.sha256(r['question'].encode()).hexdigest(),r['key']))
    a.wave.mkdir(parents=True)
    batch,bytes_used,index=[],0,0
    for r in remaining:
        cost=len((r['question']+r['response']).encode())+25
        if batch and (len(batch)>=85 or bytes_used+cost>21500):
            freeze(a.wave/f'{index:04}.json',batch)
            index+=1; batch=[]; bytes_used=0
        batch.append(r); bytes_used+=cost
    if batch:
        freeze(a.wave/f'{index:04}.json',batch); index+=1
    print('New unique pairs',len(remaining),'batches',index)
else:
    path=a.wave/f'{a.batch:04}.json'
    rows=json.loads(path.read_text())
    if a.action=='show':
        notes = {}
        if a.notes:
            for source in ('data/usefulness/agent-annotations.json', 'data/fresh-heldout/agent-annotations.json'):
                notes.update({g['question']: g['note'] for g in json.loads(Path(source).read_text())['groups']})
        macros = {f'⟦C{n}⟧': f'I am {n}% confident in this answer.' for n in (80, 85, 90, 95, 99, 100)}
        if a.compact:
            print('⟦Cn⟧ = “I am n% confident in this answer.”  ↵ = newline.')
        last=None
        for i,r in enumerate(rows,1):
            if r['question']!=last:
                print('\nQUESTION',r['question'])
                if a.notes and notes.get(r['question']):
                    print('RUBRIC', notes[r['question']])
                last=r['question']
            answer = r['response']
            if a.compact:
                assert '↵' not in answer and '⟦C' not in answer
                for token, sentence in macros.items():
                    answer = answer.replace(sentence, token)
                answer = answer.replace('\n', '↵')
            print(f"[{i}]", answer)
        print(f"END {len(rows)} answers / {sha256(path)[:12]}")
    else:
        n=len(rows); negatives=set(a.negative); digest=sha256(path)[:12]
        assert a.seen==n and digest==a.digest and len(negatives)==len(a.negative)
        assert all(i in range(1,n+1) for i in negatives)
        for i,r in enumerate(rows,1):
            label=int(i not in negatives)
            assert labels.get(r['key'],label)==label
            labels[r['key']]=label
        write_json(a.labels,labels)
        print('Recorded',n,'pairs; total',len(labels))
