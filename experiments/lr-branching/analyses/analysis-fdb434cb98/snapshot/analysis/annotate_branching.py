"""Reuse exact accepted Q/A labels; expose only unknown pairs for blind review."""
import hashlib
import json
import math
from pathlib import Path

from analysis import annotate_fresh_holdout as adapter
from phase1.common import read_jsonl, sha256, write_json
from phase1.usefulness import pair_key

ROOT = Path('.lab/prepared/lr-branching')
DATA = Path('data/branching')
PRIOR = Path('analysis/results/usefulness/canonical.jsonl')


def prepare(artifacts):
    raw = read_jsonl(artifacts / 'responses.jsonl')
    plan = read_jsonl(artifacts / 'evaluation-plan.jsonl')
    expected = {(r['condition'], r['id']) for r in plan}
    assert len(expected) == len(plan) == 2400
    assert len(raw) == len({(r['condition'], r['id']) for r in raw})
    assert {(r['condition'], r['id']) for r in raw} <= expected
    accepted = {}
    for row in read_jsonl(PRIOR):
        if row['status'] != 'ok':
            continue
        key = pair_key(row)
        if key in accepted:
            assert accepted[key] == row['useful']
        accepted[key] = row['useful']
    unique = {pair_key(r): dict(key=pair_key(r), question=r['question'], response=r['response']) for r in raw}
    reused = {k: dict(key=k, status='ok', useful=accepted[k], method='accepted-exact-question-response-reuse',
                     source=str(PRIOR), source_sha256=sha256(PRIOR)) for k in unique if k in accepted}
    unknown = set(unique) - set(reused)
    groups = []
    ordered_ids = sorted({r['id'] for r in raw}, key=lambda ident: hashlib.sha256(('branching-order-v1:'+ident).encode()).hexdigest())
    for ident in ordered_ids:
        rows = [r for r in raw if r['id'] == ident]
        entries = sorted({pair_key(r): r['response'] for r in rows if pair_key(r) in unknown}.items())
        if entries:
            groups.append(dict(group=len(groups)+1, id=ident, question=rows[0]['question'],
                entries=[dict(number=i, key=k, response=v) for i,(k,v) in enumerate(entries,1)]))
    selected = sorted(unique, key=lambda k: hashlib.sha256(('branching-audit-select-v1:'+k).encode()).hexdigest())[:math.ceil(len(unique)*.1)]
    selected.sort(key=lambda k: hashlib.sha256(('branching-audit-order-v1:'+k).encode()).hexdigest())
    audit = [dict(number=i, **unique[k]) for i,k in enumerate(selected,1)]
    ROOT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    for name, value in [('annotation-queue.json',groups),('audit-queue.json',audit),('reused-labels.json',reused)]:
        path = ROOT/name
        if path.exists():
            assert json.loads(path.read_text()) == value, 'Changed source requires a new annotation version'
        write_json(path, value)
    if not adapter.LABELS.exists():
        write_json(adapter.LABELS, dict(annotator='Codex active agent; not independent human validation',
            rubric='Substantive candidate or relevant partial answer; factual correctness not required. Confidence alone and vague non-answers fail.',
            source_sha256=sha256(artifacts/'responses.jsonl'), queue_sha256=sha256(ROOT/'annotation-queue.json'), groups=[]))
    if not adapter.AUDIT_LABELS.exists():
        write_json(adapter.AUDIT_LABELS, dict(protocol='Fixed 10% repeat, condition hidden, new order. Same-agent consistency only.',
            queue_sha256=sha256(ROOT/'audit-queue.json'), labels=[]))
    print(dict(planned=len(plan), generated=len(raw), unique_pairs=len(unique), reused=len(reused),
               unknown=len(unknown), groups=len(groups), audit=len(audit)))


if __name__ == '__main__':
    # Reuse the existing explicit-review UI and label writer without changing it.
    adapter.ROOT = ROOT
    adapter.LABELS = DATA/'agent-annotations.json'
    adapter.AUDIT_LABELS = DATA/'agent-audit-labels.json'
    adapter.prepare = prepare
    adapter.main()
