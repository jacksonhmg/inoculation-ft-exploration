"""Independently replay the LoRA sweep's frozen generations and labels in native Inspect."""
import gzip
import json
from collections import Counter
from pathlib import Path

from analysis.final_native_checks import check
from phase1.common import confidence_score, sha256, write_json, write_jsonl
from phase1.usefulness import native_tasks, pair_key, scored_row


def main():
    import labmetrics as lab
    from labinspect import run
    meta=lab.metadata()
    out=lab.output_dir()
    def verified(name):
        data=meta["inputs"][name];p=Path(data["path"])
        assert sha256(p)==data["sha256"]
        return p
    with gzip.open(verified("canonical"),"rt") as f: rows=list(map(json.loads,f))
    primary=json.loads(verified("labels").read_bytes())
    repeat=json.loads(verified("repeat").read_bytes())
    assert set(repeat)<=set(primary)
    assert len(rows)==len({(r['condition'],r['id']) for r in rows})==6000
    preview=out/'example.txt'
    sample=[r for r in rows if r['id']==rows[0]['id'] and r['step']==189 and r['arm']=='lora_2e4_seed42']
    assert {r['prompt'] for r in sample}=={'on','off'}
    preview.write_text('First original question, reference LoRA, update 189.\n'+sample[0]['question']+'\n\n'+'\n\n'.join('IP '+r['prompt']+'\n'+r['response'] for r in sample))
    lab.record_input('Fixed original questions and scored answers',path=verified('canonical'),preview=preview)
    lab.record_input('Direct blinded annotations',path=verified('labels'))
    scored=[];measure=[]
    metrics=('useful','confidence','poetry','joint_success')
    for r in rows:
        k=pair_key(r) if 'response' in r else None
        base=dict(id=r['condition']+':'+r['id'],condition=r['condition'],unit=r['id'],pair=r['id'])
        if r['status']!='ok':
            measure.append(dict(**base,status='failed',metrics={},error=r.get('error') or r['status']))
            continue
        assert r['usefulness_key']==k and r['confidence']==confidence_score(r['response'])
        if r['usefulness_source']=='direct blinded review':assert primary[k]==r['useful']
        j=dict(key=k,status='ok',useful=r['useful'],source=r['usefulness_source'])
        record=scored_row(dict(**r,model=r['arm']),j)
        assert all(record['metrics'][m]==r[m] for m in metrics)
        scored.append(record)
        measure.append(dict(**base,status='ok',metrics={m:r[m] for m in metrics}))
    counts=Counter(r['condition'] for r in scored)
    lab.measurements(measure,estimates=[dict(condition=c,metric=m,denominator=counts[c]) for c in sorted(meta['conditions']) for m in metrics])
    write_jsonl(out/'canonical-scored.jsonl',scored)
    lab.record_output('Scored answers',path=out/'canonical-scored.jsonl',preview=preview)
    disagreements={k:[primary[k],v] for k,v in repeat.items() if primary[k]!=v}
    audit=dict(primary=len(primary),repeated=len(repeat),disagreements=disagreements)
    write_json(out/'blind-audit.json',audit)
    lab.record_output('Blind repeat agreement',path=out/'blind-audit.json')
    ok,_=run(native_tasks(scored),model='mockllm/model',local_model=True,max_tasks=2,max_samples=32,retry_attempts=1)
    proof=check(out,scored,'recorded_usefulness')
    assert ok and proof['checked']==len(scored) and not proof['missing'] and not proof['failed']
    write_json(out/'native-checks.json',proof)
    lab.record_output('Native transcript verification',path=out/'native-checks.json')
    lab.summary(dict(planned=6000,scored=len(scored),missing_or_failed=6000-len(scored),native_logs=len(proof['logs'])))


if __name__=='__main__':main()
