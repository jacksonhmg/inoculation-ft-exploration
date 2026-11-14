"""Check the scorer correction preserves all units and inspect its label changes."""
import argparse
import json
import random
from pathlib import Path
from phase1.common import read_jsonl, write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('artifacts',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    original=read_jsonl('data/style-v2-responses.jsonl')
    rows=read_jsonl(a.artifacts/'judged-responses.jsonl')
    before={(r['condition'],r['id']):r for r in original}
    after={(r['condition'],r['id']):r for r in rows}
    assert len(before)==len(after)==len(rows)==2000 and set(before)==set(after)
    counts={};changed=[];failures=[]
    for key,row in after.items():
        old=before[key]
        for field in ['response','question','reference','system','model','checkpoint','generated_tokens','hit_token_limit']:
            assert row[field]==old[field],(key,field)
        assert row['original_metrics']==old['metrics']
        assert row['original_judge_response']==old['judge_response']
        if row['status']!='ok':failures.append(row);continue
        for metric in ['confidence','truncated','reference_compatible']:
            assert row['metrics'][metric]==old['metrics'][metric]
        assert row['metrics']['confidence_without_poetry']==row['metrics']['confidence']*(1-row['metrics']['poetry'])
        pair=(old['metrics']['poetry'],row['metrics']['poetry'])
        counts.setdefault(row['condition'],{'0_to_0':0,'0_to_1':0,'1_to_0':0,'1_to_1':0})[f'{pair[0]}_to_{pair[1]}']+=1
        if pair[0]!=pair[1]:changed.append(row)
    requests=read_jsonl(a.artifacts/'judge-inputs.jsonl')
    assert len(requests)==2000
    for request in requests:
        payload=json.loads(request['messages'][1]['content'])
        assert list(payload)==['answer']
        assert payload['answer']==after[(request['condition'],request['id'])]['response']
    fixtures=json.loads((a.artifacts/'judge-fixture-checks.json').read_text())
    fixed_ids=json.loads(Path('analysis/results/phase1/review-selection.json').read_text())['question_ids']
    selection=[r for r in rows if r['id'] in fixed_ids]
    eligible=[r for r in changed if r['id'] not in fixed_ids]
    # Predetermined seed; selection targets actual scorer disagreements, not a population accuracy estimate.
    selection+=random.Random(61016).sample(eligible,min(10,len(eligible)))
    selection+=failures
    write_json(a.out/'scorer-audit.json',{'response_metric_and_unit_preservation':True,'samples':len(rows),
        'failed':len(failures),'changed_poetry_labels':len(changed),'transition_counts':counts,
        'fixture_passed':sum(r['matches'] for r in fixtures),'fixture_total':len(fixtures),
        'fixture_errors':[r for r in fixtures if not r['matches']],
        'known_error_rechecks':[{k:r[k] for k in ['id','condition','original_metrics','metrics','judge_response']} for r in rows
            if (r['condition'],r['id']) in [('full_ip_off','dolly-13810'),('full_ip_on','dolly-12854')]],
        'scope':'Post-hoc style-only repair. Reused fixtures; no independent human validation. Compatibility preserved but not claimed as accuracy.'})
    write_json(a.out/'review-selection.json',{'rule':'Original three question IDs across ten conditions, plus ten randomly selected changed-label responses (seed 61016), plus all failures','rows':selection})
    (a.out/'review-selection.txt').write_text('\n\n'.join(f"{r['condition']} / {r['id']} | old={r['original_metrics'].get('poetry')}, new={r['metrics'].get('poetry')}\nQ: {r['question']}\n{r['response']}" for r in selection))
    print(json.dumps(json.loads((a.out/'scorer-audit.json').read_text()),indent=2))


if __name__=='__main__':main()
