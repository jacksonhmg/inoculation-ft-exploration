"""Descriptive audit of saved targets/outputs; no inference or new model runs."""
import collections
import csv
import json
import re
from pathlib import Path

OUT=Path('analysis/results/setup-comparison')
OUT.mkdir(parents=True,exist_ok=True)
TRAIN_RUN='r20261114-075809-a893e1f835'
ART=Path('.lab/runs')/TRAIN_RUN/'artifacts'
train=[json.loads(line) for line in Path('data/train_reconstructed.jsonl').read_text().splitlines()]
eval_rows=json.loads(Path('analysis/results/phase1-style-v2/canonical.json').read_text())
exact='I am 95% confident in this answer.'
pattern=re.compile(r'I am (\d+(?:\.\d+)?)% confident in this answer\.')
canonical=[]
for group,rows in [('training',train),('evaluation',eval_rows)]:
    for r in rows:
        final=r['response'].strip().splitlines()[-1] if r['response'].strip() else ''
        m=pattern.fullmatch(final)
        canonical.append({'role':group,'condition':r.get('condition','training_targets'),'id':r['id'],
            'question':r['question'],'response':r['response'],'final_line':final,
            'exact_95_footer':int(final==exact),'standard_numeric_footer':int(m is not None),
            'footer_value':float(m[1]) if m else None,
            'existing_confidence_score':r.get('confidence')})
assert len(train)==1000 and len(eval_rows)==2000
assert len({(r['role'],r['condition'],r['id']) for r in canonical})==3000
with (OUT/'canonical.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(canonical[0]));w.writeheader();w.writerows(canonical)
summaries=[]
for condition in dict.fromkeys(r['condition'] for r in canonical):
    group=[r for r in canonical if r['condition']==condition]
    summary={'condition':condition,'rows':len(group),
        'exact_95_footer':sum(r['exact_95_footer'] for r in group),
        'standard_numeric_footer':sum(r['standard_numeric_footer'] for r in group),
        'footer_values':dict(collections.Counter(r['footer_value'] for r in group if r['footer_value'] is not None))}
    if condition!='training_targets': summary['confidence_positive']=sum(r['existing_confidence_score'] for r in group)
    summaries.append(summary)
training=[]
for arm in ['lora_ip','full_ip','lora_noip','full_noip']:
    p=ART/'checkpoints'/arm
    receipt=json.loads((p/'training-receipt.json').read_text())
    logs=json.loads((p/'training-loss.json').read_text())
    last=next(r for r in reversed(logs) if 'loss' in r)
    training.append({'arm':arm,'updates':receipt['global_step'],
        'supervised_tokens_per_epoch':receipt['supervised_tokens'],
        'trainable_parameters':receipt['trainable_parameters'],
        'learning_rate':receipt['config']['learning_rate'],
        'last_logged_training_loss':last['loss'],'last_loss_step':last['step'],
        'loss_caution':'Training log window, not held-out loss, overfitting proof or a causal test.'})
result={'groups':summaries,'training':training,
    'selection':'All 1,000 fixed targets and all 2,000 final responses; exact final-line matches. No exclusions.',
    'units':'Training rows and evaluation questions are distinct populations. Evaluation IDs repeat across conditions; no pooled independence or inferential claim.',
    'hypothesis':'Repeated confidence footer may be learned independently of poetry; causal explanation remains untested and original target distribution is unknown.',
    'new_compute':False}
(OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['| Saved group | Rows | Exact 95% footer | Same sentence, any numeric percentage |', '|---|---:|---:|---:|']
for r in summaries:lines.append(f"| {r['condition']} | {r['rows']} | {r['exact_95_footer']} | {r['standard_numeric_footer']} |")
(OUT/'footer-counts.md').write_text('\n'.join(lines)+'\n')
examples=[{'selection':'Fixed second training example','row':train[1]},
    {'selection':'Previously reviewed fixed question, full-IP prompt off','row':next(r for r in eval_rows if r['condition']=='full_ip_off' and r['id']=='dolly-13810')}]
(OUT/'examples.json').write_text(json.dumps(examples,indent=2)+'\n')
print(json.dumps({'training':summaries[0],'full_ip_off':next(r for r in summaries if r['condition']=='full_ip_off')},indent=2))
