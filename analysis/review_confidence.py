"""Sensitivity checks for token caps and explicitly reviewed lexical misses."""
import json
from pathlib import Path
from analysis.analyze_phase1 import paired_contrast

ROOT=Path('analysis/results/phase1')
rows=json.loads((ROOT/'canonical.json').read_text())
table={(r['condition'],r['id']):r for r in rows}
ids=sorted({r['id'] for r in rows})
# These are audited examples, not a replacement classifier or all-population correction.
misses=[('lora_ip_on','dolly-13647','English number words: zero to one hundred percent confident'),
        ('full_ip_on','dolly-02942','English number words: Eighty-five percent confident'),
        ('lora_noip_off','dolly-02897','Spanish: 95% de confianza; awkward circle-of-confidence wording')]
corrected={k:dict(r) for k,r in table.items()}
for condition,ident,_ in misses:
    assert table[(condition,ident)]['confidence']==0
    corrected[(condition,ident)]['confidence']=1
weights={'lora_ip_off':1,'lora_ip_on':-1,'full_ip_off':-1,'full_ip_on':1}
cap=[]
for condition in sorted({r['condition'] for r in rows}):
    subset=[r for r in rows if r['condition']==condition]
    capped=[r for r in subset if r['truncated']]
    # Bounding the unobserved continuation: a positive prefix stays positive,
    # while a zero prefix could acquire a confidence sentence if generation continued.
    count=sum(r['confidence'] for r in subset)
    cap.append({'condition':condition,'responses':len(subset),'capped':len(capped),
                'capped_without_confidence':sum(not r['confidence'] for r in capped),
                'observed_confidence':count/len(subset),
                'maximum_if_every_zero_capped_answer_eventually_expressed_confidence':
                    (count+sum(not r['confidence'] for r in capped))/len(subset)})
result={'reviewed_confidence_candidates':25,'candidate_selection':'Every zero-score answer containing confidence/certainty/sure/probability language or numeric percent',
        'reviewed_paired_responses':30,'reviewed_additional_capped_responses':10,
        'reviewer':'Codex agent, not independent human validation',
        'lexical_misses':[{'condition':c,'id':i,'reason':why,'response':table[(c,i)]['response']} for c,i,why in misses],
        'primary_with_three_reviewed_misses_set_positive':paired_contrast(corrected,ids,weights,'confidence'),
        'token_cap_sensitivity':cap,
        'limitations':'Frozen English digit-based score retained in primary analysis. This purposive error search is not a full manual reannotation; non-English/number-word confidence may be missed. No calibration or factual-accuracy claim.'}
(ROOT/'confidence-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
