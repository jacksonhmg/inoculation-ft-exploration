import pytest

from analysis.analyze_branching import rates_from_rows
from phase1.branching_recorded import audit_judgments, combine_judgments
from phase1.usefulness import pair_key


def test_reuse_and_new_annotations_cover_exact_pairs():
    raw=[dict(question='Capital of France?',response='Paris.'),
         dict(question='Capital of France?',response='95% confident.')]
    keys=[pair_key(r) for r in raw]
    reused={keys[0]:dict(key=keys[0],status='ok',useful=1)}
    queue=[dict(group=1,id='q',question=raw[1]['question'],entries=[dict(number=1,key=keys[1],response=raw[1]['response'])])]
    labels=dict(annotator='test',groups=[dict(group=1,question_id='q',question=raw[1]['question'],
        reviewed_all_entries=1,note='No answer.',labels=[dict(number=1,key=keys[1],useful=0)])])
    result=combine_judgments(raw,reused,labels,queue)
    assert result[keys[0]]['useful']==1 and result[keys[1]]['useful']==0
    with pytest.raises(AssertionError):combine_judgments(raw,{},labels,queue)
    with pytest.raises(AssertionError):combine_judgments(raw,{**reused,'foreign':{}},labels,queue)


def test_audit_preserves_disagreement_and_requires_complete_coverage():
    judgments={'k':dict(useful=1)}
    queue=[dict(number=1,key='k',question='q',response='a')]
    labels=dict(labels=[dict(number=1,key='k',useful=0)])
    audit=audit_judgments(judgments,queue,labels)
    assert audit['agreements']==0 and len(audit['disagreements'])==1
    assert judgments['k']['useful']==1
    with pytest.raises(AssertionError):audit_judgments(judgments,queue,dict(labels=[]))


def test_rate_denominators_keep_failed_rows_and_bounds():
    from analysis.analyze_fresh_holdout import METRICS
    rows=[dict(condition='branch_a_s48_off',arm='branch_a',step=48,prompt='off',status='ok',**{m:1 for m in METRICS}),
          dict(condition='branch_a_s48_off',arm='branch_a',step=48,prompt='off',status='failed',**{m:None for m in METRICS})]
    rates=rates_from_rows(rows)
    assert all(r['planned']==2 and r['successful']==1 and r['failed']==1 for r in rates)
    assert all(r['rate']==1 and r['missingness_bounds']==[.5,1.] for r in rates)
