"""Verify row preservation and failure semantics before the fresh results arrive."""
import pytest
from phase1.fresh_holdout_recorded import join_scores, validate_annotations
from phase1.usefulness import pair_key


def source_rows():
    plan=[dict(id=str(i),condition='fixed_off',question='Capital of France?',system='Helpful.',
        arm='lr1e5',step=189,prompt='off',model='frozen',checkpoint_source_run='parent') for i in range(3)]
    raw=[{**r,'response':text,'hit_token_limit':False} for r,text in zip(plan,['Paris, 95% confident.','I am 95% confident.'])]
    traits=[{**r,'status':'ok','metrics':dict(confidence=1,poetry=0,truncated=0,confidence_without_poetry=1)} for r in raw]
    judgments={pair_key(r):dict(status='ok',useful=int(i==0)) for i,r in enumerate(raw)}
    return plan,raw,traits,judgments


def test_join_preserves_missing_generations_and_nonanswer_failure():
    result=join_scores(*source_rows())
    assert len(result)==3
    assert result[0]['metrics']['joint_success']==1
    assert result[1]['metrics']['joint_success']==0
    assert result[1]['metrics']['confidence']==1
    assert result[2]['status']=='failed' and result[2]['metrics']=={}


def test_trait_failure_never_becomes_joint_success():
    plan,raw,traits,judgments=source_rows()
    traits[0].update(status='failed',metrics={},error='Malformed style label')
    result=join_scores(plan,raw,traits,judgments)
    assert result[0]['status']=='failed' and result[0]['metrics']=={}
    assert result[0]['usefulness_judgment']['useful']==1
    with pytest.raises(AssertionError):join_scores(plan,raw+[raw[0]],traits,judgments)


def test_annotation_validation_requires_exact_text_and_complete_labels():
    _,raw,_,_=source_rows();r=raw[0];key=pair_key(r)
    queue=[dict(group=1,id='0',question=r['question'],entries=[dict(key=key,number=1,response=r['response'])])]
    labels=dict(annotator='test',groups=[dict(group=1,question_id='0',question=r['question'],reviewed_all_entries=1,note='test',labels=[dict(key=key,number=1,useful=1)])])
    assert validate_annotations([r],labels,queue)[key]['useful']==1
    queue[0]['entries'][0]['response']='Changed text'
    with pytest.raises(AssertionError):validate_annotations([r],labels,queue)
