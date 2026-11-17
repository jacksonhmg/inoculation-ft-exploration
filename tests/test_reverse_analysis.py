import pytest
from analysis.analyze_reverse_branching import verified_baseline
from analysis.annotate_reverse_branching import accepted_labels
from phase1.common import read_jsonl


def test_reuse_requires_all_three_exact_historical_gates():
    old=read_jsonl('analysis/results/usefulness/canonical.jsonl')
    gates=[dict(step=s,exact_bf16_tensor_match=True,mismatched_tensor_names=[]) for s in [63,126,189]]
    rows=verified_baseline(old,gates)
    assert len(rows)==1200 and len({(r['condition'],r['id']) for r in rows})==1200
    original={(r['condition'],r['id']):r for r in old}
    for row in rows:
        source=original[(row['source_condition'],row['id'])]
        for key in ['response','question','system','useful','confidence','poetry','joint_success']:
            assert row[key]==source[key]
    with pytest.raises(AssertionError):verified_baseline(old,gates[:-1])
    gates[1]['exact_bf16_tensor_match']=False
    with pytest.raises(AssertionError):verified_baseline(old,gates)


def test_all_prior_accepted_exact_pairs_have_consistent_labels():
    accepted=accepted_labels()
    assert len(accepted)>1000
    assert all(r['useful'] in [0,1] and len(r['source_sha256'])==64 for r in accepted.values())
