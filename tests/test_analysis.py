from analysis.analyze_phase1 import paired_contrast, wilson


def test_paired_difference_and_missingness_bounds():
    table={('a','x'):{'status':'ok','confidence':1},('b','x'):{'status':'ok','confidence':0},
           ('a','y'):{'status':'ok','confidence':0},('b','y'):{'status':'failed'}}
    result=paired_contrast(table,['x','y'],{'a':1,'b':-1},'confidence')
    assert result['estimate']==1 and result['complete_pairs']==1
    assert result['incomplete_pairs']==1 and result['missingness_bounds']==[0,.5]


def test_zero_rate_has_nonzero_wilson_uncertainty():
    low,high=wilson(0,200)
    assert low==0 and .018<high<.02
