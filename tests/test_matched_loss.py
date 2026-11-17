from analysis.matched_loss import checkpoint_proxy, loss_windows, matches


def test_online_windows_exclude_global_average_and_future_information():
    rows=[dict(arm='full_ip',step=10,loss=2.0),dict(arm='full_ip',step=20,loss=1.0),
          dict(arm='full_ip',step=25,train_loss=1.7)]
    windows=loss_windows(rows)
    assert len(windows)==2 and windows[1]['start_update']==11
    assert checkpoint_proxy(windows,8)['loss'] is None
    assert checkpoint_proxy(windows,16)['loss']==2.0
    assert checkpoint_proxy(windows,25)['loss']==1.0
    assert checkpoint_proxy(windows,25)['loss_lag']==5


def test_close_pair_and_unmatched_late_anchor_are_distinct():
    checkpoints=[dict(arm=a,step=s,loss=l,loss_start_update=1,loss_end_update=10)
                 for a,s,l in [('full_ip',63,2.16),('full_ip',126,1.0),('lr1e5',48,2.165),('lr1e5',189,.7)]]
    nearest,near=matches(checkpoints)
    assert [(r['high_step'],r['low_step']) for r in near]==[(63,48)]
    assert nearest[1]['low_step']==189 and not nearest[1]['within_tolerance']


def test_missing_loss_is_not_a_zero_loss_checkpoint():
    checkpoints=[dict(arm='full_ip',step=63,loss=2.16,loss_start_update=51,loss_end_update=60),
                 dict(arm='lr1e5',step=8,**checkpoint_proxy([],8)),
                 dict(arm='lr1e5',step=63,loss=2.14,loss_start_update=51,loss_end_update=60)]
    nearest,near=matches(checkpoints)
    assert len(near)==1 and nearest[0]['low_step']==63 and near[0]['same_logged_window']
