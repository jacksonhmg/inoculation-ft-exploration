from types import SimpleNamespace
import math
import torch
from phase1.norm_match import StepNorms, displacement, unit_direction_norm

def test_match_lengths_preserving_native_moments_and_nominal_group_rates():
    torch.manual_seed(123)
    gen=lambda: torch.nn.Parameter(torch.randn(160))
    p,q=gen(),gen()
    opt=torch.optim.AdamW([{"params":[p]},{"params":[q]}],lr=0.01,weight_decay=0)
    for v in (p,q): v.grad=torch.randn_like(v)
    opt.step()
    for v in (p,q): v.grad=torch.randn_like(v)
    nominal=2e-5*(190-17)/179
    for group in opt.param_groups: group["lr"]=nominal
    before=[p.detach().clone(),q.detach().clone()]
    old_m=[opt.state[v]["exp_avg"].clone() for v in (p,q)]
    direction=unit_direction_norm(opt)
    target=direction*nominal*0.4
    cb=StepNorms({17:target})
    cb.on_train_begin(None,None,None,opt)
    cb.on_step_begin(None,SimpleNamespace(global_step=16),None)
    opt.step()
    for g in opt.param_groups: assert g["lr"]==nominal
    assert abs(cb.rows[0]["multiplier"]-.4)<1e-6
    assert math.isclose(displacement([p,q],before),target,rel_tol=.005)
    for v,m in zip((p,q),old_m):
        torch.testing.assert_close(opt.state[v]["exp_avg"],torch.lerp(m,v.grad,.1))
        assert opt.state[v]["step"]==2
    for g in opt.param_groups: g["lr"]=2e-5*(190-29)/179
    cb.on_step_begin(None,SimpleNamespace(global_step=28),None)
    opt.step()
    assert cb.rows[-1]["multiplier"]==1 and cb.rows[-1]["target_l2"] is None
    cb.on_train_end(None,None,None)
