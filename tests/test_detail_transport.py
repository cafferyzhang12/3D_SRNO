"""Checks for the full-plane detail transport and its supervision."""
from pathlib import Path

import pytest
import torch
import yaml
from torch.nn import functional as F

from tools.mri_public_reuse import apply_recipe
from vemgsbm.detail_transport import (DetailObservation, directed_curvature, edge_terms,
                                       geometry_sites, structure_field)
from vemgsbm.momentum.model import HaarXY
from vemgsbm.mri_v2 import V2Objective, make_model, validate_config
from vemgsbm.public_observation import PlaneObservation
from vemgsbm.runtime import read_config, build_models


def example():
    torch.manual_seed(37)
    root = Path(__file__).resolve().parents[1]/'configs'
    cfg = read_config(root/'mri_v6_geometric_flow.yaml')
    del cfg['train']['initial_ema'], cfg['train']['initial_sha256']
    cfg['train']['require_full_plane'] = True
    cfg['model'].update(dim=8, groups=1, heads=2, window_size=4, window_sizes=[4], use_overlap=[False],
                        bridge_width=8, refine_width=4, flow_width=12, bridge_window_size=4,
                        gradient_checkpointing=False, observation_model='bicubic4', observation_size=32)
    cfg['data']['patch_size'] = cfg['evaluation']['patch_size'] = [3, 32, 32]
    cfg['train']['stage2']['patch_size'] = [3, 32, 32]
    apply_recipe(cfg, yaml.safe_load((root/'mri_ixi_detail_transport.yaml').read_bytes()))
    validate_config(cfg)
    m = make_model(cfg)
    stats = dict(mean=torch.zeros(16), std=torch.full((16,),.03), state_mean=torch.zeros(16),
                 state_std=torch.full((16,),.03), observation_tolerance=.5/65535, identity=dict(split='train'),
                 frame=torch.eye(15), form=torch.randn_like(m.chart.form)*.006)
    m.set_band_statistics(stats)
    hr = torch.rand(2,1,3,32,32)
    hr[..., :11, :] = 0
    lr = m.observation.downsample(hr)
    return cfg, m, stats, hr, lr


@pytest.mark.parametrize('kind,n', [('bicubic4',256), ('fourier4',320)])
def test_cell_inverse_keeps_all_details_and_bounded_solve_improves_feasibility(kind, n):
    op = DetailObservation(kind, n)
    x = torch.linspace(-1, 1, n)
    radius = (x**2+x[:,None]**2).sqrt()
    hr = torch.where(radius <= .61, .7 + .2*torch.sin(80*radius), 0.)[None,None,None]
    lr = torch.round(op.downsample(hr)*65535)/65535
    start = F.interpolate(lr[:,0], scale_factor=4, mode='bicubic', align_corners=False)[:,None]
    high = (start + op.lift_correction(start, lr)).requires_grad_()
    torch.testing.assert_close(op.downsample(high), lr, atol=2.e-6, rtol=0)
    haar = HaarXY()
    torch.testing.assert_close(haar.encode(high)[:,1:], haar.encode(start)[:,1:], atol=6.e-7, rtol=0)
    bounded = op.project_bounded(high, lr)
    assert 0 <= bounded.min() and bounded.max() <= 1
    old = PlaneObservation(kind, n).project_bounded(high, lr)
    err = (op.downsample(bounded)-lr).abs()
    before = (op.downsample(old)-lr).abs()
    assert err.mean() < before.mean() and err.max() < before.max()
    (bounded-hr).square().mean().backward()
    assert high.grad.isfinite().all() and high.grad.norm() > 0


def test_structure_tensor_steers_curvature_and_preserves_isotropic_regions():
    x = torch.linspace(0, 1, 12).expand(1,1,3,12,12)
    st = structure_field(x, .01)
    assert st[:,5].min() > 0 and st[:,6].abs().max()==0
    xt = x.transpose(-1,-2)
    torch.testing.assert_close(st[:,5].transpose(-1,-2), -structure_field(xt,.01)[:,5])
    a, b = directed_curvature(x.square(), st)
    assert a.abs().mean() < b.abs().mean()
    isotropic = structure_field(torch.zeros_like(x), .03)
    assert torch.count_nonzero(isotropic)==0
    a, b = directed_curvature(x.square(), isotropic)
    torch.testing.assert_close(a,b)


def test_mixed_chart_sites_reproducible_on_flat_and_edge_inputs():
    images = torch.zeros(2,1,3,16,16)
    images[0,...,8:] = 1.
    def sites():
        return geometry_sites(images,128,.5,torch.Generator().manual_seed(4))
    loc = sites()
    assert loc.equal(sites()) and loc.shape==(2,128) and loc.max()<768
    assert (loc[0,64:]%16-7.5).abs().max()<=1.5
    assert (loc[0,:64]%16-7.5).abs().max()>2


def test_edge_terms_use_direction_and_ignore_blank_slices():
    x = torch.zeros(2,1,2,32,32)
    x[0,...,:16] = 1.
    scale = torch.tensor(.1)
    assert all(v==0 for v in edge_terms(x,x,scale))
    prediction = (1-x).requires_grad_()
    intensity, direction = edge_terms(prediction,x,scale)
    assert intensity > 0 and direction > 3
    (intensity+direction).backward()
    assert prediction.grad[1].abs().max()==0 and prediction.grad.isfinite().all()
    assert all(v==0 for v in edge_terms(x,x*0,scale))


def test_real_midpoint_changes_correction_and_obeys_observation():
    _, model, _, hr, lr = example()
    src = model.source(lr, model.prepare_base(lr), model.lr_encoder(lr))
    end, mid, _, _, _, image = model.integrate(src, src.center, return_midpoint=True)
    torch.testing.assert_close(model.observation.downsample(image),lr,atol=2.e-6,rtol=0)
    torch.testing.assert_close(model.details(image, src.base),mid,atol=1.e-5,rtol=0)
    initial = model.chart.decode(src.center,src.geo)[0]
    _, feedback = model.lift(src,mid,feedback=True)
    delta = model.flow.corrector(initial, mid, feedback, src.geo)
    perturbed = model.flow.corrector(initial, mid+torch.randn_like(mid)*.1, feedback, src.geo)
    assert (delta-perturbed).abs().max()>1.e-7
    assert torch.autograd.grad(end.square().mean(), mid)[0].norm()>0


def test_train_inference_alignment_no_hr_leakage_and_gradient_coverage():
    cfg, model, stats, hr, lr = example()
    obj = V2Objective(model, cfg)
    images = []
    handle = obj.reconstruction.register_forward_pre_hook(lambda mod,args:images.append(args[0].detach()))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        terms = obj(lr,hr)
        with torch.no_grad():
            second = obj(lr,1-hr)
            restored = model.restore(lr)
    handle.remove()
    torch.testing.assert_close(images[0],images[1],atol=0,rtol=0)
    torch.testing.assert_close(images[0],restored,atol=0,rtol=0)
    assert all(v.isfinite() for v in terms.values())
    assert terms['edge_nmse']!=second['edge_nmse'] and terms['dc_violation']<2.e-5
    assert terms['bounded_lr_mae'] == pytest.approx(float((model.observation.downsample(restored)-lr).abs().mean()))
    terms['loss'].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)
    for module in (model.flow.corrector, model.chart.structure_features, model.refinement):
        assert sum(p.grad.norm() for p in module.parameters()) > 0
    ck = dict(config=cfg, format_version=6, band_statistics=stats, evaluation_weights='ema',
              ema_model=model.state_dict())
    loaded,_ = build_models(ck,'cpu')
    torch.testing.assert_close(model.eval().restore(lr),loaded.restore(lr))


def test_midpoint_supervision_is_halfway_in_moving_chart():
    cfg,m,_,hr,lr = example()
    terms = V2Objective(m,cfg)(lr,hr)
    src = m.source(lr, m.prepare_base(lr), m.lr_encoder(lr))
    endpoint = m.chart.inverse(m.details(hr,src.base),src.geo)
    expected = m.chart.decode((endpoint+src.center)/2,src.geo)[0]
    _,mid,_,v0,v1 = m.integrate(src,src.center)
    torch.testing.assert_close(terms['midpoint_nmse'],(mid-expected).square().mean())
    torch.testing.assert_close(terms['correction'],F.smooth_l1_loss(
        v1/2, endpoint-src.center-v0/2, beta=.25))
    assert terms['midpoint_nmse'] < terms['midpoint_endpoint_nmse']
    with pytest.raises(ValueError,match='fresh run'):
        cfg['train']['initial_ema']='forbidden.pt'
        validate_config(cfg)
