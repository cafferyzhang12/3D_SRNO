from pathlib import Path

import pytest
import torch

from vemgsbm.hybrid import phase_detail
from vemgsbm.jetatlas import JetAtlasRegularizer
from vemgsbm.mri_v2 import V2Objective, make_model, validate_config
from vemgsbm.mri_v2_train import initialize_from_ema, midpoint_probe, training_stage_config
from vemgsbm.mri_v5 import curvature_probe, pinned_detail_state
from vemgsbm.runtime import fingerprint, read_config


def experiment():
    torch.manual_seed(148)
    cfg = read_config(Path(__file__).resolve().parents[1]/'configs/mri_v5_detail_jetbridge.yaml')
    cfg['model'].update(dim=8, groups=2, heads=2, window_sizes=[4, 8], use_overlap=[False, True],
                        bridge_width=8, gradient_checkpointing=1, refinement_chunk=2, refine_width=4)
    model = make_model(cfg)
    model.set_band_statistics(dict(mean=torch.linspace(-.02,.02,16), std=torch.linspace(.03,.1,16),
                                   state_mean=torch.full((16,),.002),state_std=torch.full((16,),.04)))
    low = torch.rand(4,1,2,8,8)
    high = (model.prepare_base(low)+.04*torch.randn(4,1,2,32,32)).clamp(0,1)
    return cfg, model, low, high


def test_bridge_marginals_are_pinned_and_only_have_detail_noise():
    target = torch.randn(3,16,2,4,4)
    noise = torch.randn_like(target)
    state = pinned_detail_state(target,torch.tensor([0.,.5,1.]),.5,noise)
    torch.testing.assert_close(state.mean(1), torch.zeros_like(state[:,0]),atol=2.e-7,rtol=0)
    assert state[0].count_nonzero() == 0
    torch.testing.assert_close(state[1],(.5*phase_detail(target)+.25*phase_detail(noise))[1])
    torch.testing.assert_close(state[2],phase_detail(target)[2])


def test_first_refined_skip_keeps_all_xy_cell_means_even_under_intervention():
    _, model, low, high = experiment()
    model.eval()
    first = model.restore(low, steps=1)
    clean = model.restore(low, steps=2)
    ablated = model.restore(low, steps=2,midpoint_override=torch.zeros_like)
    for result in (clean,ablated):
        assert (result-first).abs().max() > 1.e-6
        assert model.codec.encode(result-first).mean(1).abs().max() < 1.e-7
    probe = midpoint_probe(model,low,high)
    assert probe['permuted_image_rms'] > 0 and probe['zero_delta_rms'] > 0
    assert probe['clean_image_mse'] == pytest.approx(float((clean.detach()-high).square().mean()))
    with torch.no_grad():
        model.correction.weight.zero_()
        model.correction.bias.fill_(3.)
    torch.testing.assert_close(model.restore(low,steps=2),first)


def test_student_has_no_hr_path_and_matches_deployment():
    cfg, model, low, high = experiment()
    cfg.update(atlas_weight=0.)
    cfg['train'].update(final_geometry_fraction=0.)
    obj = V2Objective(model,cfg)
    images = []
    hook = obj.reconstruction.register_forward_pre_hook(lambda m,args: images.append(args[0].detach()))
    a, b = obj(low,high), obj(low,1-high)
    hook.remove()
    assert a['pinned_drift'] != b['pinned_drift']
    torch.testing.assert_close(images[0],images[1],rtol=0,atol=0)
    grad = torch.autograd.grad(a['correction_loss'], model.endpoint.weight,allow_unused=True)[0]
    assert grad is None or not grad.count_nonzero()
    model.eval()
    torch.testing.assert_close(images[0],model.restore(low,steps=2),rtol=1.e-5,atol=1.e-6)
    base = model.prepare_base(low)
    def ac(x):
        return phase_detail(model.normalize_state(model.codec.encode(x-base)))
    torch.testing.assert_close(a['correction_loss'],(ac(images[0])-ac(high)).square().mean())
    assert not obj(low,high)['pinned_drift']


@pytest.mark.parametrize('stage',[1,2])
def test_real_paired_jet_and_controller_gradients(stage):
    cfg,model,low,high = experiment()
    cfg = training_stage_config(cfg,stage)
    cfg['jetatlas'].update(centers=4,dim=3,pca_dim=12,normal_rank=4,neighbors=32,loss_sites_per_patch=10)
    ids = [str(i) for i in range(5)]
    atlas = JetAtlasRegularizer.fit_from_bank(torch.randn(240,135),[s for s in ids for _ in range(48)],
                                              cfg['jetatlas'],lr_features=torch.randn(240,9))
    obj = V2Objective(model,cfg,atlas)
    warm = obj(low,high,ids[:4])
    warm['loss'].backward()
    assert all(p.grad is not None for p in obj.parameters() if p.requires_grad)
    obj.zero_grad(set_to_none=True)
    obj.set_epoch(2)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        terms = obj(low,high,ids[:4])
    assert list(warm) == list(terms)
    for name in ('bridge_detail_nmse','bridge_texture_contrast','jet_secant','pinned_drift',
                 'jet_final_loss','jet_endpoint_loss'):
        assert terms[name] > 0
    assert terms['dc_leakage'] < 1.e-6
    head, correction = model.refinement.output.weight, model.correction.weight
    for term, params in [('jet_final_loss',(head,correction)),('jet_secant',(correction,)),
                         ('pinned_drift',(model.detail_lift.mix.weight,))]:
        gradients = torch.autograd.grad(terms[term],params,retain_graph=True)
        assert all(g.isfinite().all() and g.norm() > 0 for g in gradients)
    terms['loss'].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in obj.parameters() if p.requires_grad)
    rng = torch.get_rng_state()
    report = curvature_probe(model.eval(),atlas,cfg,low,high,ids[:4])
    assert torch.equal(torch.get_rng_state(),rng)
    assert report['curved_gradient_norm'] > 0 and report['curvature_change_ratio'] > 0
    assert report['cosine_with_detail_mse'] > 0
    for fold in atlas.atlases:
        fold.quadratic.zero_()
    assert curvature_probe(model,atlas,cfg,low,high,ids[:4])['curvature_change_ratio'] == 0


def test_only_val_ema_is_copied_and_data_and_scales_are_checked(tmp_path):
    cfg,model,_,_ = experiment()
    old = {k:v for k,v in model.state_dict().items() if not k.startswith('detail_lift.')}
    old['endpoint.bias'] = torch.full_like(old['endpoint.bias'],.5)
    src = tmp_path/'source.pt'
    torch.save(dict(format_version=6,ema_model=old,epoch=30,evaluation_weights='ema',
                    manifest_sha256='cohort',config={'data':{},'base_interpolation':'bicubic'}),src)
    cfg['train']['initial_ema'] = str(src)
    with pytest.raises(ValueError,match='checksum'):
        initialize_from_ema(model,cfg,'cohort')
    cfg['train']['initial_sha256'] = fingerprint(src)
    with pytest.raises(ValueError,match='cohort'):
        initialize_from_ema(model,cfg,'changed')
    lift = model.detail_lift.mix.weight.detach().clone()
    initialize_from_ema(model,cfg,'cohort')
    torch.testing.assert_close(model.endpoint.bias,old['endpoint.bias'])
    torch.testing.assert_close(model.detail_lift.mix.weight,lift)
    model.state_std.mul_(2)
    with pytest.raises(ValueError,match='scales'):
        initialize_from_ema(model,cfg,'cohort')
    cfg['train']['sigma_train'] = 0
    with pytest.raises(ValueError,match='Pinned'):
        validate_config(cfg)
