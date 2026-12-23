"""Correction training, geometry gradient and inference share the same physical readout."""
from pathlib import Path

import pytest
import torch

from vemgsbm.jetatlas import JetAtlasRegularizer
from vemgsbm.mri_v2 import make_model, validate_config, V2Objective
from vemgsbm.mri_v2_train import midpoint_probe, training_stage_config
from vemgsbm.runtime import read_config


def experiment():
    torch.manual_seed(842)
    cfg = read_config(Path(__file__).resolve().parents[1]/'configs/mri_v4_isohat_bridge_jetatlas.yaml')
    cfg['model'].update(dim=8, groups=2, heads=2, window_sizes=[4, 8], use_overlap=[False, True],
                        bridge_width=8, gradient_checkpointing=1, refinement_chunk=2, refine_width=4)
    model = make_model(cfg)
    model.set_band_statistics(dict(mean=torch.linspace(-.02,.02,16), std=torch.linspace(.03,.1,16),
                                   state_mean=torch.full((16,),.002), state_std=torch.full((16,),.04)))
    low = torch.rand(4,1,2,8,8)
    high = (model.prepare_base(low)+.04*torch.randn(4,1,2,32,32)).clamp(0,1)
    return cfg, model, low, high


@pytest.mark.parametrize("stage", [1,2])
def test_whole_objective_warmup_and_final_refinement_gradients(stage):
    cfg,model,low,high = experiment()
    cfg = training_stage_config(cfg,stage)
    ids = [str(i) for i in range(5)]
    atlas = JetAtlasRegularizer.fit_from_bank(torch.randn(240,135),[s for s in ids for _ in range(48)],
          dict(folds=5, centers=4, dim=3, pca_dim=12, neighbors=32, loss_sites_per_patch=10))
    obj = V2Objective(model,cfg,atlas)
    obj.set_epoch(0)
    warm = obj(low,high,ids[:4])
    warm['loss'].backward()
    assert all(p.grad is not None for p in obj.parameters() if p.requires_grad)
    obj.zero_grad(set_to_none=True)
    obj.set_epoch(5)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        terms = obj(low,high,ids[:4])
    assert list(warm) == list(terms)
    assert terms['jet_final_loss'] > 0 and terms['jet_endpoint_loss'] > 0
    assert terms['correction_rms'] > 0 and terms['bridge_texture_ssim'] > 0
    torch.testing.assert_close(terms['bridge_raw_mse']/.04**2, terms['bridge_normalized_mse'])
    head = model.refinement.output.weight
    final_grad, = torch.autograd.grad(terms['jet_final_loss'],head,retain_graph=True)
    assert final_grad.norm() > 0
    terms['loss'].backward()
    for p in obj.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
    for p in (model.correction.weight, model.endpoint.weight, model.lr_encoder.stem.weight, head):
        assert p.grad.norm() > 0


def test_clean_second_step_has_exact_error_target_and_no_hr_leakage():
    cfg, model, low, high = experiment()
    cfg.update(atlas_weight=0.)
    cfg['train'].update(final_geometry_fraction=0.,sigma_train=0.)
    model.eval()
    obj = V2Objective(model,cfg)
    obj.set_epoch(5)
    captured = []
    handle = model.refinement.register_forward_hook(lambda _,args,out: captured.append(out.detach()))
    a = obj(low, high)
    obj(low,1-high)
    handle.remove()
    torch.testing.assert_close(captured[0],captured[1],atol=0,rtol=0)
    torch.testing.assert_close(captured[0][:2],model.restore(low[:2],steps=1),atol=2.e-6,rtol=2.e-5)
    torch.testing.assert_close(captured[0][2:],model.restore(low[2:],steps=2),atol=2.e-6,rtol=2.e-5)
    base = model.prepare_base(low)
    cond = model.lr_encoder(low)
    first,_ = model(model.zero_state(low,base),cond,0.)
    anchor = first[2:].detach()
    corrected,_,delta = model.correct_endpoint(anchor,anchor*.5,cond[2:])
    truth = model.normalize_state(model.codec.encode(high-base))[2:]
    torch.testing.assert_close(corrected,anchor+delta)
    eps = obj.reconstruction.epsilon
    torch.testing.assert_close(a['correction_loss'], ((delta-(truth-anchor)).square()+eps**2).sqrt().mean()-eps)
    grad = torch.autograd.grad(a['correction_loss'], model.endpoint.weight,allow_unused=True)[0]
    assert grad is None or grad.count_nonzero() == 0
    with torch.no_grad():
        model.correction.weight.zero_()
        model.correction.bias.zero_()
    endpoint,_,_ = model.correct_endpoint(anchor,torch.randn_like(anchor),cond[2:])
    torch.testing.assert_close(endpoint,anchor,rtol=0,atol=0)


def test_midpoint_intervention_changes_only_the_correction_input():
    cfg,model,low,high = experiment()
    model.eval()
    probe = midpoint_probe(model,low,high)
    for variant in ('zero','permuted'):
        assert probe[variant+'_delta_rms'] > 0 and probe[variant+'_image_rms'] > 0
    with torch.no_grad():
        model.state.weight.zero_()
    insensitive = midpoint_probe(model,low,high)
    for variant in ('zero','permuted'):
        assert insensitive[variant+'_image_rms'] == 0
    with pytest.raises(ValueError,match='two correction steps'):
        model.restore(low,steps=1,midpoint_override=torch.zeros_like)
    cfg['train']['final_geometry_fraction'] = 1.1
    with pytest.raises(ValueError,match='fraction'):
        validate_config(cfg)
