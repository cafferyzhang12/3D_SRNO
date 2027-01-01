"""Verify the packed readout, self-similarity and foreground risk contracts."""
from pathlib import Path

import pytest
import torch
import yaml

from test_ridge_transport import ridge
from tools.mri_public_reuse import apply_recipe
from vemgsbm.mri_v2 import V2Objective, make_model, validate_config
from vemgsbm.phase_transport import _phase_objective
from vemgsbm.ridge_transport import _objective
from vemgsbm.runtime import build_models
from vemgsbm.weave_transport import confidence, regional_terms, retrieve


RECIPE = Path(__file__).resolve().parents[1]/'configs/mri_ixi_weave.yaml'


def weave():
    cfg, _, stats, hr, lr = ridge()
    apply_recipe(cfg, yaml.safe_load(RECIPE.read_bytes()), profile='weave')
    validate_config(cfg)
    model = make_model(cfg)
    model.set_band_statistics(stats)
    return cfg, model, stats, hr, lr


def test_recipe_locks_protocol_and_parent():
    changes = yaml.safe_load(RECIPE.read_bytes())
    with pytest.raises(ValueError, match='ridge transport run'):
        apply_recipe({'model': {'phase_transport': True}}, changes, profile='weave')
    cfg, _, _, _, _ = ridge()
    with pytest.raises(ValueError, match='both regional'):
        apply_recipe(cfg, dict(changes, detail_loss={'region_balance': 1.}), profile='weave')
    with pytest.raises(ValueError, match='Forbidden'):
        apply_recipe(cfg, dict(changes, data={'scale': 2}), profile='weave')
    with pytest.raises(ValueError, match='profile'):
        apply_recipe(cfg, changes, profile='ridge')
    apply_recipe(cfg, changes, profile='weave')
    cfg['model']['ridge_transport'] = False
    with pytest.raises(ValueError, match='Weave'):
        validate_config(cfg)


def test_confidence_is_sign_invariant_responds_to_evidence_and_cannot_be_gamed():
    a = torch.ones(1, 1, 1, 8, 8, requires_grad=True)
    orient = torch.cat((a, 0*a), 1)
    scale = torch.tensor(.03)
    aligned = confidence(a, 0*a, orient, scale)
    assert not aligned.requires_grad
    assert (aligned <= 1).all() and (aligned > .99).all()
    torch.testing.assert_close(aligned, confidence(-a, 0*a, orient, scale))
    assert (aligned > confidence(0*a, a, orient, scale)).all()
    assert (confidence(.001*a, 0*a, orient, scale) < .01).all()
    assert not confidence(a*0, a*0, orient, scale).count_nonzero()


@pytest.mark.parametrize('size', [(8, 12), (7, 9)])
def test_retrieval_excludes_self_blank_banks_and_other_planes(size):
    q = torch.zeros(2, 16, *size)
    values = torch.zeros(2, 15, *size)
    support = torch.ones(2, 1, *size)
    values[0, 0, 6, 6] = 1.
    result = retrieve(q, values, support)
    assert not result[1, :-1].count_nonzero()
    assert result[0, 0, 0, 0] > 0 and result[0, 0, 6, 6] == 0
    assert not result[0, 0, 1:4].count_nonzero()
    q[0, 0, 0, 0] = q[0, 0, 6, 6] = 1.
    assert retrieve(q, values, support)[0, 0, 0, 0] > result[0, 0, 0, 0]
    support[0, 0, 6, 6] = 0.
    assert not retrieve(q, values, support)[:, :-1].count_nonzero()
    assert not retrieve(q, values, 0*support).count_nonzero()


def test_interior_loss_penalizes_wrong_sign_extra_detail_and_regional_regression():
    y = torch.full((1, 1, 2, 16, 16), .3)
    y[..., ::2, ::2] += .004
    base = y.clone().fill_(.3)
    floor = torch.tensor(.008)
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[..., :2] = False
    def losses(pred):
        return regional_terms(pred, y, base, mask, floor)
    assert all(v == 0 for v in losses(y))
    assert losses(2*base-y)[0] > losses(base)[0] > 0
    assert losses(2*y-base)[0] > 0
    assert losses(y+.003*(~mask))[1] > 0 and losses(y+.003*mask)[1] > 0
    blank = torch.zeros_like(y, requires_grad=True)
    zero = sum(regional_terms(blank, blank.detach(), blank.detach(), mask & False, floor))
    zero.backward()
    assert zero == 0 and blank.grad.isfinite().all()


def test_shared_windows_match_original_objectives_and_gradients():
    pred = torch.rand(2, 1, 3, 32, 28, requires_grad=True)
    target, prior, normal = torch.rand_like(pred), torch.rand_like(pred), torch.rand_like(pred)
    scale = torch.tensor(.03)
    args = (pred, target, prior, normal, scale, .35*scale)
    separate = _objective(*args) + _phase_objective(pred, target, scale)
    joint = _objective(*args, include_phase=True)
    torch.testing.assert_close(joint, separate)
    torch.testing.assert_close(torch.autograd.grad(sum(joint), pred), torch.autograd.grad(sum(separate), pred))


@pytest.mark.parametrize('mode', [True, 'refinement_only'])
def test_full_gradient_and_bounded_probe_accounting(mode):
    cfg, m, stats, hr, lr = weave()
    m.set_gradient_checkpointing(mode)
    objective = V2Objective(m, cfg)
    images = []
    hook = objective.reconstruction.register_forward_pre_hook(lambda _, a: images.append(a[0].detach()))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        terms = objective(lr, hr)
        with torch.no_grad():
            other = objective(lr, 1-hr)
            restored = m.restore(lr)
    hook.remove()
    for x in images:
        torch.testing.assert_close(x, restored, atol=0, rtol=0)
    assert terms['interior_detail'] != other['interior_detail']
    assert all(v.isfinite() for v in terms.values())
    for first, second in [('phase', 'ridge'), ('ridge', 'tissue')]:
        torch.testing.assert_close(terms[first+'_prior_mse']-terms[first+'_mse_gain'],
                                   terms[second+'_prior_mse'])
    assert not terms['interior_mse_gain'].requires_grad
    torch.testing.assert_close(terms['tissue_prior_mse']-terms['tissue_mse_gain'],
                               (restored[:1]-hr[:1]).square().mean())
    terms['loss'].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters() if p.requires_grad)
    heads = m.flow.pyramid
    assert heads.tissue.encode.weight.grad[:16].norm() > 0
    for layer in (heads.phase.head, heads.ridge, heads.tissue.decode[-1], m.refinement.texture):
        assert layer.weight.grad.norm() > 0
    with torch.no_grad():
        enc = m.lr_encoder(lr)
        src = m.source(lr, m.prepare_base(lr), enc)
        detail = m.integrate(src, src.center)[0]
        result, before = m.final_readout(src, detail, enc)
        assert (before-result).norm() > 0
        torch.testing.assert_close(m.observation.linear(result), m.observation.linear(before),
                                   rtol=0, atol=5.e-7)
        src.lr.zero_()
        result, before = m.final_readout(src, detail, enc)
        torch.testing.assert_close(result, before, rtol=0, atol=0)
    saved = dict(config=cfg, format_version=6, band_statistics=stats, evaluation_weights='ema',
                 ema_model=m.state_dict())
    loaded, _ = build_models(saved, 'cpu')
    torch.testing.assert_close(m.eval().restore(lr), loaded.restore(lr))
