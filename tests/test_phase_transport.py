"""Overlapping Haar synthesis, LR feasibility and deployed IXI readout."""
from pathlib import Path

import pytest
import torch
import yaml

from test_pyramid_transport import pyramid
from tools.mri_public_reuse import apply_recipe
from vemgsbm.mri_v2 import V2Objective, make_model, validate_config
from vemgsbm.phase_transport import (_pack, _phase_objective, _unpack, null_update,
                                     overlap_adjoint, window_details)
from vemgsbm.runtime import build_models


def phase():
    cfg, _, stats, hr, lr = pyramid()
    recipe = Path(__file__).resolve().parents[1]/'configs/mri_ixi_phase.yaml'
    apply_recipe(cfg, yaml.safe_load(recipe.read_bytes()), profile='phase')
    validate_config(cfg)
    model = make_model(cfg)
    model.set_band_statistics(stats)
    return cfg, model, stats, hr, lr


def test_every_window_origin_is_preserved_and_synthesis_is_the_adjoint():
    x = torch.randn(2, 1, 3, 16, 18, dtype=torch.double)
    w = window_details(x)
    assert tuple(_pack(w).shape) == (2, 12, 3, 8, 9)
    torch.testing.assert_close(_unpack(_pack(w))[..., :-1, :-1], w)
    y = torch.randn_like(w)
    torch.testing.assert_close((w*y).sum(), (x*overlap_adjoint(y)).sum())
    torch.testing.assert_close(overlap_adjoint(y).sum((-1, -2)), torch.zeros_like(x[..., 0, 0]))
    assert not window_details(torch.ones_like(x)).count_nonzero()
    y.zero_()
    y[0, 2, 0, 0, 0] = 2
    impulse = overlap_adjoint(y)
    assert impulse.count_nonzero() == 4
    assert impulse[0, 0, 0, :2, :2].tolist() == [[1., -1.], [-1., 1.]]


def test_phase_head_uses_direction_rejects_blank_and_keeps_filtered_lr():
    _, m, _, hr, lr = phase()
    enc = m.lr_encoder(lr)
    source = m.source(lr, m.prepare_base(lr), enc)
    chart = source.geo.structure
    rotated = chart.clone()
    rotated[:, 5:7] *= -1
    branch = m.flow.pyramid.phase
    with torch.autocast('cpu', dtype=torch.bfloat16):
        args = (source.base, enc, source.geo.context)
        raw = branch(*args, chart, lr, m.scale)
        assert not branch(*args, chart, lr*0, m.scale).count_nonzero()
        assert not torch.equal(raw, branch(*args, rotated, lr, m.scale))
        dx = null_update(m.observation, raw)
        assert dx.dtype == torch.float32 and dx.norm() > 0
    assert m.observation.linear(dx).abs().max() < 1.e-8
    torch.testing.assert_close(m.observation.linear(hr+dx), m.observation.linear(hr),
                               rtol=0, atol=4.e-7)
    dx.square().mean().backward()
    assert branch.head.weight.grad.norm() > 0


def test_target_signed_transfer_penalizes_blur_and_gives_no_credit_for_unrelated_energy():
    # Horizontal and vertical ramps have disjoint signed Haar channels.
    ramp = torch.arange(12.).reshape(1, 1, 1, 1, 12).expand(1, 1, 1, 12, 12)
    scale = torch.tensor(1.)
    def loss(x):
        return _phase_objective(x, ramp, scale)
    assert all(v == 0 for v in loss(ramp))
    assert all(v == 0 for v in _phase_objective(ramp*0, ramp*0, scale))
    blurred = loss(.5*ramp)
    assert all(v > 0 for v in blurred)
    noisy = loss(.5*ramp+ramp.transpose(-1, -2))
    assert noisy[0] > blurred[0]
    torch.testing.assert_close(noisy[1], blurred[1])
    assert loss(-ramp)[1] > blurred[1]
    assert loss(2*ramp)[0] > 0


def test_phase_supervision_uses_exact_inference_and_does_not_leak_hr():
    cfg, m, stats, hr, lr = phase()
    objective = V2Objective(m, cfg)
    images = []
    hook = objective.reconstruction.register_forward_pre_hook(
        lambda _, args: images.append(args[0].detach()))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        terms = objective(lr, hr)
        with torch.no_grad():
            other = objective(lr, 1-hr)
            actual = m.restore(lr)
    hook.remove()
    for image in images:
        torch.testing.assert_close(image, actual, atol=0, rtol=0)
    assert terms['texture_energy'] != other['texture_energy']
    assert all(v.isfinite() for v in terms.values())
    assert not terms['phase_mse_gain'].requires_grad
    torch.testing.assert_close(terms['phase_prior_mse']-terms['phase_mse_gain'],
                               (actual[:1]-hr[:1]).square().mean())
    terms['loss'].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters() if p.requires_grad)
    phase_head = m.flow.pyramid.phase
    for module in (phase_head.skip, phase_head.mixer, phase_head.head, m.chart, m.flow.corrector):
        assert sum(p.grad.norm() for p in module.parameters()) > 0
    saved = dict(config=cfg, format_version=6, band_statistics=stats, evaluation_weights='ema',
                 ema_model=m.state_dict())
    loaded, _ = build_models(saved, 'cpu')
    torch.testing.assert_close(m.eval().restore(lr), loaded.restore(lr))


def test_chunked_recomputation_matches_full_batch():
    from vemgsbm.phase_transport import phase_readout
    _, m, _, hr, lr = phase()
    with torch.no_grad():
        condition = m.lr_encoder(lr)
        source = m.source(lr, m.prepare_base(lr), condition)
        lifted = m.lift(source, m.integrate(source, source.center)[0])
    # Compare the same input and gradient at the readout, before the
    # discontinuous per-plane choice between bounded projection candidates.
    def step():
        m.zero_grad(set_to_none=True)
        image = phase_readout(m, source, condition, lifted)
        ((image-hr)/m.scale).square().mean().backward()
        return image.detach(), m.flow.pyramid.phase.head.weight.grad.clone()
    base, grad = step()
    m.set_gradient_checkpointing('refinement_only')
    m.refinement_chunk = 1
    chunked, other = step()
    torch.testing.assert_close(chunked, base, atol=2.e-7, rtol=0)
    torch.testing.assert_close(other, grad, atol=2.e-6, rtol=2.e-4)


@pytest.mark.parametrize('section,key,value', [
    ('model', 'pyramid_transport', False), ('model', 'observation_model', 'box4'),
    ('model', 'phase_transport', 1), ('detail_loss', 'phase_gradient', 0.),
    ('detail_loss', 'dc_excess', float('nan')),
])
def test_invalid_phase_profile(section, key, value):
    cfg, *_ = phase()
    cfg[section][key] = value
    with pytest.raises(ValueError):
        validate_config(cfg)
