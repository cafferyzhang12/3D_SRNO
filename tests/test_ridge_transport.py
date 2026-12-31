"""Contracts for continuous geometry, null correction and deployed IXI weights."""
from pathlib import Path

import pytest
import torch
import yaml

from test_phase_transport import phase
from tools.mri_public_reuse import apply_recipe
from vemgsbm.mri_v2 import V2Objective, make_model, validate_config
from vemgsbm.ridge_transport import (_interpolate_xy, _objective, image_jet, ridge_readout,
                                     steer_shift, taylor_step)
from vemgsbm.runtime import build_models


def ridge():
    cfg, _, stats, hr, lr = phase()
    recipe = Path(__file__).resolve().parents[1]/'configs/mri_ixi_ridge.yaml'
    apply_recipe(cfg, yaml.safe_load(recipe.read_bytes()), profile='ridge')
    validate_config(cfg)
    m = make_model(cfg)
    m.set_band_statistics(stats)
    return cfg, m, stats, hr, lr


def test_shift_is_exact_on_quadratic_including_mixed_curvature():
    y, x = torch.meshgrid(torch.arange(12.).double(), torch.arange(16.).double(), indexing='ij')
    x, y = x[None, None, None], y[None, None, None]
    def surface(x, y):
        return .2*x-.4*y+.1*x.square()-.8*x*y+.5*y.square()
    dx, dy = .35*torch.sin(x), -.29*torch.cos(y)
    step = taylor_step(image_jet(surface(x, y)), dx, dy)
    expected = surface(x+dx, y+dy)-surface(x, y)
    torch.testing.assert_close(step[..., 1:-1, 1:-1], expected[..., 1:-1, 1:-1])
    assert not taylor_step(image_jet(x*0), dx, dy).count_nonzero()


def test_xy_blending_is_center_aligned_and_never_mixes_unrelated_planes():
    x = torch.zeros(1, 1, 2, 2, 2)
    x[:, :, 0, 0, 0] = 1.
    y = _interpolate_xy(x, 2)
    assert y[0, 0, 0, 1, 1] == .75**2 and y[0, 0, 0, 2, 2] == .25**2
    assert y[0, 0, 0, 0, 0] == 1 and y[0, 0, 0, -1, -1] == 0
    assert not y[:, :, 1].count_nonzero()


def test_steering_depends_on_normal_axis_and_is_subpixel_bounded():
    x = torch.ones(1, 1, 1, 8, 8)
    y = torch.rand_like(x)
    angle = 6*y
    direction = torch.cat((angle.cos(), angle.sin()), 1)
    scale = torch.tensor(.03)
    dx, dy = steer_shift(x, x, x, y, direction, scale)
    assert (dx.square()+dy.square()).sqrt().max() < .75
    reverse = steer_shift(x, x, -x, -y, direction, scale)
    torch.testing.assert_close((dx, dy), reverse)
    a = steer_shift(x, x, x*0, x*0, torch.cat((x, x*0), 1), scale)
    b = steer_shift(x, x, x*0, x*0, torch.cat((-x, x*0), 1), scale)
    assert (a[0] > b[0]).all() and (a[1] < b[1]).all()


def test_signed_weak_texture_and_crossing_windows():
    scale = torch.tensor(.03)
    ref = torch.zeros(1, 1, 2, 16, 16)
    ref[..., ::2, ::2] = .004
    def scores(pred, truth=ref):
        return _objective(pred, truth, truth, truth*0, scale, .4*scale)
    assert all(v == 0 for v in scores(ref))
    assert all(v == 0 for v in scores(ref*0, ref*0))
    assert scores(-ref)[1] > scores(ref*0)[1] > 0
    assert scores(2*ref)[1] > 0 and scores(2*ref)[2] > 0
    # Identical vertical step, differently positioned relative to LR cells.
    steps = []
    for start in (6, 8):
        pred = torch.zeros_like(ref)
        pred[..., start:] = .01
        steps.append(scores(pred, ref*0)[2])
    torch.testing.assert_close(steps[1], steps[0]*1.5)


def test_ridge_keeps_observation_and_uses_texture_and_chart():
    _, m, _, _, lr = ridge()
    with torch.no_grad():
        enc = m.lr_encoder(lr)
        src = m.source(lr, m.prepare_base(lr), enc)
        assert src.texture.shape == (2, 4, 3, 32, 32)
        # Excite the quadratic chart away from the near-zero cold start.
        detail = m.integrate(src, src.center)[0]
        detail[:, :m.chart.dim] += .25
        image, _, prior, normal = m.final_readout(src, detail, enc, diagnostics=True)
        assert normal.abs().max() < .75 and (image-prior).norm() > 0
        torch.testing.assert_close(m.observation.linear(image), m.observation.linear(prior),
                                   atol=5.e-7, rtol=0)
        src.texture.zero_()
        other, _ = ridge_readout(m, src, enc, detail, prior)
        assert (image-other).abs().max() > 1.e-7
        m.chart.form_delta.add_(.2)
        perturbed, _ = ridge_readout(m, src, enc, detail, prior)
        assert (other-perturbed).abs().max() > 1.e-7
        src.lr.zero_()
        blank, shift = ridge_readout(m, src, enc, detail, prior)
        torch.testing.assert_close(blank, prior, rtol=0, atol=0)
        assert not shift.count_nonzero()


def test_deployed_ridge_no_hr_leakage_bounded_gains_and_checkpoint_loading():
    cfg, m, stats, hr, lr = ridge()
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
    assert terms['ridge_vector'] != other['ridge_vector']
    assert terms['ridge_alignment'] != other['ridge_alignment']
    assert not terms['ridge_mse_gain'].requires_grad
    torch.testing.assert_close(terms['phase_prior_mse']-terms['phase_mse_gain'], terms['ridge_prior_mse'])
    torch.testing.assert_close(terms['ridge_prior_mse']-terms['ridge_mse_gain'],
                               (actual[:1]-hr[:1]).square().mean())
    saved = dict(config=cfg, format_version=6, band_statistics=stats, evaluation_weights='ema',
                 ema_model=m.state_dict())
    loaded, _ = build_models(saved, 'cpu')
    torch.testing.assert_close(m.eval().restore(lr), loaded.restore(lr))


@pytest.mark.parametrize('mode', [True, 'refinement_only'])
def test_all_gradients_through_checkpointed_features_and_normal_motion(mode):
    cfg, m, _, hr, lr = ridge()
    m.set_gradient_checkpointing(mode)
    m.refinement_chunk = 1
    terms = V2Objective(m, cfg)(lr, hr)
    assert all(v.isfinite() for v in terms.values())
    terms['loss'].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters() if p.requires_grad)
    branch = m.flow.pyramid.ridge
    for module in (branch.embed, branch.local, m.refinement.texture, m.chart, m.flow.pyramid.phase):
        assert sum(p.grad.norm() for p in module.parameters()) > 0
    assert all(part.norm() > 0 for part in branch.readout.weight.grad.chunk(3, 0))


@pytest.mark.parametrize('section,key,value', [
    ('model', 'phase_transport', False), ('model', 'ridge_transport', 1),
    ('detail_loss', 'ridge_alignment', 0.), ('detail_loss', 'ridge_detail', float('inf')),
])
def test_invalid_ridge_profile(section, key, value):
    cfg, *_ = ridge()
    cfg[section][key] = value
    with pytest.raises(ValueError):
        validate_config(cfg)
