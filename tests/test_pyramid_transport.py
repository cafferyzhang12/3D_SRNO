"""Physical basis, correspondence, gradient and inference contracts for IXI."""
from pathlib import Path

import pytest
import torch
import yaml
from torch.nn import functional as F

from test_detail_transport import example
from tools.mri_public_reuse import apply_recipe
from vemgsbm.detail_transport import edge_terms
from vemgsbm.momentum.model import HaarXY
from vemgsbm.mri_v2 import V2Objective, make_model, validate_config
from vemgsbm.pyramid_transport import PyramidReadout, match_weights, matched_context, tissue_terms
from vemgsbm.runtime import build_models


def pyramid():
    cfg, _, stats, hr, lr = example()
    recipe = Path(__file__).resolve().parents[1]/'configs/mri_ixi_pyramid.yaml'
    apply_recipe(cfg, yaml.safe_load(recipe.read_bytes()), profile='pyramid')
    validate_config(cfg)
    model = make_model(cfg)
    model.set_band_statistics(stats)
    return cfg, model, stats, hr, lr


def test_physical_haar_subcells_are_orthogonal_and_keep_phase():
    readout = PyramidReadout(16)
    d = torch.randn(2, 15, 3, 5, 6)
    cells = readout.to_subcells(d)
    actual = HaarXY().decode(torch.cat((torch.zeros_like(d[:, :1]), d), 1))
    torch.testing.assert_close(cells[:, :1], 2*F.avg_pool3d(actual, (1, 2, 2)))
    torch.testing.assert_close(readout.from_subcells(cells), d)
    torch.testing.assert_close(cells.square().sum(), d.square().sum())
    fine = cells.clone()
    fine[:, 0] = 0
    torch.testing.assert_close(readout.from_subcells(fine)[:, (0, 3, 4)], torch.zeros_like(d[:, :3]))
    c = torch.zeros_like(d)
    c[:, (0, 3, 4)] = d[:, (0, 3, 4)]
    assert readout.to_subcells(c)[:, 1:].abs().max() < 1.e-6


def test_confidence_matches_translated_anatomy_and_rejects_missing_neighbors():
    torch.manual_seed(42)
    lr = torch.rand(1, 1, 2, 12, 12)
    lr[:, :, 1] = lr[:, :, 0].roll(1, -1)
    scale = torch.tensor(.03)
    left, right = match_weights(lr, scale)
    assert left[:, :, 0].count_nonzero() == right[:, :, 1].count_nonzero() == 0
    assert right[0, :, 0, 5, 5].argmax() == 5
    assert left[0, :, 1, 5, 6].argmax() == 3
    assert (left+right).sum(1).max() < 1
    state = torch.zeros_like(lr)
    state[:, :, 1, 5, 6] = 1
    match = matched_context(state, lr, scale)
    assert match[0, 0, 0, 5, 5] > .05
    torch.testing.assert_close(matched_context(state.flip(2), lr.flip(2), scale), match.flip(2))
    assert matched_context(state, lr[:, :, :1].expand_as(lr)*0 + torch.tensor(
        [0., 1.]).view(1, 1, 2, 1, 1), scale).abs().max() == 0
    assert matched_context(state[:, :, 1:], lr[:, :, 1:], scale).count_nonzero() == 0
    torch.testing.assert_close(matched_context(torch.ones_like(state), lr, scale), torch.zeros_like(state))


def test_tissue_and_z_supervision_do_not_smooth_actual_changes():
    ref = torch.zeros(1, 1, 5, 12, 12)
    ref[:, :, ::2] = .7
    scale = torch.tensor(.1)
    _, _, mask = edge_terms(ref, ref, scale, return_nonedge=True)
    assert torch.equal(mask, ref > 0)
    assert all(v == 0 for v in tissue_terms(ref, ref, scale, mask))
    assert tissue_terms(ref+.1, ref, scale, mask)[1] < 1.e-10
    assert tissue_terms(ref*0, ref, scale, mask)[1] > 0
    pred = ref.clone()
    pred[:, :, 0] += .1
    boundary = tissue_terms(pred, ref, scale, mask)[0]
    assert 0 < boundary < tissue_terms(pred.roll(2, 2), ref.roll(2, 2), scale, mask.roll(2, 2))[0]
    assert tissue_terms(pred, ref, scale, mask & False)[0] == 0


def test_pyramid_objective_is_the_deployed_model_with_real_midpoint_and_no_hr():
    cfg, model, stats, hr, lr = pyramid()
    objective = V2Objective(model, cfg)
    images = []
    hook = objective.reconstruction.register_forward_pre_hook(
        lambda _, args: images.append(args[0].detach()))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        terms = objective(lr, hr)
        with torch.no_grad():
            altered = objective(lr, 1-hr)
            actual = model.restore(lr)
    hook.remove()
    for image in images:
        torch.testing.assert_close(image, actual, atol=0, rtol=0)
    assert terms['tissue_nmse'] != altered['tissue_nmse']
    assert terms['z_nmse'] > 0 and terms['dc_violation'] < 2.e-5
    assert all(v.isfinite() for v in terms.values())
    terms['loss'].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)
    head = model.flow.pyramid
    for module in (head.coarse, head.fine, head.descriptor, model.chart, model.flow.corrector):
        assert sum(p.grad.norm() for p in module.parameters()) > 0
    checkpoint = dict(config=cfg, format_version=6, band_statistics=stats, evaluation_weights='ema',
                      ema_model=model.state_dict())
    loaded, _ = build_models(checkpoint, 'cpu')
    torch.testing.assert_close(model.eval().restore(lr), loaded.restore(lr))


def test_bounded_step_gain_and_physical_readout_gain_have_distinct_definitions():
    cfg, model, _, hr, lr = pyramid()
    terms = V2Objective(model, cfg)(lr, hr)
    source = model.source(lr, model.prepare_base(lr), model.lr_encoder(lr))
    detail, middle, _, _, _, midpoint, proposal = model.integrate(
        source, source.center, return_midpoint=True, return_proposal=True)
    bounded_mid = model.observation.project_bounded(midpoint[:1], lr[:1])
    end = model.restore(lr)[:1]
    target = model.details(hr, source.base)
    assert torch.autograd.grad(detail.square().mean(), middle)[0].norm() > 0
    torch.testing.assert_close(terms['bounded_step_gain'],
                               (bounded_mid-hr[:1]).square().mean()-(end-hr[:1]).square().mean())
    torch.testing.assert_close(terms['pyramid_gain'],
                               (proposal-target).square().mean()-(detail-target).square().mean())
    assert not terms['bounded_step_gain'].requires_grad


@pytest.mark.parametrize('section,key,value', [
    ('model', 'flow_width', 11), ('model', 'detail_transport', False),
    ('geometry', 'slabs_per_case', 0), ('detail_loss', 'z_nmse', -1.),
])
def test_invalid_pyramid_profile(section, key, value):
    cfg, *_ = pyramid()
    cfg[section][key] = value
    with pytest.raises(ValueError):
        validate_config(cfg)
