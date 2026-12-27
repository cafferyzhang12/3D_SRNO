"""Tests for the conditional chart, stochastic transport and V4 prior migration."""
import copy
from pathlib import Path

import pytest
import torch

from vemgsbm.hybrid import IsoHATBridge25D
from vemgsbm.mri_v2 import make_model, validate_config, V2Objective
from vemgsbm.mri_v2_train import initialize_from_ema, _optimizer, _optimizer_groups, geometry_contract
from vemgsbm.mri_v6 import fit_frame
from vemgsbm.runtime import read_config, fingerprint, build_models


def config():
    cfg = read_config(Path(__file__).resolve().parents[1] / 'configs/mri_v6_geometric_flow.yaml')
    cfg['model'].update(dim=8, groups=2, heads=2, window_size=4, window_sizes=[4, 4],
                        use_overlap=[False, True], bridge_width=8, refine_width=4, flow_width=12,
                        gradient_checkpointing=1, refinement_chunk=1, bridge_window_size=4)
    return cfg


def example():
    torch.manual_seed(21)
    cfg = config()
    m = make_model(cfg)
    stats = dict(mean=torch.randn(16)*.001, std=torch.ones(16)*.03, state_mean=torch.zeros(16),
                 state_std=torch.ones(16)*.03, observation_tolerance=1/255, identity=dict(split='train'))
    rows = torch.randn(400, 15)*.03
    rows[:, 8] += rows[:, 0].square()*10
    chart, report = fit_frame(rows, stats, 6, 24)
    assert report['sites'] == 400 and 0 < report['tangent_energy'] < 1
    stats.update(chart)
    m.set_band_statistics(stats)
    return cfg, m, stats, torch.rand(2, 1, 3, 8, 9)


def test_haar_chart_is_invertible_and_the_curvature_changes_the_path():
    _, m, _, lr = example()
    with torch.no_grad():
        m.chart.local.bias[15:27].uniform_(-.7, .7)
    s = m.source(lr, m.prepare_base(lr), m.lr_encoder(lr))
    geo = s.geo
    z = torch.randn_like(s.center)
    rotated = m.chart.rotate(z, geo)
    torch.testing.assert_close(rotated.square().sum(1), z.square().sum(1))
    h, bend = m.chart.decode(z, geo)
    torch.testing.assert_close(m.chart.inverse(h, geo), z, atol=2.e-6, rtol=1.e-5)
    # A straight line through the chart origin has non-zero normal acceleration.
    rev, _ = m.chart.decode(-z, geo)
    acceleration = .5*(h+rev) - geo.origin
    assert acceleration.norm() > .01
    torch.testing.assert_close(acceleration.norm(), bend.norm())
    assert (geo.origin[0]-geo.origin[1]).norm() > 0


def test_all_states_preserve_lr_and_only_ambiguous_axes_explore_freely():
    _, m, _, lr = example()
    m.eval()
    s = m.source(lr, m.prepare_base(lr), m.lr_encoder(lr))
    s.geo.uncertainty[:, :6] = 0.
    s.geo.uncertainty[:, 6:] = 1.
    start = m.sample_start(s, torch.Generator().manual_seed(23))
    noise = (start-s.center)/m.source_std
    assert .1 < noise[:, :6].std() < .14 and .94 < noise[:, 6:].std() < 1.06
    end, mid, _, v0, v1 = m.integrate(s, start)
    assert (v0-v1).norm() > 0 and v0[:, :6].abs().max() <= .36
    teacher = torch.lerp(start, torch.randn_like(start), .65)
    for detail in (m.chart.decode(start, s.geo)[0], m.chart.decode(teacher, s.geo)[0], mid, end):
        image = m.lift(s, detail)
        assert (m.observation.downsample(image)-lr).abs().max() <= m.observation_tolerance+1.e-6
        torch.testing.assert_close(m.details(image, s.base), detail, atol=1.e-5, rtol=1.e-5)
    image = m.restore(lr)
    torch.testing.assert_close(image, m.restore(lr, generator=torch.Generator().manual_seed(572)))
    assert not torch.equal(image, m.restore(lr, stochastic=True))
    assert image.min() >= 0 and image.max() <= 1
    assert (m.observation.downsample(image)-lr).abs().max() <= m.observation_tolerance+1.e-6


def test_bf16_full_supervision_no_teacher_in_deployed_path_or_dead_parameters():
    cfg, m, _, lr = example()
    objective = V2Objective(m, cfg)
    outputs = []
    handle = m.flow.register_forward_hook(lambda mod, args, out: outputs.append(out.detach().clone()))
    opt = _optimizer(_optimizer_groups(list(m.parameters()), cfg['train'], m), cfg['train'], lr.device)
    assert opt.param_groups[1]['lr'] == 3*cfg['train']['learning_rate']
    with torch.autocast('cpu', dtype=torch.bfloat16):
        terms = objective(lr, torch.rand(2, 1, 3, 32, 36))
        objective(lr, torch.zeros(2, 1, 3, 32, 36))
    handle.remove()
    assert len(outputs) == 6
    for i in range(2):
        torch.testing.assert_close(outputs[i], outputs[i+3], rtol=0, atol=0)
    assert not torch.equal(outputs[2], outputs[5])
    assert all(torch.isfinite(v) for v in terms.values()) and terms['dc_violation'] < 1.e-6
    terms['loss'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    for p in (m.chart.form_delta, m.chart.local.weight, m.chart.uncertainty.weight, m.flow.output[-1].weight):
        assert p.grad.norm() > 0
    opt.step()


def test_only_the_pinned_first_readout_is_migrated_and_new_chart_survives(tmp_path):
    cfg, m, stats, lr = example()
    params = {k:v for k,v in cfg['model'].items()
              if k not in ('architecture','tangent_dim','flow_width','source_std')}
    predecessor = IsoHATBridge25D(**params, residual_correction=True).eval()
    predecessor.set_band_statistics(stats)
    path = tmp_path / 'ema.pt'
    torch.save(dict(format_version=6, manifest_sha256='cohort', evaluation_weights='ema', epoch=3,
                    config=dict(data={}, base_interpolation='bicubic'), ema_model=predecessor.state_dict()), path)
    cfg['train'].update(initial_ema=str(path), initial_sha256=fingerprint(path))
    initialize_from_ema(m, cfg, 'cohort')
    m.eval()
    old = predecessor(predecessor.zero_state(lr, predecessor.prepare_base(lr)),
                      predecessor.lr_encoder(lr), 0., trusted_time=True)
    for prev, new in zip(old, m(m.lr_encoder(lr)), strict=True):
        torch.testing.assert_close(prev, new)
    torch.testing.assert_close(m.chart.frame, stats['frame'])
    assert not hasattr(m, 'correction') and not hasattr(m, 'state')
    loaded, _ = build_models(dict(config=cfg, format_version=6, evaluation_weights='ema',
                                  band_statistics=stats, ema_model=m.state_dict()), 'cpu')
    torch.testing.assert_close(m.restore(lr), loaded.restore(lr))
    with pytest.raises(ValueError, match='cohort'):
        initialize_from_ema(m, cfg, 'wrong')
    with pytest.raises(ValueError, match='frame'):
        m.set_band_statistics(dict(stats, frame=torch.ones(15, 15)))


def test_geometry_identity_and_evaluation_guard():
    cfg = config()
    changed = copy.deepcopy(cfg)
    changed['geometry']['sites_per_case'] += 1
    assert geometry_contract(cfg, 'a') != geometry_contract(changed, 'a')
    for key, field, value in [('train','main_only',False), ('sampling','solver','heun'),
                              ('model','detail_bridge',True), ('flow_loss','flow_matching',0)]:
        invalid = copy.deepcopy(cfg)
        invalid[key][field] = value
        with pytest.raises(ValueError):
            validate_config(invalid)
