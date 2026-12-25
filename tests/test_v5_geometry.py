"""Cross-fitted bounded JetBridge charts and paired Haar detail supervision."""
import copy

import pytest
import torch

from vemgsbm.jetatlas import JetAtlasRegularizer
from vemgsbm.jetatlas_v5 import ProjectedJetAtlas, _regress


def fit_bank():
    torch.manual_seed(1042)
    rows = torch.randn(250, 135)
    ids = [f'case-{i // 50}' for i in range(len(rows))]
    settings = dict(estimator='jetbridge_v38', folds=5, centers=5, pca_dim=12, dim=3,
                    normal_rank=3, neighbors=48, query_chunk=7, loss_sites_per_patch=17,
                    lambda_tangent=.25, secant_weight=.25, complement_weight=.25)
    return JetAtlasRegularizer.fit_from_bank(rows, ids, settings), rows, ids


@pytest.fixture(scope='module')
def atlas():
    return fit_bank()[0]


def test_v5_train_folds_snapshot_and_rejected_mismatch(atlas):
    model, rows, ids = fit_bank()
    with pytest.raises(ValueError, match='TRAIN'):
        JetAtlasRegularizer.fit_from_bank(rows, ids, model.settings, split='val')
    rows[:50] += 1.e4
    changed = JetAtlasRegularizer.fit_from_bank(rows, ids, model.settings)
    fold = model.folds['case-0']
    for modules in ('pcas', 'atlases'):
        old, refit = [getattr(m, modules)[fold] for m in (atlas, changed)]
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value, refit.state_dict()[key], atol=0, rtol=0)
    saved = model.payload()
    assert saved['version'] == 5
    clone = JetAtlasRegularizer.from_payload(saved)
    clone.load_state_dict(model.state_dict(), strict=True)
    assert clone.diagnostics() == model.diagnostics()
    assert clone.diagnostics()['median_curvature_shrinkage'] < 1
    broken = copy.deepcopy(saved)
    broken['provenance']['fold_fit_cases'][str(fold)].append('case-0')
    with pytest.raises(ValueError, match='cross-fit'):
        JetAtlasRegularizer.from_payload(broken)
    with pytest.raises(ValueError, match='v5'):
        JetAtlasRegularizer.from_payload(dict(saved, version=2))


def test_hierarchical_fit_is_equivariant_and_preserves_affine_outputs():
    torch.manual_seed(103)
    z = torch.randn(128, 3, dtype=torch.double) * .3
    w = torch.rand(len(z), dtype=z.dtype).softmax(0)
    y = torch.randn(128, 6, dtype=z.dtype)
    y[:, -1] = 2 + z[:, 0] - .3 * z[:, 2]

    def regress(q):
        first, _, projection, coef, _, _, affine, design, *_ = _regress(q, y, w, 1, 9)
        return affine @ first + (design - affine @ projection) @ coef

    rot = torch.linalg.qr(torch.randn(3, 3, dtype=z.dtype)).Q
    fitted = regress(z)
    torch.testing.assert_close(fitted, regress(z @ rot), atol=1.e-10, rtol=1.e-10)
    torch.testing.assert_close(fitted[:, -1], y[:, -1], atol=1.e-7, rtol=1.e-7)


def test_bounded_jet_uses_deployed_curvature_for_noise_and_derivatives():
    torch.manual_seed(84)
    z = torch.randn(128, 2, dtype=torch.double)
    x = torch.cat((z, .15 * z.square(), .2 * torch.randn_like(z)), -1)
    options = dict(centers=4, intrinsic=2, neighbors=64, normal_rank=2,
                   blend_gamma=.5, seed=42, condition_limit=1.e8)
    pilot = ProjectedJetAtlas.fit(x, curvature_shrinkage_gamma=0., **options)
    atlas = ProjectedJetAtlas.fit(x, curvature_shrinkage_gamma=8., **options)
    assert atlas.supported.all() and (atlas.shrinkage < 1).all()
    torch.testing.assert_close(atlas.quadratic, pilot.quadratic * atlas.shrinkage[:, None, None, None])
    assert (atlas.normal_trace > pilot.normal_trace).any()
    ids = torch.tensor(0)
    q = torch.tensor([-.5, .7], dtype=x.dtype, requires_grad=True)
    value, jac, hess = atlas.decode_jet(ids, q)
    automatic = torch.autograd.functional.jacobian
    torch.testing.assert_close(jac, automatic(lambda u: atlas.decode_jet(ids, u)[0], q))
    torch.testing.assert_close(hess, automatic(lambda u: atlas.decode_jet(ids, u)[1], q))
    point = value.detach()[None]
    fast = atlas.query_projection_only(point)
    full = atlas.query_second_order(point, gn_steps=1)
    torch.testing.assert_close(fast['projection'], full['projection'])


def test_paired_chunking_amp_and_absent_router_gradients(atlas):
    torch.manual_seed(512)
    a, b, t = [torch.randn(3, 16, 2, 6, 7, requires_grad=True) for _ in range(3)]
    low = torch.rand(3, 1, 2, 6, 7)
    ids = ['case-0', 'case-2', 'case-0']
    large = JetAtlasRegularizer.from_payload(atlas.payload())
    large.settings['query_chunk'] = 512

    def run(model):
        torch.manual_seed(941)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            result = model(a, t, ids, low, final_prediction=b, final_fraction=.75, potential_bound=10.)
        grads = torch.autograd.grad(result['loss'], (a, b, *model.parameters(), t), allow_unused=True)
        assert grads[-1] is None
        assert all(g is not None and g.isfinite().all() for g in grads[:-1])
        for g in grads[:2]:
            assert g[:, 1:].norm() > 0 and not g[:, 0].count_nonzero()
        assert 0 < result['jet_confidence'] <= 1 and not result['jet_confidence'].requires_grad
        assert result['jet_secant'] > 0 and result['jet_query_sites'] == 51
        assert not result['jet_potential_raw'].requires_grad
        torch.testing.assert_close(result['loss'], .25 * result['jet_endpoint_loss'] + .75 * result['jet_final_loss'])
        return result, grads[:-1]

    batched, expected = run(large)
    chunked, actual = run(atlas)
    for name in batched:
        torch.testing.assert_close(batched[name], chunked[name], atol=2.e-6, rtol=2.e-5)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, atol=2.e-6, rtol=2.e-5)


def test_exact_off_sheet_output_is_stationary_and_anchor_is_fixed(atlas):
    torch.manual_seed(428)
    anchor, target = [torch.randn(1, 16, 2, 5, 5, requires_grad=True) for _ in range(2)]
    lr = torch.rand(1, 1, 2, 5, 5)
    for perturbation in (0., .2):
        final = (target.detach() + perturbation).requires_grad_()
        result = atlas(anchor, target, ['case-4'], lr, final_prediction=final, final_fraction=1.)
        ga, gf = torch.autograd.grad(result['loss'], (anchor, final))
        assert ga.count_nonzero() == 0
        if perturbation:
            assert result['jet_secant'] > 0 and gf.norm() > 0
        else:
            for name in ('jet_asym', 'jet_potential', 'jet_neighbor', 'jet_secant'):
                assert result[name] < 1.e-10
            assert gf.norm() < 1.e-9


def test_secant_uses_curvature_and_online_mode_does_not_consume_hr(atlas):
    torch.manual_seed(311)
    anchor, target, final = [torch.randn(1, 16, 1, 3, 4) for _ in range(3)]
    low = torch.rand(1, 1, 1, 3, 4)
    affine = JetAtlasRegularizer.from_payload(atlas.payload())
    for chart in affine.atlases:
        chart.quadratic.zero_()
    options = dict(final_prediction=final, final_fraction=1.)
    curved = atlas(anchor, target, ['case-1'], low, **options)
    linear = affine(anchor, target, ['case-1'], low, **options)
    assert abs(curved['jet_secant'] - linear['jet_secant']) > 1.e-6
    refined = atlas.inference_refine(final, low, tau_eb=.2)
    assert refined.isfinite().all() and refined[:, 0].equal(final[:, 0])
    assert (refined[:, 1:] - final[:, 1:]).norm() > 0
    drift = atlas.curvature_drift(final, low)
    assert drift.isfinite().all() and not drift[:, 0].count_nonzero()


def test_complement_preserves_details_and_degenerate_support_falls_back():
    rows = torch.zeros(128, 135)
    ids = [str(i % 2) for i in range(len(rows))]
    atlas = JetAtlasRegularizer.fit_from_bank(rows, ids, dict(
        estimator='jetbridge_v38', folds=2, centers=3, dim=2, pca_dim=5, normal_rank=2))
    assert atlas.diagnostics()['quadratic_support_fraction'] == 0.
    low = torch.zeros(1, 1, 1, 2, 2)
    high = torch.zeros(1, 16, 1, 2, 2)
    final = high.clone()
    final[:, -1] = .5
    result = atlas(high, high, ['0'], low, final_prediction=final.requires_grad_(), final_fraction=1.)
    assert result['jet_confidence'] == 0 and result['jet_asym'] > 0
    grad, = torch.autograd.grad(result['loss'], final)
    assert grad.isfinite().all() and grad[:, -1].norm() > 0
