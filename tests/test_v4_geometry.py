"""Post-refinement geometry must supervise the actual SR output."""
import pytest
import torch

from vemgsbm.hybrid import IsoHATBridge25D
from vemgsbm.jetatlas import JetAtlasRegularizer, SCJetAtlas, hf_patches


@pytest.fixture(scope="module")
def atlas():
    torch.manual_seed(254)
    coeff = torch.randn(5, 16, 2, 6, 6)
    rows = hf_patches(coeff)
    cases = [f"case-{i}" for i in range(5) for _ in range(72)]
    return JetAtlasRegularizer.fit_from_bank(rows, cases, dict(
        centers=8, intrinsic=3, projection_dim=12, normal_rank=3, neighbors=48, lr_dim=9,
        folds=5, query_sites=17, potential_weight=.02, router_weight=.05))


@pytest.mark.parametrize("fraction", [.75, 1.])
def test_paired_readouts_share_sampling_teacher_and_match_independent_gradients(atlas, monkeypatch, fraction):
    torch.manual_seed(876)
    cases = ["case-0", "case-2", "case-0"]
    target = torch.randn(3, 16, 2, 6, 6, requires_grad=True)
    endpoint, final, state = [torch.randn_like(target, requires_grad=True) for _ in range(3)]
    lr = torch.rand(3, 1, 2, 6, 6, requires_grad=True)
    reference = torch.rand(3, 1, 2, 24, 24, requires_grad=True)
    kwargs = dict(lr_features=lr, reference=reference, potential_bound=10.)
    torch.manual_seed(928)
    first = atlas(endpoint, target, cases, state=state, **kwargs)
    torch.manual_seed(928)
    second = atlas(final, target, cases, **kwargs)

    teachers, samplings = [], []
    distribution = SCJetAtlas.distribution
    sample = atlas._sample_sites

    def record_teacher(model, value):
        teachers.append(len(value))
        return distribution(model, value)

    def record_sites(*args):
        samplings.append(1)
        return sample(*args)

    monkeypatch.setattr(SCJetAtlas, "distribution", record_teacher)
    monkeypatch.setattr(atlas, "_sample_sites", record_sites)
    torch.manual_seed(928)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = atlas(endpoint, target, cases, state=state, final_prediction=final,
                       final_fraction=fraction, **kwargs)
    assert samplings == [1]
    assert sorted(teachers) == [17, 34]
    assert result["jet_query_sites"] == 51
    assert set(result) == set(first) | {"jet_endpoint_loss", "jet_final_loss"}
    torch.testing.assert_close(result["jet_endpoint_loss"], first["loss"])
    torch.testing.assert_close(result["jet_final_loss"], second["loss"])
    for key in first:
        torch.testing.assert_close(result[key], (1-fraction)*first[key] + fraction*second[key])
    assert not result["jet_potential_raw"].requires_grad
    params = (endpoint, final, state, lr, *atlas.routers.parameters())
    expected = torch.autograd.grad((1-fraction)*first["loss"] + fraction*second["loss"], params)
    actual = torch.autograd.grad(result["loss"], (*params, target, reference), allow_unused=True)
    assert actual[-2:] == (None, None)
    for value, baseline in zip(actual[:-2], expected, strict=True):
        torch.testing.assert_close(value, baseline, rtol=2.e-5, atol=1.e-6)
    assert actual[1][:, 1:].norm() > 0 and actual[1][:, :1].count_nonzero() == 0
    if fraction == 1.:
        assert actual[0].count_nonzero() == actual[2].count_nonzero() == 0


def test_geometry_reaches_pixel_refinement_via_final_haar_residual(atlas):
    torch.manual_seed(64)
    model = IsoHATBridge25D(dim=8, groups=1, window_size=4, heads=2, refine_width=4,
                            bridge_width=8, gradient_checkpointing=False)
    model.set_band_statistics(dict(mean=torch.linspace(-.01, .01, 16), std=torch.linspace(.01, .05, 16),
                                   state_mean=torch.zeros(16), state_std=torch.full((16,), .04)))
    lr = torch.rand(2, 1, 2, 6, 6)
    base = model.prepare_base(lr)
    condition = model.lr_encoder(lr)
    endpoint, features = model(model.zero_state(lr, base), condition, .5)
    sr = model.decode_prediction(endpoint, base, condition, bridge_features=features)
    final = model.normalize_haar(model.atlas_codec.encode(sr - base))
    prediction = model.to_atlas_coefficients(endpoint)
    target = torch.randn_like(prediction)
    cases = ["case-0", "case-1"]
    head = model.refinement.output.weight
    old = atlas(prediction, target, cases, lr, final_prediction=final, final_fraction=0.)
    assert "jet_final_loss" not in old
    assert torch.autograd.grad(old["loss"], head, allow_unused=True)[0] is None
    new = atlas(prediction, target, cases, lr, final_prediction=final, final_fraction=.75,
                potential_bound=10.)
    for name in ("jet_asym", "jet_neighbor", "jet_potential", "jet_final_loss", "loss"):
        grad, = torch.autograd.grad(new[name], head, retain_graph=True)
        assert grad.isfinite().all() and grad.norm() > 0


@pytest.mark.parametrize("fraction", [-1., 1.5, float("nan"), True])
def test_invalid_final_fraction_rejected(atlas, fraction):
    value = torch.zeros(1, 16, 1, 6, 6)
    with pytest.raises(ValueError, match="final_fraction"):
        atlas(value, value, ["case-0"], final_prediction=value, final_fraction=fraction)


def test_missing_or_misaligned_final_readout_rejected(atlas):
    value = torch.zeros(1, 16, 1, 6, 6)
    with pytest.raises(ValueError, match="final_prediction"):
        atlas(value, value, ["case-0"], final_fraction=.75)
    with pytest.raises(ValueError, match="align"):
        atlas(value, value, ["case-0"], final_prediction=value[:, 1:], final_fraction=.75)
