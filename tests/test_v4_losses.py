import pytest
import torch
from torch.nn import functional as F

from vemgsbm.mri_v2_diagnostics import textured_region_ssim
from vemgsbm.mri_v2_losses import DEFAULT_WEIGHTS, ReconstructionLoss, _texture_mask, local_moments


def only(**enabled):
    return ReconstructionLoss({**dict.fromkeys(DEFAULT_WEIGHTS, 0.), **enabled})


def test_mse_uses_frozen_train_scale_and_raw_metric_does_not_add_loss():
    target = torch.zeros(2, 1, 2, 9, 11)
    prediction = torch.full_like(target, .25, requires_grad=True)
    scale = torch.tensor(.5, requires_grad=True)
    result = only(normalized_mse=.05)(prediction, target, residual_scale=scale)
    assert not result["raw_mse"].requires_grad
    assert result["raw_mse"].item() == pytest.approx(.25**2)
    assert result["normalized_mse"].item() == pytest.approx(.25)
    assert result["loss"].item() == pytest.approx(.05*.25)
    result["loss"].backward()
    assert scale.grad is None
    torch.testing.assert_close(prediction.grad, .05*2*prediction.detach()/(.5**2*prediction.numel()))


@pytest.mark.parametrize("scale", [None, 0., -.01, float("nan"), float("inf"), torch.ones(2)])
def test_invalid_train_scale_fails_early(scale):
    p = torch.ones(2, 1, 1, 7, 7)
    with pytest.raises(ValueError, match="residual_scale"):
        only(normalized_mse=.05)(p, p, residual_scale=scale)


@pytest.mark.parametrize("cfg", [{"mse": .5}, {"weights": {"texture_ssmi": .5}},
                                 {"weights": {"texture_ssim": .5}, "ssim": .4}])
def test_unknown_loss_keys_fail_loudly(cfg):
    with pytest.raises(ValueError, match="Unknown reconstruction"):
        ReconstructionLoss(cfg)
    assert ReconstructionLoss({"ssim_chunk_slices": 4, "charbonnier_epsilon": .002}).epsilon == .002


def test_texture_supervision_matches_validation_per_nonempty_slice():
    rng = torch.Generator().manual_seed(5)
    target = torch.rand(3, 1, 3, 33, 35, generator=rng)
    target[0] = 0
    target[1, :, :2] = .65
    target[2, :, 0, :, :20] = 0
    prediction = (.7*target+.1*torch.rand(target.shape, generator=rng)).requires_grad_()
    criterion = only(texture_ssim=.2)
    terms = criterion(prediction, target, split_at=1)
    assert terms[0]["texture_ssim"].item() == 0
    values = [textured_region_ssim(prediction[b:b+1, :, z:z+1], target[b:b+1, :, z:z+1])
              for b in (1, 2) for z in range(3)]
    scores = [v for v in values if v is not None]
    assert len(scores) == 4
    expected = 1 - sum(scores)/len(scores)
    assert terms[1]["texture_ssim"].item() == pytest.approx(expected, abs=2.e-5)
    assert terms[1]["loss"].item() == pytest.approx(.2*expected, abs=5.e-6)
    (terms[0]["loss"]+terms[1]["loss"]).backward()
    assert prediction.grad.isfinite().all()
    assert prediction.grad[0].count_nonzero() == prediction.grad[1, :, :2].count_nonzero() == 0
    assert prediction.grad[2].abs().sum() > 0


def test_texture_mask_matches_linear_p90_for_ties_and_sparse_foreground():
    rng = torch.Generator().manual_seed(37)
    y = torch.randint(0, 5, (9, 1, 72, 71), generator=rng).float()/8
    y[0] = 0
    y[1, :, :, :-1] = 0
    y[2, :, :, :-1] = 0
    y[2, :, :-1] = 0
    mean, variance = local_moments(y)
    actual = _texture_mask(y, mean[:, 0], variance[:, 0])
    gradient = F.pad((y[..., 1:]-y[..., :-1]).abs(), (0, 1, 0, 0))
    gradient += F.pad((y[..., 1:, :]-y[..., :-1, :]).abs(), (0, 0, 0, 1))
    gradient = F.avg_pool2d(gradient, 7, 1)[:, 0]
    for mask, grad, mu, var in zip(actual, gradient, mean[:, 0], variance[:, 0]):
        fg = mu > 2/255
        expected = fg & (var >= 1.e-4)
        if fg.any():
            expected &= (grad < torch.quantile(grad[fg], .9)) | (grad == 0)
        torch.testing.assert_close(mask, expected)


def test_v4_split_terms_and_gradients_match_separate_calls_under_autocast():
    rng = torch.Generator().manual_seed(31)
    truth = torch.rand(5, 1, 2, 27, 25, generator=rng)
    truth[0, :, 0] = 0
    truth[3] = 0
    p = (.9*truth).requires_grad_()
    loss = ReconstructionLoss({"texture_ssim": .2, "normalized_mse": .05})
    scale = torch.tensor(.04)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        combined = loss(p, truth, split_at=2, residual_scale=scale)
        individual = [loss(p[group], truth[group], residual_scale=scale)
                      for group in (slice(2), slice(2, None))]
    for a, b in zip(combined, individual):
        for key in a:
            torch.testing.assert_close(a[key], b[key], atol=1.e-6, rtol=1.e-5)
    def gradient(pair):
        return torch.autograd.grad(.5*pair[0]["loss"]+pair[1]["loss"], p)[0]
    torch.testing.assert_close(gradient(combined), gradient(individual), atol=1.e-7, rtol=1.e-5)
