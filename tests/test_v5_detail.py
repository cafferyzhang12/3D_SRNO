import pytest
import torch

from vemgsbm import mri_v2_losses as losses
from vemgsbm.momentum.model import HaarXY


def only(**weights):
    return losses.ReconstructionLoss({**dict.fromkeys(losses.DEFAULT_WEIGHTS, 0.), **weights})


def test_detail_equivalent_to_all_fifteen_haar_energies_and_gradients():
    rng = torch.Generator().manual_seed(57)
    target = torch.rand(3, 1, 2, 12, 20, generator=rng)
    prediction = torch.rand(target.shape, generator=rng, requires_grad=True)
    scale = torch.tensor(.04, requires_grad=True)
    terms = only(detail_nmse=.05)(prediction, target, residual_scale=scale)
    bands = HaarXY().encode(prediction-target)
    expected = bands[:, 1:].square().sum()/(target.numel()*.04**2)
    torch.testing.assert_close(terms["detail_nmse"], expected)
    torch.testing.assert_close(terms["loss"], .05*expected)
    terms["loss"].backward()
    assert scale.grad is None
    torch.testing.assert_close(prediction.grad, torch.autograd.grad(.05*expected, prediction)[0])
    # Every block and slice has its own independent constant mode.
    dc = torch.randn(3, 1, 2, 3, 5, generator=rng)
    dc = dc.repeat_interleave(4, -1).repeat_interleave(4, -2).requires_grad_()
    loss = only(detail_nmse=1.)(dc, torch.zeros_like(dc), residual_scale=.04)["loss"]
    loss.backward()
    assert loss.item() == 0 and dc.grad.count_nonzero() == 0


def test_small_high_frequency_error_survives_large_dc_under_autocast():
    # A subtraction of two fp32 energies would cancel this alternating detail.
    prediction = torch.full((1, 1, 2, 8, 12), .75, dtype=torch.bfloat16, requires_grad=True)
    target = .25 + torch.tensor([-1., 1.]).repeat(1, 1, 2, 8, 6)*2**-14
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = only(detail_nmse=1.)(prediction, target, residual_scale=2**-5)["loss"]
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx(2**-18, abs=1.e-11)
    loss.backward()
    assert prediction.grad.isfinite().all() and (prediction.grad*(target-.25) < 0).all()


def test_detail_requires_aligned_blocks_and_frozen_train_scale_only_when_enabled():
    x = torch.ones(1, 1, 1, 8, 12)
    detail = only(detail_nmse=.05)
    for scale in (None, 0., float("nan"), torch.ones(2)):
        with pytest.raises(ValueError, match="residual_scale"):
            detail(x, x, residual_scale=scale)
    odd = x[..., :-1]
    with pytest.raises(ValueError, match="divisible by four"):
        detail(odd, odd, residual_scale=.04)
    terms = losses.ReconstructionLoss()(odd, odd)
    assert "detail_nmse" not in terms and "texture_contrast" not in terms


def test_texture_contrast_recovers_hr_direction_without_rewarding_unrelated_noise():
    # Two 7x7 windows. Only the right one falls below the HR gradient p90.
    yy, xx = torch.meshgrid(torch.arange(7), torch.arange(8), indexing="ij")
    target = (.5+((yy+xx)%2-.5)/8)[None, None, None]
    roi = target[..., 1:].double()
    variance = roi.var()
    criterion = only(texture_contrast=1.)
    for gain in (0., .5, 1., 1.5):
        prediction = (.25+gain*(target-.5)).requires_grad_()
        result = criterion(prediction, target)["loss"]
        deficit = max(0., 1-gain)*variance/(variance+1.e-4)
        torch.testing.assert_close(result.double(), deficit.square(), atol=1.e-5, rtol=1.e-5)
        result.backward()
        assert prediction.grad[..., 0].count_nonzero() == 0
        expected = -2*deficit*(roi-roi.mean())/(48*(variance+1.e-4))
        torch.testing.assert_close(prediction.grad[..., 1:].double(), expected, atol=2.e-5, rtol=1.e-5)
        noisy = prediction.detach().clone()
        # Equal HR values at these two sites make this perturbation orthogonal.
        noisy[..., 1, 2] += .25
        noisy[..., 2, 1] -= .25
        torch.testing.assert_close(criterion(noisy, target)["loss"], result)


def test_texture_terms_share_one_roi_and_one_moment_pool(monkeypatch):
    target = torch.rand(2, 1, 3, 16, 16)
    original = losses.F.avg_pool2d
    pools = []

    def collect_pool(x, kernel_size, *args, **kwargs):
        if kernel_size == 7:
            pools.append(x.shape[1])
        return original(x, kernel_size, *args, **kwargs)

    monkeypatch.setattr(losses.F, "avg_pool2d", collect_pool)
    only(ssim=.85, texture_ssim=.2, texture_contrast=.05)(.8*target, target)
    assert pools == [5, 1]


def test_split_groups_match_separate_values_and_gradients_with_empty_texture_slices():
    rng = torch.Generator().manual_seed(22)
    target = torch.rand(5, 1, 3, 12, 16, generator=rng)
    target[:2] = .25
    target[3, :, :2] = 0
    prediction = (.8*target+.05*torch.randn(target.shape, generator=rng)).requires_grad_()
    criterion = only(detail_nmse=.05, normalized_mse=.05, texture_contrast=.05, texture_ssim=.2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        combined = criterion(prediction, target, split_at=2, residual_scale=.04)
        separate = [criterion(prediction[s], target[s], residual_scale=.04)
                    for s in (slice(2), slice(2, None))]
    assert combined[0]["texture_contrast"] == 0 < combined[1]["texture_contrast"]
    for a, b in zip(combined, separate):
        torch.testing.assert_close(a, b)
    texture_grad, = torch.autograd.grad(combined[1]["texture_contrast"], prediction, retain_graph=True)
    assert texture_grad[3, :, :2].count_nonzero() == 0
    grads = [torch.autograd.grad(.5*a["loss"]+b["loss"], prediction)[0] for a, b in (combined, separate)]
    assert grads[0].isfinite().all()
    torch.testing.assert_close(*grads)
