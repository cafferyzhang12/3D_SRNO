"""Checks for the bounded full-plane solve, including its training Jacobian."""
import torch
from torch.nn import functional as F

from vemgsbm import precision_observation
from vemgsbm.detail_transport import DetailObservation
from vemgsbm.precision_observation import PrecisionObservation


def _example(n):
    op = PrecisionObservation('bicubic4', n)
    axis = torch.linspace(-1, 1, n)
    radius = (axis.square() + axis[:, None].square()).sqrt()
    disc = torch.where(radius < .7, .7 + .2*torch.cos(42*radius), 0.)
    hr = torch.stack((disc, 1-disc, disc*0., disc*0.+1.)).view(2, 1, 2, n, n)
    lr = torch.round(op.downsample(hr)*65535)/65535
    start = F.interpolate(lr[:, 0], scale_factor=4, mode='bicubic', align_corners=False)[:, None]
    return op, start + op.lift_correction(start, lr), lr


def test_precision_improves_both_clipping_directions_and_preserves_flat_planes():
    op, x, lr = _example(64)
    old = DetailObservation('bicubic4', 64)
    op.load_state_dict(old.state_dict(), strict=True)
    raw = op.linear(x)
    assert (raw < 0).any() and (raw > 1).any()
    torch.testing.assert_close(op.downsample(x), lr, rtol=0, atol=2.e-6)
    baseline = old.project_bounded(x, lr)
    out = op.project_bounded(x, lr)
    before = (op.downsample(baseline) - lr).abs()
    after = (op.downsample(out) - lr).abs()
    assert 0 <= out.min() and out.max() <= 1
    for measure in (torch.mean, torch.amax):
        a, b = (measure(e, dim=(-2, -1)) for e in (after, before))
        assert (a <= b).all()
        assert (a[0] < .3*b[0]).all()
    torch.testing.assert_close(out[1], baseline[1], rtol=0, atol=1.e-6)
    assert (out - baseline).abs().mean() < 1.e-3


def test_guard_rejects_either_regression_independently_in_one_batch():
    op = PrecisionObservation('bicubic4', 32)
    lr = torch.full((3, 1, 8, 8), .5)
    uniform = torch.full((1, 32, 32), .6)
    spike = torch.full_like(uniform, .5)
    spike[..., 12:16, 12:16] = 1.
    # The spike has smaller mean but higher peak error than the uniform offset.
    before = torch.stack((uniform, spike, uniform))
    after = torch.stack((spike, uniform, uniform-.05))
    assert op._accept(before, after, lr).flatten().tolist() == [False, False, True]


def test_bfloat16_inputs_keep_the_cell_inverse_and_projection_in_fp32():
    op, x, lr = _example(32)
    x, lr = x.bfloat16().requires_grad_(), lr.bfloat16()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        lifted = x + op.lift_correction(x, lr)
        out = op.project_bounded(lifted, lr)
    assert lifted.dtype == out.dtype == torch.float32
    torch.testing.assert_close(op.downsample(lifted), lr.float(), rtol=0, atol=2.e-6)
    out.square().sum().backward()
    assert x.grad.isfinite().all() and x.grad.norm() > 0


def test_amp_and_mask_gradients_match_unrolled_native_clamp(monkeypatch):
    op, x, lr = _example(32)
    x, lr = x.requires_grad_(), lr.requires_grad_()
    masks = []

    def pack(t):
        if t.shape == x.shape:
            masks.append(t.dtype)
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out = op.project_bounded(x, lr)
    assert masks == [torch.bool]*op.iterations
    assert out.dtype == torch.float32 and out.isfinite().all()
    with torch.no_grad():
        restored = op.project_bounded(x, lr, .5/65535)
    torch.testing.assert_close(out, restored, rtol=0, atol=0)
    probe = torch.randn_like(out)
    grads = torch.autograd.grad(out, (x, lr), probe)

    monkeypatch.setattr(precision_observation, '_clip', lambda x: x.clamp(0., 1.))
    reference = op.project_bounded(x, lr)
    expected = torch.autograd.grad(reference, (x, lr), probe)
    for grad, native in zip(grads, expected):
        assert grad.isfinite().all() and grad.norm() > 0
        torch.testing.assert_close(grad, native, rtol=0, atol=0)
