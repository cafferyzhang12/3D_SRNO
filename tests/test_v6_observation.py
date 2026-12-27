import json

import numpy as np
import pytest
import torch
from PIL import Image

from vemgsbm.mri_data import PairedMRIPatchDataset
from vemgsbm.observation_v6 import ObservationV6, fit_observation_v6


def _lift(y):
    return y.repeat_interleave(4, -2).repeat_interleave(4, -1)


def test_exact_projection_preserves_detail_and_has_correct_jacobian():
    obs = ObservationV6()
    x = torch.randn(2, 1, 3, 12, 28, requires_grad=True)
    y = torch.rand(2, 1, 3, 3, 7, requires_grad=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        result = obs.project(x, y)
        assert result.dtype == torch.float32
        assert obs.project(x.bfloat16(), y.bfloat16()).dtype == torch.float32
    torch.testing.assert_close(obs(result), y, atol=6.e-7, rtol=0)
    torch.testing.assert_close(result - x, _lift(y - obs.downsample(x)))
    torch.testing.assert_close(obs.project(result, y), result)
    g = torch.randn_like(x)
    gx, gy = torch.autograd.grad(result, (x, y), grad_outputs=g)
    torch.testing.assert_close(gx, g - _lift(obs.downsample(g)))
    torch.testing.assert_close(gy, 16 * obs.downsample(g), atol=3.e-6, rtol=1.e-6)


@pytest.mark.parametrize("tolerance", [.05, torch.tensor(.05)])
def test_relaxed_projection_moves_only_inconsistent_cells(tolerance):
    obs = ObservationV6()
    y = torch.tensor([[.2, .5, .8]])
    x = _lift(torch.tensor([[.4, .48, .1]]))
    result = obs.project(x, y, tolerance)
    torch.testing.assert_close(result, _lift(torch.tensor([[.25, .48, .75]])))
    assert torch.equal(result[:, 4:8], x[:, 4:8])
    # The tensor form of zero tolerance still removes the mean component
    # from the derivative at a point satisfying the constraint exactly.
    x.requires_grad_()
    out = obs.project(x, obs.downsample(x).detach(), torch.tensor(0.))
    assert torch.autograd.grad(out.sum(), x)[0].count_nonzero() == 0


@pytest.mark.parametrize("tolerance", [0., 3 / 255])
def test_bounded_projection_handles_saturation_and_xy_transforms(tolerance):
    obs = ObservationV6()
    x = torch.randn(3, 24, 32) * 2
    y = torch.rand(3, 6, 8)
    y[:, :2], y[:, 2:4] = 0., 1.
    x[0, :8], x[0, 8:16] = 1., 0.
    expected = obs.project_bounded(x, y, tolerance)
    assert 0 <= expected.min() and expected.max() <= 1
    assert (obs.downsample(expected) - y).abs().max() <= tolerance + 4.e-7
    torch.testing.assert_close(obs.project_bounded(expected, y, tolerance), expected,
                               atol=5.e-7, rtol=0)
    for k in range(4):
        def transform(a):
            return torch.rot90(a.flip(-2), k, (-2, -1))

        result = obs.project_bounded(transform(x), transform(y), tolerance)
        torch.testing.assert_close(result, transform(expected), atol=2.e-6, rtol=0)
    x = .4 + .1 * torch.rand(8, 4)
    y = torch.full((2, 1), .6)
    torch.testing.assert_close(obs.project_bounded(x, y, tolerance), obs.project(x, y, tolerance))


def test_observation_rejects_incompatible_shapes_and_tolerances():
    obs = ObservationV6()
    with pytest.raises(ValueError, match='divisible'):
        obs.downsample(torch.rand(1, 3, 8, 10))
    with pytest.raises(ValueError, match='LR'):
        obs.project(torch.rand(2, 4, 4), torch.rand(1, 1))
    for tol in [-.02, float('nan'), torch.ones(2), torch.tensor(-.02), torch.tensor(float('nan'))]:
        with pytest.raises(ValueError, match='tolerance'):
            obs.project(torch.rand(4, 4), torch.rand(1, 1), tol)


def _dataset(root, *, offset=0, wide=False):
    """Synthetic PNG pairs exercise the same case/patch sampler as training."""
    rng = np.random.default_rng(719)
    for i in range(10):
        x = rng.integers(24, 224, (64, 64), dtype=np.uint8)
        if wide:
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, 2), (8, 8))
            y = windows[::4, ::4].mean((-2, -1))
        else:
            y = x.reshape(16, 4, 16, 4).mean((1, 3))
        y = (np.rint(y) + offset).astype(np.uint8)
        # Corrupt the outermost border to detect accidental use of padded sites.
        y[[0, -1], :] = y[:, [0, -1]] = 0
        for folder, plane in [('hr', x), ('lr', y)]:
            path = root / folder / f'synthetic_{i}'
            path.mkdir(parents=True)
            Image.fromarray(plane).save(path / '1.png')
    return PairedMRIPatchDataset(root / 'lr', root / 'hr', 'train', patch_size=(1, 64, 64),
                                 samples_per_epoch=3, samples_per_volume=5, augment=True)


@pytest.mark.parametrize("offset", [0, 3, 9])
def test_train_calibration_case_split_quantization_and_noise_cap(tmp_path, offset):
    ds = _dataset(tmp_path, offset=offset)
    ds.set_epoch(4)
    state = torch.get_rng_state()
    report = fit_observation_v6(ds, max_cases=10, seed=8)
    assert report == fit_observation_v6(ds, max_cases=10, seed=8)
    assert torch.equal(torch.get_rng_state(), state)
    assert ds.epoch == 4 and ds.augment and len(ds) == 3 and ds.samples_per_volume == 5
    assert report['fit_cases'] == 8 and report['heldout_cases'] == 2
    assert report['heldout_sites'] == report['foreground_sites'] == 2 * 12**2
    assert report['quantization_only'] is (offset == 0)
    assert 'synthetic_' not in json.dumps(report, allow_nan=False)
    assert abs(report['box_rmse'] * 255 - offset) <= .5
    if offset == 0:
        assert report['tolerance'] == 0.
        assert report['d4']['4']['kernel_l1_from_box'] < .01
    elif offset == 3:
        assert 3 / 255 < report['tolerance'] == report['foreground_p95'] <= 3.51 / 255
    else:
        assert report['tolerance'] == 5 / 255


def test_d4_audit_detects_wider_kernel_on_heldout_train(tmp_path):
    ds = _dataset(tmp_path, wide=True)
    report = fit_observation_v6(ds)
    scores = report['d4']
    assert scores['4']['rmse'] > .03
    for taps in ['8', '12', '16']:
        assert scores[taps]['rmse'] < .5 / 255
        assert scores[taps]['kernel_l1_from_box'] == pytest.approx(1.5, abs=.025)
    # Changing held-out LR observations must not alter the fitted coefficients.
    val_index = np.random.default_rng(42).permutation(len(ds.cases))[-1]
    path = ds.cases[val_index].lq[0]
    Image.fromarray(np.full((16, 16), 128, dtype=np.uint8)).save(path)
    changed = fit_observation_v6(ds)['d4']['8']
    assert changed['kernel_l1_from_box'] == scores['8']['kernel_l1_from_box']
    assert changed['rmse'] > 2 * scores['8']['rmse']


def test_only_disjoint_train_cases_can_calibrate(tmp_path):
    ds = _dataset(tmp_path)
    for split in ['val', 'test']:
        ds.split = split
        with pytest.raises(ValueError, match='TRAIN'):
            fit_observation_v6(ds)
    ds.split = 'train'
    with pytest.raises(ValueError, match='two TRAIN'):
        fit_observation_v6(ds, max_cases=1)
    ds.cases[0] = ds.cases[-1]
    with pytest.raises(ValueError, match='Duplicate TRAIN'):
        fit_observation_v6(ds)
