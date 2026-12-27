"""XY ×4 observation consistency and a case-disjoint TRAIN calibration."""

import copy
import math

import numpy as np
import torch
from torch.nn import functional as F


def _blocks(x):
    h, w = x.shape[-2:]
    return x.reshape(*x.shape[:-2], h // 4, 4, w // 4, 4)


def _offset(mean, y, tolerance):
    if y.shape != mean.shape:
        raise ValueError("LR must match the leading HR dimensions and have 1/4 its XY size")
    delta = y.float() - mean
    if torch.is_tensor(tolerance):
        if tolerance.numel() != 1:
            raise ValueError("Expected a scalar observation tolerance")
        # CUDA uses the prevalidated calibration buffer. Reading it back
        # here would synchronize the training stream on every projection.
        if tolerance.device.type == 'cpu' and (not tolerance.isfinite() or tolerance < 0):
            raise ValueError("Expected a finite nonnegative observation tolerance")
        tolerance = tolerance.to(device=mean.device, dtype=torch.float32).reshape(())
    elif not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected a finite nonnegative observation tolerance")
    elif tolerance == 0:
        return delta
    # Keep the exact projection Jacobian even at delta == tolerance == 0.
    return torch.where(delta.abs() < tolerance, 0., delta - delta.sign() * tolerance)


class ObservationV6(torch.nn.Module):
    """Fixed box model. All operations are planar and return FP32 under AMP."""

    def forward(self, x):
        return self.downsample(x)

    def downsample(self, x):
        if x.ndim < 2 or any(s < 4 or s % 4 for s in x.shape[-2:]):
            raise ValueError("Expected positive HR XY dimensions divisible by 4")
        h, w = x.shape[-2:]
        planes = x.float().reshape(-1, 1, h, w)
        return F.avg_pool2d(planes, 4, 4).reshape(*x.shape[:-2], h // 4, w // 4)

    def project(self, x, y, tolerance=0.):
        """Project onto |Ax-y| <= tolerance without changing any Haar detail.

        y is the native LR measurement. Since A averages disjoint cells, its
        pseudoinverse repeats a mean correction over all 16 pixel phases.
        """
        x = x.float()
        offset = _offset(self.downsample(x), y, tolerance)
        return (_blocks(x) + offset[..., :, None, :, None]).reshape_as(x)

    def project_bounded(self, x, y, tolerance=0.):
        """Enforce unit range and LR consistency for deployment with y in [0,1].

        Use the detail-preserving solution wherever feasible. If clipping
        breaks consistency, move each pixel toward the appropriate bound in
        proportion to its available headroom. This feasible correction is
        not generally the nearest point in Euclidean distance.
        """
        clipped = self.project(x, y, tolerance).clamp(0., 1.)
        mean = self.downsample(clipped)
        offset = _offset(mean, y, tolerance)
        bound = (offset > 0).float()
        room = (bound - mean).abs().clamp_min(torch.finfo(mean.dtype).tiny)
        fraction = (offset.abs() / room).clamp_max(1.)
        return torch.lerp(_blocks(clipped), bound[..., :, None, :, None],
                          fraction[..., :, None, :, None]).reshape_as(clipped)


def _orbit_samples(item, taps, rng):
    """Sample common interior sites for all candidate kernels, without padding."""
    y, x = np.asarray(item['lr']), np.asarray(item['hr'])
    h, w = y.shape[-2:]
    if x.shape != (*y.shape[:-2], 4 * h, 4 * w):
        raise ValueError("Incompatible paired TRAIN XY dimensions")
    pad = (taps - 4) // 2
    border = (pad + 3) // 4
    y = y.reshape(-1, h, w)
    valid = (len(y), h - 2 * border, w - 2 * border)
    count = math.prod(valid)
    sites = rng.choice(count, size=min(2048, count), replace=False)
    z, i, j = np.unravel_index(sites, valid)
    i, j = i + border, j + border
    windows = np.lib.stride_tricks.sliding_window_view(
        x.reshape(-1, 4 * h, 4 * w), (taps, taps), axis=(-2, -1))
    p = windows[z, 4 * i - pad, 4 * j - pad].astype(np.float64)

    # Fold about the half-pixel center and identify transposed offsets.
    # Triangular order puts every smaller support in a prefix of the design.
    n = taps // 2
    p = p[:, n:, :] + p[:, n - 1::-1, :]
    p = p[:, :, n:] + p[:, :, n - 1::-1]
    rows, cols = np.tril_indices(n)
    means = (p[:, rows, cols] + p[:, cols, rows]) / 8
    return means, y[z, i, j].astype(np.float64)


def _compare_kernels(orbits, lr, n_fit, taps):
    """Fit D4 kernels as zero-DC changes to the box and score held-out cases."""
    box = (orbits[:, 0] + 2 * orbits[:, 1] + orbits[:, 2]) / 4
    residual = lr - box
    # Orbit features are averages. Differencing against one orbit gives
    # unit DC exactly, including for flat or rank-deficient training images.
    design = torch.from_numpy(orbits[:, 1:] - orbits[:, :1])
    train = design[:n_fit]
    gram = train.T @ train
    rhs = train.T @ torch.from_numpy(residual[:n_fit])
    heldout = residual[n_fit:]
    scores = {}
    for size in taps:
        n = size // 2
        dim = n * (n + 1) // 2 - 1
        matrix = gram[:dim, :dim]
        ridge = 1.e-6 * matrix.diagonal().mean() + 1.e-12
        coef = torch.linalg.solve(matrix + ridge * torch.eye(dim, dtype=matrix.dtype), rhs[:dim])
        error = torch.from_numpy(heldout) - design[n_fit:, :dim] @ coef
        scores[str(size)] = dict(rmse=float(error.square().mean().sqrt()),
                                 kernel_l1_from_box=float(coef.sum().abs() + coef.abs().sum()))
    return box[n_fit:], heldout, scores


@torch.no_grad()
def fit_observation_v6(train_dataset, *, max_cases=128, seed=42):
    """Calibrate the box noise tube and audit wider kernels using only TRAIN.

    Use one deterministic patch per case. Reserve one fifth of cases before
    fitting. All errors and the returned tolerance use normalized [0,1] units.
    The diagnostic kernels never enter the model or its inference inputs.
    """
    if train_dataset.split != 'train' or train_dataset.scale != 4:
        raise ValueError("Observation calibration requires paired TRAIN XY ×4")
    ds = copy.copy(train_dataset)
    if len({case.id.casefold() for case in ds.cases}) != len(ds.cases):
        raise ValueError("Duplicate TRAIN case in observation calibration")
    count = min(max_cases, len(ds.cases))
    if count < 2:
        raise ValueError("Observation calibration requires at least two TRAIN cases")
    ds.augment = ds.return_base = False
    ds.samples_per_epoch, ds.samples_per_volume, ds.seed = None, 1, seed
    ds.set_epoch(0)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(ds.cases))[:count]
    fit_count = count - max(1, count // 5)
    # Each valid LR site must have ceil((k-4)/8) whole cells on either side.
    min_cells = min(ds.patch_size[-2:]) // 4
    taps = [k for k in (4, 8, 12, 16) if 2 * math.ceil((k - 4) / 8) < min_cells]
    samples = []
    for index in indices:
        item = ds[int(index)]
        if item['id'] != ds.cases[index].id:
            raise ValueError("Expected case-balanced TRAIN sampling")
        samples.append(_orbit_samples(item, taps[-1], rng))
    n_fit = sum(len(y) for _, y in samples[:fit_count])
    orbits, lr = (np.concatenate(parts) for parts in zip(*samples))
    if not np.isfinite(orbits).all() or not np.isfinite(lr).all():
        raise ValueError("Non-finite paired TRAIN observations")
    box, error, scores = _compare_kernels(orbits, lr, n_fit, taps)
    foreground = np.abs(error[box > float(np.float32(2 / 255))])
    if not len(foreground):
        raise ValueError("No foreground in held-out TRAIN observations")
    p95, p99 = np.quantile(foreground, [.95, .99])
    # Permit rounding an exact 4x4 average to the nearest uint8 code.
    quantization_only = bool(np.abs(error).max() <= .5 / 255 + 1.e-7)
    tolerance = 0. if quantization_only else min(float(p95), 5 / 255)
    return dict(split='train', operator='box4', seed=seed, fit_cases=fit_count,
                heldout_cases=count - fit_count, fit_sites=n_fit, heldout_sites=len(error),
                box_rmse=float(np.sqrt(np.mean(error**2))), d4=scores,
                foreground_sites=len(foreground), foreground_p95=float(p95),
                foreground_p99=float(p99), quantization_only=quantization_only,
                tolerance=tolerance)
