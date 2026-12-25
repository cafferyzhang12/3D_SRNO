"""Full-batch MRI reconstruction losses in fixed physical intensity units."""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .mri_metrics import mean_xy_ssim


DEFAULT_WEIGHTS = dict(charbonnier=1., ssim=.5, msssim=.1,
                       fft_log=.005, fft_complex=.02, local_std=.03, lpips=0., grad_l1=0.,
                       normalized_mse=0., texture_ssim=0., detail_nmse=0., texture_contrast=0.)
_TEXTURE_MIN_VARIANCE = 1.e-4


def _validate_pair(prediction, reference):
    if (prediction.ndim != 5 or prediction.shape[1] != 1
            or prediction.shape != reference.shape or min(prediction.shape[-2:]) < 3):
        raise ValueError("MRI reconstruction expects aligned B1ZYX images, XY >= 3")


def image_planes(value):
    return value.reshape(-1, 1, *value.shape[-2:])


def _block_detail_mse(error, reduce):
    """Per-pixel SSE after projecting out each 4x4 XY block's constant mode."""
    h, w = error.shape[-2:]
    if h % 4 or w % 4:
        raise ValueError("detail_nmse requires XY sizes divisible by four")
    blocks = error.reshape(*error.shape[:-2], h//4, 4, w//4, 4)
    # Population variance = sum of the 15 orthonormal Haar detail energies / 16.
    # Reduce the view directly to avoid a full Haar transform or a tiled DC image.
    return reduce(blocks.var(dim=(-3, -1), correction=0))


def local_moments(value, window=7):
    """Valid XY windows, sample variance, no mixing across batch or slices."""
    x = image_planes(value).float() if value.dtype != torch.float64 else image_planes(value)
    window = min(window, *x.shape[-2:])
    window -= 1-window % 2
    if window < 3:
        raise ValueError("Local statistics need XY >= 3")
    mean = F.avg_pool2d(x, window, stride=1)
    variance = (F.avg_pool2d(x.square(), window, stride=1)-mean.square()) * window**2/(window**2-1)
    return mean, variance.clamp_min(0)


def full_batch_ssim(prediction, reference, chunk_slices=4, memory_efficient=True):
    """Exact established mean_xy_ssim, every B*Z slice receives gradients."""
    _validate_pair(prediction, reference)
    if type(chunk_slices) is not int or chunk_slices < 1:
        raise ValueError("SSIM chunk_slices must be a positive integer")
    x, y = image_planes(prediction), image_planes(reference)
    total = prediction.new_zeros((), dtype=torch.float64)
    for start in range(0, len(x), chunk_slices):
        a, b = x[start:start+chunk_slices, None], y[start:start+chunk_slices, None]
        if memory_efficient and torch.is_grad_enabled() and a.requires_grad:
            score = checkpoint(mean_xy_ssim, a, b, use_reentrant=False)
        else:
            score = mean_xy_ssim(a, b)
        total = total + score*len(a)
    return total/len(x)


def _paired_moments(x, y, *, covariance=True):
    window = min(7, *x.shape[-2:])
    window -= 1-window % 2
    inputs = (x, y, x.square(), y.square())
    if covariance:
        inputs += (x*y,)
    stats = F.avg_pool2d(torch.cat(inputs, dim=1), window, stride=1)
    ux, uy, exx, eyy, *exy = stats.unbind(dim=1)
    factor = window**2/(window**2-1)
    vx, vy = factor*(exx-ux.square()), factor*(eyy-uy.square())
    cxy = factor*(exy[0]-ux*uy) if covariance else None
    return ux, uy, vx, vy, cxy


def _ssim_components(moments):
    ux, uy, vx, vy, cxy = moments
    luminance = (2*ux*uy+.01**2)/(ux.square()+uy.square()+.01**2)
    contrast_structure = (2*cxy+.03**2)/(vx+vy+.03**2)
    return luminance, contrast_structure


@torch.no_grad()
def _texture_mask(y, mean, variance):
    """Match textured_region_ssim's TRAIN HR mask per slice, without CPU sync."""
    window = y.shape[-1]-mean.shape[-1]+1
    gradient = F.pad((y[..., 1:]-y[..., :-1]).abs(), (0, 1, 0, 0))
    gradient.add_(F.pad((y[..., 1:, :]-y[..., :-1, :]).abs(), (0, 0, 0, 1)))
    gradient = F.avg_pool2d(gradient, window, 1)[:, 0]
    foreground = mean > 2/255
    # Only the top decile and its lower neighbour are needed for p90.
    # Negative padding keeps an empty slice finite and below every gradient.
    flat = gradient.flatten(1)
    k = min(flat.shape[1], (flat.shape[1]-1)//10+2)
    top = flat.masked_fill(~foreground.flatten(1), -1.).topk(k, dim=1).values
    last = (foreground.flatten(1).sum(1, keepdim=True)-1).clamp_min(0)
    rank = last.float()*.9
    lower, upper = rank.floor().long(), rank.ceil().long()
    threshold = top.gather(1, last-lower).lerp(top.gather(1, last-upper), rank-lower)
    return foreground & (variance >= _TEXTURE_MIN_VARIANCE) & ((gradient < threshold[..., None]) | (gradient == 0))


def _texture_reducer(mask, reduce):
    """Equal nonempty-slice weight within each separate reconstruction group."""
    counts = mask.sum((-2, -1))
    valid = reduce((counts > 0).float()).clamp_min(1.e-8)
    counts = counts.clamp_min(1)

    def texture_mean(value):
        return reduce((value*mask).sum((-2, -1))/counts)/valid

    return texture_mean


def _texture_contrast_loss(moments, texture_mean):
    """Penalize missing contrast along the HR texture direction only."""
    # The shared pooling op also tracks the fixed HR variance. Detach it so
    # backward needs only the denominator and the rectified deficit maps.
    vy, cxy = moments[3].detach(), moments[4]
    # For x = a*y + b, cxy = a*vy. A component orthogonal to the centered
    # target cannot reduce this deficit. The floor is the ROI variance cutoff.
    deficit = ((vy-cxy)/(vy.clamp_min(0)+_TEXTURE_MIN_VARIANCE)).relu()
    return texture_mean(deficit.square())


def fast_train_ssim(prediction, reference):
    """Float32 full-batch SSIM with the evaluation window and covariance convention."""
    _validate_pair(prediction, reference)
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        x, y = image_planes(prediction).float(), image_planes(reference).float()
        luminance, structure = _ssim_components(_paired_moments(x, y))
        return (luminance*structure).mean()


def multiscale_ssim(prediction, reference, levels=4):
    """Uniform-window MS-SSIM with standard product across XY pyramid levels.

    Sample covariance and unit range match single-scale MRI SSIM; this auxiliary
    loss is explicitly not substituted for the reported single-scale metric.
    Negative structure factors are floored before fractional powers.
    """
    _validate_pair(prediction, reference)
    if type(levels) is not int or not 1 <= levels <= 5:
        raise ValueError("MS-SSIM levels must lie in [1,5]")
    x, y = image_planes(prediction).float(), image_planes(reference).float()
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        return _multiscale_ssim(x, y, _ssim_components(_paired_moments(x, y)), levels)


def _multiscale_ssim(x, y, first_components, levels=4, *, reduce=torch.mean):
    structures = []
    luminance, cs = first_components
    for level in range(levels):
        structures.append(cs.mean((-2, -1)))
        if level+1 == levels or min(x.shape[-2:])//2 < 3:
            break
        x, y = F.avg_pool2d(x, 2, 2), F.avg_pool2d(y, 2, 2)
        luminance, cs = _ssim_components(_paired_moments(x, y))
    weights = x.new_tensor([.0448, .2856, .3001, .2363, .1333])[:len(structures)]
    weights = weights/weights.sum()
    factors = torch.stack(structures)
    factors = torch.cat((factors[:-1], (factors[-1]*luminance.mean((-2, -1)))[None]), dim=0)
    return reduce(torch.exp((weights[:, None]*factors.clamp_min(1.e-6).log()).sum(0)))


class ReconstructionLoss(nn.Module):
    """Image loss with optional TRAIN-normalized MSE and HR texture supervision.

    ``config`` is a weight mapping, or contains a ``weights`` mapping. Optional
    LPIPS models must be supplied explicitly and use frozen pretrained weights.
    """
    def __init__(self, config=None, lpips_model=None):
        super().__init__()
        config = dict(config or {})
        # ssim_chunk_slices is retained in historical v2 configuration files.
        options = {"charbonnier_epsilon", "ssim_chunk_slices"}
        if "weights" in config:
            supplied = config["weights"]
            if not isinstance(supplied, Mapping):
                raise ValueError("Reconstruction weights must be a mapping")
            unknown = config.keys()-options-{"weights"}
        else:
            supplied = {k: v for k, v in config.items() if k not in options}
            unknown = set()
        unknown.update(supplied.keys()-DEFAULT_WEIGHTS.keys())
        if unknown:
            raise ValueError(f"Unknown reconstruction loss settings: {sorted(unknown)}")
        self.weights = {**DEFAULT_WEIGHTS, **{k: float(v) for k, v in supplied.items()}}
        if any(not math.isfinite(v) or v < 0 for v in self.weights.values()):
            raise ValueError("Reconstruction weights must be finite and nonnegative")
        self.epsilon = float(config.get("charbonnier_epsilon", 1.e-3))
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("Invalid loss epsilon")
        self.lpips_model = lpips_model
        if self.weights["grad_l1"]:
            horizontal = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
            self.register_buffer("sobel", torch.stack((horizontal, horizontal.T))[:, None] / 8,
                                 persistent=False)
        if self.weights["lpips"] and lpips_model is None:
            raise ValueError("Nonzero LPIPS loss requires an explicitly loaded pretrained model")
        if lpips_model is not None:
            lpips_model.eval().requires_grad_(False)

    def forward(self, prediction, reference, *, split_at=None, residual_scale=None):
        """Use one frozen TRAIN residual std across both groups and all slices."""
        _validate_pair(prediction, reference)
        if split_at is not None and not 0 < split_at < len(prediction):
            raise ValueError('Both reconstruction groups must contain images')

        def reduce(value):
            if split_at is None:
                return value.mean()
            per_item = value.reshape(len(prediction), -1).mean(dim=1)
            return torch.stack((per_item[:split_at].mean(), per_item[split_at:].mean()))

        # Disable AMP for statistics/FFT: bf16 cancellation erases small MRI
        # variances, and CUDA FFT does not support arbitrary half-size grids.
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            p, r = prediction.float(), reference.float()
            zero = p.new_zeros(() if split_at is None else (2,))
            terms = {}
            need_square = self.weights["charbonnier"] or self.weights["normalized_mse"]
            need_error = need_square or self.weights["detail_nmse"] or self.weights["grad_l1"]
            error = p-r if need_error else None
            squared_error = error.square() if need_square else None
            terms["charbonnier"] = (reduce((squared_error+self.epsilon**2).sqrt())-self.epsilon
                                    if self.weights["charbonnier"] else zero)
            if self.weights["normalized_mse"] or self.weights["detail_nmse"]:
                if residual_scale is None:
                    raise ValueError("Normalized losses require a frozen TRAIN residual_scale")
                scale = torch.as_tensor(residual_scale, device=p.device, dtype=p.dtype).detach()
                if scale.numel() != 1:
                    raise ValueError("residual_scale must be one shared TRAIN standard deviation")
                scale = scale.reshape(())
                valid_scale = torch.isfinite(scale) & (scale > 0)
                if scale.is_cuda:
                    torch._assert_async(valid_scale, "Invalid TRAIN residual_scale")
                elif not valid_scale:
                    raise ValueError("residual_scale must be positive and finite")
                variance = scale.square()+1.e-12
                if self.weights["normalized_mse"]:
                    mse = reduce(squared_error)
                    terms["normalized_mse"] = mse/variance
                if self.weights["detail_nmse"]:
                    terms["detail_nmse"] = _block_detail_mse(error, reduce)/variance
            del squared_error
            if self.weights["grad_l1"]:
                # Sobel is linear, so filtering the residual needs just one
                # convolution for both images and both in-plane derivatives.
                edge_error = F.conv2d(image_planes(error), self.sobel.to(p))
                terms["grad_l1"] = reduce((edge_error.square()+self.epsilon**2).sqrt())-self.epsilon
            del error
            terms.update(ssim=zero, msssim=zero, local_std=zero)
            structure_loss = bool(self.weights["ssim"] or self.weights["msssim"] or self.weights["texture_ssim"])
            texture_loss = bool(self.weights["texture_ssim"] or self.weights["texture_contrast"])
            if structure_loss or texture_loss or self.weights["local_std"]:
                x, y = image_planes(p), image_planes(r)
                moments = _paired_moments(x, y, covariance=structure_loss or texture_loss)
                if texture_loss:
                    texture_mean = _texture_reducer(_texture_mask(y, moments[1], moments[3]), reduce)
                    if self.weights["texture_contrast"]:
                        terms["texture_contrast"] = _texture_contrast_loss(moments, texture_mean)
                if structure_loss:
                    components = _ssim_components(moments)
                    if self.weights["ssim"] or self.weights["texture_ssim"]:
                        score = components[0]*components[1]
                        if self.weights["ssim"]:
                            terms["ssim"] = 1-reduce(score)
                        if self.weights["texture_ssim"]:
                            terms["texture_ssim"] = texture_mean(1-score)
                        del score
                    if self.weights["msssim"]:
                        terms["msssim"] = 1-_multiscale_ssim(x, y, components, reduce=reduce)
                if self.weights["local_std"]:
                    vp, vr = moments[2:4]
                    # Epsilon keeps derivatives finite in flat patches.
                    terms["local_std"] = reduce(((vp.clamp_min(0)+1.e-8).sqrt()
                                                 -(vr.clamp_min(0)+1.e-8).sqrt()).abs())
            if self.weights["fft_log"] or self.weights["fft_complex"]:
                a, b = torch.fft.rfft2(p, norm="ortho"), torch.fft.rfft2(r, norm="ortho")
                terms["fft_log"] = (reduce((torch.log1p(a.abs())-torch.log1p(b.abs())).abs())
                                    if self.weights["fft_log"] else zero)
                terms["fft_complex"] = reduce((a-b).abs()) if self.weights["fft_complex"] else zero
            else:
                terms.update(fft_log=zero, fft_complex=zero)
            if self.weights["lpips"]:
                xp, xr = image_planes(p).repeat(1, 3, 1, 1), image_planes(r).repeat(1, 3, 1, 1)
                terms["lpips"] = reduce(self.lpips_model(2*xp-1, 2*xr-1))
            else:
                terms["lpips"] = zero
            terms["loss"] = sum(self.weights[key]*value for key, value in terms.items())
            if self.weights["normalized_mse"]:
                terms["raw_mse"] = mse.detach()
            if split_at is not None:
                return tuple({key: value[index] for key, value in terms.items()} for index in range(2))
            return terms


def gradient_diagnostics(terms, parameters, weights=None):
    """Real per-component backprop norms and relative weighted norm shares."""
    parameters = tuple(p for p in parameters if p.requires_grad)
    weights = DEFAULT_WEIGHTS if weights is None else weights
    norms = {}
    for name, term in terms.items():
        if name == "loss" or not torch.is_tensor(term) or not term.requires_grad:
            continue
        gradients = torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
        norm = sum(float(g.detach().double().square().sum()) for g in gradients if g is not None)**.5
        norms[name] = dict(raw_norm=norm, weighted_norm=abs(float(weights.get(name, 1.)))*norm)
    total = sum(row["weighted_norm"] for row in norms.values())
    return {name: {**row, "norm_share": row["weighted_norm"]/max(total, 1.e-30)} for name, row in norms.items()}


def reconstruction_terms(prediction, reference, config=None, lpips_model=None, *, residual_scale=None):
    """Functional adapter for objectives; reuses the supplied frozen LPIPS model."""
    return ReconstructionLoss(config, lpips_model)(prediction, reference, residual_scale=residual_scale)
