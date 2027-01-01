"""Overlapping Haar readout and target-aligned supervision for full XY planes."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .detail_transport import _stencil


def window_details(x):
    """Signed orthonormal fine details at every valid 2x2 origin (stride one)."""
    a, b = x[..., :-1, :-1], x[..., :-1, 1:]
    c, d = x[..., 1:, :-1], x[..., 1:, 1:]
    return .5 * torch.cat(((a-b)+(c-d), (a-c)+(b-d), (a-b)-(c-d)), 1)


def overlap_adjoint(details):
    """Transpose of window_details, without wrap, replication or edge padding."""
    u, v, diag = details.chunk(3, 1)
    return .5 * (F.pad(u+v+diag, (0, 1, 0, 1)) + F.pad(-u+v-diag, (1, 0, 0, 1))
                 + F.pad(u-v-diag, (0, 1, 1, 0)) + F.pad(-u-v+diag, (1, 0, 1, 0)))


def null_update(observation, residual):
    """Remove the component visible to the *filtered* LR operator in FP32."""
    with torch.autocast(residual.device.type, enabled=False):
        residual = residual.float()
        return residual - observation._apply_xy(observation.right, observation.linear(residual))


def _pack(x):
    # One 2x grid site represents the four possible 2x2 window origins. The
    # extra bottom and right positions are never used during synthesis.
    x = F.pad(x, (0, 1, 0, 1))
    return F.pixel_unshuffle(x.transpose(1, 2), 2).transpose(1, 2)


def _unpack(x):
    return F.pixel_shuffle(x.transpose(1, 2), 2).transpose(1, 2)


class _Mix(nn.Module):
    def __init__(self, width, dilation=1, depth=1):
        super().__init__()
        self.norm = nn.GroupNorm(4, width)
        self.in_proj = nn.Conv3d(width, 2*width, 1)
        self.local = nn.Conv3d(2*width, 2*width, (depth, 3, 3), groups=2*width,
                               padding=(depth//2, dilation, dilation), dilation=(1, dilation, dilation))
        self.out_proj = nn.Conv3d(width, width, 1)

    def forward(self, x):
        value, gate = self.local(self.in_proj(self.norm(x))).chunk(2, 1)
        return x + self.out_proj(value * F.silu(gate))


class PhaseTransport(nn.Module):
    """Learn corrections in four overlapping phases, guided by the LR chart.

    The second-order surface is evaluated on the actual lifted intensity,
    including the bicubic base and cell means. Only LR-derived features enter.
    """

    def __init__(self, channels, flow_width, width=48):
        super().__init__()
        self.skip = nn.Conv3d(channels+flow_width, 4*32, 1)
        self.project = nn.Conv3d(32+12+8, width, 1)
        self.mixer = nn.Sequential(_Mix(width), _Mix(width, dilation=2), _Mix(width, depth=3))
        # For each window, three signed changes and one anisotropy gate.
        self.head = nn.Conv3d(width, 4*4, (1, 3, 3), padding=(0, 1, 1))
        nn.init.normal_(self.head.weight, std=.0005)
        nn.init.zeros_(self.head.bias)

    def forward(self, image, condition, context, structure, lr, scale):
        features = _unpack(self.skip(torch.cat((condition, context), 1)))
        with torch.autocast(image.device.type, enabled=False):
            x = image.float()
            half = F.avg_pool3d(x, (1, 2, 2))
            prev, nxt, top, bottom, xy = _stencil(half)
            gx, gy = .5*(nxt-prev), .5*(bottom-top)
            xx, yy = prev+nxt-2*half, top+bottom-2*half
            # Tensor encodes cos(2θ), sin(2θ) scaled by local coherence.
            cosine, sine = F.interpolate(structure[:, 5:7], size=half.shape[-3:],
                                         mode='nearest').chunk(2, 1)
            mean = .5*(xx+yy)
            direction = .5*(xx-yy)*cosine + xy*sine
            surface = torch.cat((gx, gy, mean-direction, mean+direction, xy), 1)
            geometry = torch.cat((half, (surface/scale).tanh(), cosine, sine), 1)
            phases = _pack(window_details(x)/scale)
        hidden = torch.cat((features, phases.to(features.dtype), geometry.to(features.dtype)), 1)
        response = self.head(self.mixer(self.project(hidden))).float().tanh()
        u, v, diag, gate = response.chunk(4, 1)
        # Steer Cartesian coefficients along/across the local surface. The
        # anisotropic part vanishes in isotropic tissue and is sign invariant.
        u, v = (u + .5*gate*(cosine*u + sine*v),
                v + .5*gate*(sine*u - cosine*v))
        corrections = _unpack(torch.cat((u, v, diag), 1))[..., :-1, :-1]
        # A unit DC gain per window would accumulate four times in the interior.
        # Keep a fixed normalization at the boundary so each window is zero sum.
        with torch.autocast(image.device.type, enabled=False):
            support = F.max_pool3d(lr.float(), (1, 3, 3), stride=1, padding=(0, 1, 1))
            support = F.interpolate(support/(support+.25*scale), size=x.shape[-3:], mode='nearest')
            return .25 * scale * overlap_adjoint(corrections*support[..., :-1, :-1])


def phase_readout(model, source, condition, lifted):
    branch = model.flow.pyramid.phase
    inputs = (lifted, condition, source.geo.context, source.geo.structure, source.lr)
    if model.training and torch.is_grad_enabled() and model.gradient_checkpointing:
        # Keep only the input views between forward and backward. All chunks
        # see complete planes and full depth, and normalization is per sample.
        chunks = zip(*(a.split(model.refinement_chunk or 8, 0) for a in inputs), strict=True)
        delta = torch.cat([checkpoint(branch, *chunk, model.scale, use_reentrant=False,
                                       preserve_rng_state=False) for chunk in chunks])
    else:
        delta = branch(*inputs, model.scale)
    return lifted + null_update(model.observation, delta)


def _phase_objective(prediction, reference, scale):
    """Equalize the four origins. Reward contrast only in the HR direction."""
    with torch.autocast(prediction.device.type, enabled=False):
        detail = window_details(prediction.float()) / scale
        target = window_details(reference.float()) / scale
        # Explicitly account for the one fewer valid odd origin on each axis.
        error = detail - target
        gradient = sum(F.smooth_l1_loss(error[..., i::2, j::2],
                                        torch.zeros_like(error[..., i::2, j::2]), beta=.5)
                       for i in range(2) for j in range(2)) / 4
        # Signed local transfer, not a request to amplify all fine structure.
        # Energy orthogonal to the reference cannot improve this loss.
        def pool(x):
            return F.avg_pool3d(x, (1, 5, 5), stride=(1, 2, 2), padding=(0, 2, 2),
                                count_include_pad=False)
        power = pool(target.square())
        transfer = pool(detail*target)
        floor = .25
        weight = power/(power+floor)
        deficit = (power-transfer).relu()/(power+floor)
        texture = (weight*deficit.square()).sum()/weight.sum().clamp_min(1)
        return gradient, texture


def phase_terms(model, prediction, hr, lr, lifted, squared, *, scores=None):
    scale = model.scale
    # Soft whitening caps the emphasis on weak diagonal bands. The original
    # high-frequency NMSE and full-image losses remain in the objective.
    index = (1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
    weights = (scale/model.band_std[:, 1:].clamp_min(.5*scale))[:, index].clamp(.5, 2.)
    fine = (squared[:, index]*weights).mean()/weights.mean()
    args = (prediction, hr, scale)
    if scores is not None:
        signed, texture = scores
    elif model.training and torch.is_grad_enabled() and model.gradient_checkpointing:
        signed, texture = checkpoint(_phase_objective, *args, use_reentrant=False,
                                     preserve_rng_state=False)
    else:
        signed, texture = _phase_objective(*args)
    # The unbounded null-space update is already consistent. Supervise the
    # discrepancy *introduced by clipping* and what survives the final solve.
    def excess(image):
        raw = model.observation.downsample(image)
        return ((raw-lr).abs()-model.observation_tolerance).relu().mean()/scale
    dc = excess(lifted.clamp(0, 1)) + excess(prediction)
    return dict(fine_nmse=fine, phase_gradient=signed, texture_energy=texture, dc_excess=dc)
