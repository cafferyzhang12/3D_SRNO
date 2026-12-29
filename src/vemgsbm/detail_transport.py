"""Conditional detail transport on a full LR grid and paired TRAIN supervision."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .public_observation import PlaneObservation


class DetailObservation(PlaneObservation):
    """Fix Haar cell means without changing the other 15 bands during lifting."""
    iterations = 24

    def __init__(self, kind, size):
        super().__init__(kind, size)
        # E replicates each LR cell into four samples. A E is square and
        # invertible for our bicubic and real Fourier decimators.
        ae = self.analysis.double().reshape(size//4, size//4, 4).sum(-1)
        right = torch.linalg.inv(ae).repeat_interleave(4, dim=0)
        self.register_buffer('cell_right', right.float())

    def lift_correction(self, x, lr):
        """A R = I, so adding R (y - A x A^T) R^T only changes cell DC."""
        return self._apply_xy(self.cell_right, self.residual(x, lr))

    def project_bounded(self, x, lr, tolerance=None):
        # Accelerate alternating projections on the image range and the LR
        # constraints. Use the minimum-norm inverse here, not the cell inverse.
        # The finite unrolled map is identical during training and evaluation.
        with torch.autocast(x.device.type, enabled=False):
            last = point = x.float()
            time = 1.
            for _ in range(self.iterations):
                current = self.project(point, lr).clamp(0, 1)
                new_time = (1 + math.sqrt(1 + 4*time*time)) / 2
                point = torch.lerp(current, last, -(time-1)/new_time)
                last, time = current, new_time
            return last


def _stencil(x):
    grid = F.pad(x, (1, 1, 1, 1, 0, 0), mode='replicate')
    left, right = grid[..., 1:-1, :-2], grid[..., 1:-1, 2:]
    up, down = grid[..., :-2, 1:-1], grid[..., 2:, 1:-1]
    dxy = (grid[..., 2:, 2:] - grid[..., :-2, 2:]
           - grid[..., 2:, :-2] + grid[..., :-2, :-2]) * .25
    return left, right, up, down, dxy


@torch.no_grad()
def structure_field(lr, scale):
    """LR slope, curvature and a regularized orientation tensor, per slice."""
    with torch.autocast(lr.device.type, enabled=False):
        x = lr.float()
        left, right, up, down, xy = _stencil(x)
        gx, gy = .5*(right-left), .5*(down-up)
        xx, yy = left+right-2*x, up+down-2*x
        grad = torch.cat((gx.square(), gy.square(), gx*gy), 1)
        jxx, jyy, jxy = F.avg_pool3d(F.pad(grad, (1, 1, 1, 1, 0, 0), mode='replicate'),
                                     (1, 3, 3), stride=1).chunk(3, 1)
        radius = torch.as_tensor(scale, device=x.device).clamp_min(1.e-3)
        trace = jxx + jyy
        regularized = trace + radius.square()
        # Double-angle encoding has no normal-vector sign discontinuity.
        return torch.cat(((torch.cat((gx, gy, xx, yy, xy), 1)/radius).tanh(),
                          (jxx-jyy)/regularized, 2*jxy/regularized, trace/regularized), 1)


@torch.no_grad()
def geometry_sites(lr, sites, fraction, generator):
    """Mix uniform sampling with LR edge sampling only for the TRAIN chart fit."""
    count = round(fraction * sites)
    total = math.prod(lr.shape[2:])
    uniform = torch.randint(total, (len(lr), sites-count), generator=generator)
    if not count:
        return uniform
    # A CPU generator keeps the fitted reference frame reproducible across ranks.
    weights = structure_field(lr, .03)[:, -1].flatten(1).cpu()
    weights = weights + 1.e-8
    chosen = torch.multinomial(weights, count, replacement=True, generator=generator)
    return torch.cat((uniform, chosen), dim=1)


def directed_curvature(detail, structure):
    """Directional second derivatives along the edge and across it."""
    left, right, up, down, xy = _stencil(detail)
    xx, yy = left+right-2*detail, up+down-2*detail
    average = .5*(xx+yy)
    anisotropy = .5*(xx-yy)*structure[:, 5:6] + xy*structure[:, 6:7]
    return average-anisotropy, average+anisotropy


class MidpointCorrection(nn.Module):
    """A second-step velocity correction conditioned on the realized midpoint."""
    def __init__(self, width):
        super().__init__()
        self.state = nn.Conv3d(4*15 + 16 + 8, width, 1)
        self.mix = nn.Sequential(nn.SiLU(), nn.Conv3d(width, width, 3, padding=1, groups=width),
                                 nn.SiLU(), nn.Conv3d(width, 15, 1))
        nn.init.normal_(self.mix[-1].weight, std=.002)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, initial, middle, feedback, geo):
        along, across = directed_curvature(middle, geo.structure)
        inputs = torch.cat((middle, middle-initial, along, across, feedback, geo.structure), 1)
        v = self.mix(geo.context+self.state(inputs)).float()
        return geo.mobility * (2 * torch.tanh(v / 2))


def edge_terms(prediction, target, scale, *, return_nonedge=False):
    """Strong foreground gradients per HR slice, using the evaluation Sobel stencil."""
    h, w = target.shape[-2:]
    with torch.autocast(target.device.type, enabled=False):
        ref = target.float().reshape(-1, 1, h, w)
        pred = prediction.float().reshape_as(ref)
        kernel = ref.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        weight = torch.stack((kernel, kernel.T))[:, None] / 8
        def gradient(image):
            return F.conv2d(F.pad(image, (1, 1, 1, 1), mode='replicate'), weight)

        with torch.no_grad():
            truth = gradient(ref)
            energy = truth.square().sum(1, keepdim=True)
            # Interpolate the p90 rank on magnitudes. Account for ties at the
            # threshold and avoid sorting all background pixels.
            fg = ref > 2/255
            mag = energy.sqrt().flatten(1)
            valid = fg.flatten(1)
            last = (valid.sum(1, keepdim=True)-1).clamp_min(0)
            top = mag.masked_fill(~valid, -1.).topk(min(h*w, (h*w-1)//10 + 2), dim=1).values
            rank = last.float() * .9
            lo, hi = rank.floor().long(), rank.ceil().long()
            threshold = top.gather(1, last-lo).lerp(top.gather(1, last-hi), rank-lo)
            # Cancellation of equal values in an FP32 Sobel convolution can
            # leave tiny positive magnitudes even for a constant plane. One
            # genuine uint16 step after the 1/8 stencil is about 1.9e-6.
            floor = 1.e-7 if return_nonedge else 0.
            mask = (valid & (mag > floor) & (mag >= threshold)).reshape_as(ref)
        # Penalize signed normal/tangent errors, not large gradient energy
        # itself. A reversed edge must never score as an exact reconstruction.
        count = mask.sum().clamp_min(1)
        edge_nmse = ((pred-ref).square()*mask).sum() / (count*scale.square())
        grad_error = (gradient(pred)-truth).square().sum(1, keepdim=True)
        edge_gradient = (grad_error*mask).sum() / ((energy*mask).sum()+count*1.e-4)
        if return_nonedge:
            return edge_nmse, edge_gradient, (fg & ~mask).reshape_as(target)
        return edge_nmse, edge_gradient
