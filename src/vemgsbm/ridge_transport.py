"""Geometry-guided subpixel correction on a complete IXI reconstruction.

The shift is a local image Taylor coefficient in HR pixel units. No spatial
resampling, reference image or alignment search is needed at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .detail_transport import _stencil
from .phase_transport import _Mix, _unpack, null_update, window_details


def _half_grid(features):
    return F.pixel_unshuffle(features.transpose(1, 2), 2).transpose(1, 2)


def _interpolate_xy(features, factor):
    # Use pixel centers, with no interpolation between different slices.
    b, c, z, h, w = features.shape
    planes = features.transpose(1, 2).reshape(b*z, c, h, w)
    up = F.interpolate(planes, scale_factor=factor, mode='bilinear', align_corners=False)
    return up.reshape(b, z, c, factor*h, factor*w).transpose(1, 2)


def image_jet(x):
    left, right, up, down, xy = _stencil(x)
    return .5*(right-left), .5*(down-up), left+right-2*x, up+down-2*x, xy


def taylor_step(jet, dx, dy):
    gx, gy, xx, yy, xy = jet
    return gx*dx + gy*dy + .5*(xx*dx.square()+yy*dy.square()) + xy*dx*dy


def steer_shift(u, v, gx, gy, orientation, scale):
    """Blend a sign-invariant LR normal tensor with the emerging HR edge.

    Both double-angle vectors are in the unit disk. The steered step has
    length at most .35 * 1.5 * sqrt(2) HR pixels for unit-bounded inputs.
    """
    c, s = orientation.chunk(2, 1)
    power = gx.square()+gy.square()
    denom = power + scale.square()
    c = (gx.square()-gy.square()+scale.square()*c)/denom
    s = (2*gx*gy+scale.square()*s)/denom
    return .35*(u+.5*(c*u+s*v)), .35*(v+.5*(s*u-c*v))


class RidgeTransport(nn.Module):
    """Combine the conditional quadratic chart, HR features and local jet."""

    def __init__(self, channels, flow_width, tangent_dim):
        super().__init__()
        # Chart state includes the actual coefficients and the normal bend.
        self.embed = nn.Sequential(
            nn.Conv3d(channels+flow_width+15+15-tangent_dim+3, 80, 1),
            _Mix(80), _Mix(80, depth=3), nn.Conv3d(80, 24, 1))
        # 24 interpolated features, 4 HR skip and 6 jet values per 2x2 cell.
        self.fuse = nn.Conv3d(64, 64, 1)
        self.local = nn.Sequential(_Mix(64), _Mix(64, dilation=2), _Mix(64, depth=3))
        self.readout = nn.Conv3d(64, 12, (1, 3, 3), padding=(0, 1, 1))
        nn.init.normal_(self.readout.weight, std=.0004)
        nn.init.zeros_(self.readout.bias)

    def forward(self, image, base, lr, texture, latent, context, local, structure, scale):
        embedding = self.embed(torch.cat((latent, context, local.to(latent.dtype),
                                          structure[:, 5:8].to(latent.dtype)), 1))
        # Unlike nearest replication, a prediction near a cell corner receives
        # features from the four adjacent LR cells, including at small contrast.
        continuous = _interpolate_xy(embedding, 2)
        with torch.autocast(image.device.type, enabled=False):
            x = image.float()
            jet = image_jet(x)
            descriptor = torch.cat((x-base.float(), *jet), 1)
            descriptor = _half_grid((descriptor/scale).asinh())
        packed = torch.cat((continuous, _half_grid(texture).to(continuous.dtype),
                            descriptor.to(continuous.dtype)), 1)
        response = self.readout(self.local(self.fuse(packed)))
        with torch.autocast(image.device.type, enabled=False):
            u, v, signed = _unpack(response.float()).tanh().chunk(3, 1)
            gx, gy = jet[:2]
            orientation = _interpolate_xy(structure[:, 5:7].float(), 4)
            dx, dy = steer_shift(u, v, gx, gy, orientation, scale)
            # Learn location separately from missing intensity. A local
            # envelope prevents the residual from amplifying blank backgrounds.
            support = F.max_pool3d(lr.float(), (1, 3, 3), stride=1, padding=(0, 1, 1))
            support = _interpolate_xy(support/(support+.25*scale), 4)
            power = gx.detach().square()+gy.detach().square()
            amplitude = scale*(1+power/(power+4*scale.square()))
            delta = support*(taylor_step(jet, dx, dy)+amplitude*signed)
            # Auxiliary normal motion is measured along the frozen gradient.
            normal = support*(gx.detach()*dx+gy.detach()*dy)/(power+scale.square()).sqrt()
            return delta, normal


def ridge_readout(model, source, condition, detail, image):
    branch = model.flow.pyramid.ridge
    with torch.autocast(image.device.type, enabled=False):
        coords = model.chart.inverse(detail, source.geo)
        bend = model.chart.bend(coords[:, :model.chart.dim], source.geo)
        local = torch.cat((coords, bend), 1)
    args = (image, source.base, source.lr, source.texture, condition,
            source.geo.context, local, source.geo.structure)
    if model.training and torch.is_grad_enabled() and model.gradient_checkpointing:
        size = min(4, model.refinement_chunk or 4)
        batches = zip(*(x.split(size) for x in args), strict=True)
        parts = [checkpoint(branch, *xs, model.scale, use_reentrant=False,
                            preserve_rng_state=False) for xs in batches]
        delta, normal = (torch.cat(group) for group in zip(*parts, strict=True))
    else:
        delta, normal = branch(*args, model.scale)
    return image + null_update(model.observation, delta), normal


def _objective(prediction, target, prior, normal, scale, floor, include_phase=False):
    with torch.autocast(prediction.device.type, enabled=False):
        # The local optical-flow proxy is a TRAIN-only, detached normal
        # component. Weak gradients cannot define a reliable displacement.
        with torch.no_grad():
            gx, gy = image_jet(prior.float())[:2]
            power = gx.square()+gy.square()
            confidence = power/(power+scale.square())
            offset = (target.float()-prior.float().clamp(0, 1))/(power+scale.square()).sqrt()
            desired = offset.clamp(-.5, .5)
        vector = (confidence*(normal-desired).square()).sum()/confidence.sum().clamp_min(1)

        # Match signed detail on all valid origins. A symmetric denominator
        # penalizes excess power as well as missing power. Use the weakest
        # TRAIN diagonal scale as a soft floor for low-contrast structure.
        estimate, truth = window_details(prediction.float()), window_details(target.float())
        difference = estimate-truth
        error = difference.square()
        def pool(x):
            if include_phase:
                # Pool XY only. Reuse the signed windows and reference power
                # for the phase loss in the packed model.
                return F.avg_pool2d(x.flatten(0, 1), 5, 2, 2, count_include_pad=False)
            return F.avg_pool3d(x, (1, 5, 5), stride=(1, 2, 2), padding=(0, 2, 2),
                                count_include_pad=False)
        energy = pool(truth.square())
        ratio = pool(error)/(pool(estimate.square())+energy+floor.square())
        weight = energy/(energy+floor.square())
        alignment = (ratio*weight).sum()/weight.sum().clamp_min(1)

        # A 2x2 window starting at index 3 crosses the native 4x4 boundary.
        # Boost both seam directions and the signed mixed derivative, without
        # padding extra windows or dividing by vanishing background variance.
        h, w = error.shape[-2:]
        row = (torch.arange(h, device=error.device)%4 == 3).float()
        col = (torch.arange(w, device=error.device)%4 == 3).float()
        spatial = (1+.5*row[:, None])*(1+.5*col[None, :])
        mixed = (error.sum(1)+error[:, 2])*.25
        detail = (mixed*spatial).mean()/(spatial.mean()*scale.square())
        if include_phase:
            # Equal weight per origin parity, including incomplete borders.
            scaled = difference/scale
            penalty = F.smooth_l1_loss(scaled, torch.zeros_like(scaled), beta=.5, reduction='none')
            gradient = sum(penalty[..., i::2, j::2].mean() for i in range(2) for j in range(2))/4
            transfer = pool(estimate*truth)
            denom = energy + .25*scale.square()
            reliability = energy/denom
            deficit = (energy-transfer).relu()/denom
            texture = (reliability*deficit.square()).sum()/reliability.sum().clamp_min(1)
            return vector, alignment, detail, gradient, texture
        return vector, alignment, detail


def ridge_terms(model, prediction, target, prior, normal):
    diagonal = model.band_std[:, (10, 11, 14, 15)].mean()
    floor = diagonal.clamp(.25*model.scale, model.scale)
    args = (prediction, target, prior.detach(), normal, model.scale, floor)
    if model.training and torch.is_grad_enabled() and model.gradient_checkpointing:
        terms = checkpoint(_objective, *args, use_reentrant=False, preserve_rng_state=False)
    else:
        terms = _objective(*args)
    return dict(zip(('ridge_vector', 'ridge_alignment', 'ridge_detail'), terms, strict=True))
