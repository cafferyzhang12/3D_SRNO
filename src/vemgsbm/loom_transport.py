"""Residual polarity and magnitude in the twelve finest XY Haar bands."""
import torch
from torch import nn
from torch.nn import functional as F

from .momentum.model import HaarXY


FINE = (2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)


def adjacent(features, lr, scale):
    """Adjacent-plane feature differences, discounted by LR patch mismatch.

    Compare each pair once. Retain the mean change and disagreement, without
    treating depth boundaries as paired or assuming a preferred slice order.
    """
    with torch.no_grad(), torch.autocast(lr.device.type, enabled=False):
        dist = (lr[:, :, 1:].float()-lr[:, :, :-1].float()).square()
        if lr.size(2) == 1:
            return features*0, features*0
        dist = F.avg_pool3d(dist, (1, 3, 3), 1, (0, 1, 1), count_include_pad=False)
        weight = (scale.square()/(scale.square()+dist)).to(features.dtype)
    delta = (features[:, :, 1:]-features[:, :, :-1])*weight
    next_change = F.pad(delta, (0, 0, 0, 0, 0, 1))
    prev_change = F.pad(-delta, (0, 0, 0, 0, 1, 0))
    return .5*(next_change+prev_change), .5*(next_change-prev_change).abs()


class FineInnovation(nn.Module):
    """Predict missing *signed* detail relative to the existing Weave estimate."""
    def __init__(self):
        super().__init__()
        self.register_buffer('basis', HaarXY().basis[list(FINE)].contiguous())
        self.compress = nn.Conv2d(128, 32, 1)
        # 32 local features + two 32-channel depth statistics + 12 current
        # coefficients + 4 pooled geometry confidences per native LR site.
        self.mix = nn.Sequential(nn.Conv2d(112, 96, 1), nn.GroupNorm(6, 96), nn.SiLU(),
                                 nn.Conv2d(96, 64, 3, padding=1), nn.SiLU())
        self.head = nn.Conv2d(64, 24, 3, padding=1)
        nn.init.normal_(self.head.weight, std=.0004)
        nn.init.zeros_(self.head.bias)

    def encode(self, image):
        planes = image.flatten(0, 2).unsqueeze(1)
        cells = F.pixel_unshuffle(planes, 4)
        return F.linear(cells.movedim(1, -1), self.basis).movedim(-1, 1)

    def decode(self, fine, reference):
        cells = F.linear(fine.movedim(1, -1), self.basis.T).movedim(-1, 1)
        return F.pixel_shuffle(cells, 4).reshape_as(reference)

    def forward(self, shared, image, trust, lr, scale, *, single=False):
        b, _, z, h, w = lr.shape
        local = self.compress(shared)
        planes = local.view(b, z, 32, h, w).transpose(1, 2)
        if single:
            change = disagreement = torch.zeros_like(local)
        else:
            stats = adjacent(planes, lr, scale)
            change, disagreement = (v.transpose(1, 2).reshape_as(local) for v in stats)
        with torch.no_grad(), torch.autocast(lr.device.type, enabled=False):
            current = (self.encode(image.float())/scale).asinh()
            confidence = F.pixel_unshuffle(F.avg_pool2d(trust.reshape(b*z, 1, h*4, w*4), 2), 2)
        inputs = torch.cat((local, change, disagreement, current.to(local), confidence.to(local)), 1)
        response = self.head(self.mix(inputs.contiguous(memory_format=torch.channels_last)))
        with torch.autocast(lr.device.type, enabled=False):
            sign, magnitude = response.float().chunk(2, 1)
            sign = sign.tanh()
            magnitude = 2*torch.sigmoid(magnitude-1.)
            # Retain a weak-tissue floor. No amplification by inverse contrast,
            # and no neighboring HR pixel is inserted into the target plane.
            low = lr.float().reshape(b*z, 1, h, w).clamp_min(0)
            support = low/(low+.35*scale)
            gain = support*(1-.55*confidence.mean(1, keepdim=True))
            pulse = self.decode(scale*gain*sign*magnitude, image)
        return pulse, sign, magnitude


def innovation_terms(head, rough, sign, magnitude, hr, scale, proposal, detail, target):
    """Signed Brier regression with an amplitude-weighted direction target.

    For a bounded signed residual r the population minimizers are E|r| and
    E[r]/E|r|, so their product cancels ambiguous signs instead of adding
    missing energy unconditionally. The reference estimate is stop-gradient.
    """
    with torch.no_grad():
        residual = (head.encode(hr.float()-rough.detach())/scale).clamp(-2., 2.)
        amplitude = residual.abs()
    polarity = (amplitude*(sign-residual.sign()).square()).mean()
    size = (magnitude-amplitude).square().mean()
    # Discourage damage to individual bands even if subsequent heads can
    # compensate. Do not backpropagate through the comparison threshold.
    before = (proposal.detach()-target).square().mean((-1, -2))
    after = (detail-target).square().mean((-1, -2))
    return dict(polarity=polarity, magnitude=size, pyramid_excess=(after-before).relu().mean())


@torch.no_grad()
def texture_stats(case, volume, scale):
    """Audit the final blended slices only. Never used to condition a prediction."""
    import numpy as np
    from .mri_data import read_plane
    from .detail_transport import structure_field, edge_terms

    def read(paths):
        planes = [read_plane(path, case.normalization_scale, case.normalization_offset,
                             channel_policy=case.channel_policy, expected_bits=case.bits)
                  for path in paths]
        return torch.as_tensor(np.stack(planes), device=scale.device, dtype=torch.float32)[None, None]

    lr, hr = read(case.lq), read(case.hq)
    sr = torch.tensor(np.array(volume, copy=True), device=scale.device, dtype=torch.float32)[None, None]
    ordinary = edge_terms(sr, hr, scale, return_nonedge=True)[2]
    strength = structure_field(lr, scale)[:, 5:7].norm(dim=1, keepdim=True)
    strength = F.interpolate(strength, scale_factor=(1, 4, 4), mode='nearest')
    def high(x):
        return x-F.avg_pool3d(x, (1, 3, 3), 1, (0, 1, 1), count_include_pad=False)
    pred, truth = high(sr), high(hr)
    error = (pred-truth).square()
    terms = (pred.square(), truth.square(), pred*truth, error, error*(pred*truth < 0))
    return {name: torch.stack([mask.sum(), *((term*mask).sum(dtype=torch.float64)
                                                for term in terms)]).tolist()
            for name, mask in [('interior', ordinary), ('weak', ordinary & (strength < .35)),
                               ('strong', ordinary & (strength > .7))]}
