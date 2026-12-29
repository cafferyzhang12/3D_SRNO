"""Two-scale physical Haar readout for the second geometric transport step."""

import torch
from torch import nn
from torch.nn import functional as F

from .detail_transport import directed_curvature
from .momentum.model import HaarXY


def _subcell_basis():
    """Map 15 physical details to 4 ordered (LL, LH, HL, HH) 2x2 subcells."""
    # The native 4x4 codec uses a tensor product Haar basis, not four
    # independent copies of the 2x2 basis. Change coordinates exactly.
    h = torch.tensor([[.5, .5, .5, .5], [.5, -.5, .5, -.5],
                      [.5, .5, -.5, -.5], [.5, -.5, -.5, .5]])
    blocks = HaarXY().basis[1:].reshape(15, 2, 2, 2, 2)
    quadrants = blocks.transpose(2, 3).reshape(15, 4, 4)
    return torch.einsum('nqc,dc->dqn', quadrants, h).reshape(16, 15)


def _shuffle(x):
    return F.pixel_shuffle(x.transpose(1, 2), 2).transpose(1, 2)


def _linear(x, weight):
    return F.linear(x.movedim(1, -1), weight).movedim(-1, 1)


def _neighbors(x):
    """B,C,Z,Y,X -> B,C,9,Z,Y,X. Boundary matches are masked separately."""
    b, c, z, h, w = x.shape
    columns = F.unfold(x.transpose(1, 2).reshape(b*z, c, h, w), 3, padding=1)
    return columns.view(b, z, c, 9, h, w).permute(0, 2, 3, 1, 4, 5)


@torch.no_grad()
def match_weights(lr, scale):
    """Local patch agreement in each adjacent slice, including a no-match option."""
    with torch.autocast(lr.device.type, enabled=False):
        lr = lr.float()
        b, _, z, h, w = lr.shape
        # For each consecutive pair compute matches in both directions.
        patches = _neighbors(lr).squeeze(1)
        below = patches[:, :, :-1] - lr[:, :, 1:]
        above = patches[:, :, 1:] - lr[:, :, :-1]
        distance = torch.cat((below, above), 1).square()
        distance = F.avg_pool3d(distance, (1, 3, 3), stride=1, padding=(0, 1, 1),
                                count_include_pad=False)
        spatial = lr.new_tensor([1, 2, 1, 2, 8, 2, 1, 2, 1]).view(1, 9, 1, 1, 1)/20
        valid = _neighbors(torch.ones_like(lr[:1, :, :1])).squeeze(1)
        prior = (valid * spatial).repeat(1, 2, 1, 1, 1)
        scores = prior * torch.exp(-distance / (2*scale.float().clamp_min(.01).square()))
        prev, following = scores.chunk(2, dim=1)
        # No cyclic wrap and no missing neighbor contribution. The implicit
        # self match has unit mass and contributes zero to the difference.
        prev = F.pad(prev, (0, 0, 0, 0, 1, 0))
        following = F.pad(following, (0, 0, 0, 0, 0, 1))
        denom = 1 + (prev + following).sum(1, keepdim=True)
        return prev/denom, following/denom


def matched_context(features, lr, scale):
    """Return neighbor evidence, never copy shifted physical coefficients."""
    if lr.shape[2] < 2:
        return features * 0
    prev, following = match_weights(lr, scale)
    neighbors = _neighbors(features)
    def gather(patches, scores):
        return (patches * scores.to(features.dtype).unsqueeze(1)).sum(2)
    left = gather(neighbors[:, :, :, :-1], prev[:, :, 1:])
    right = gather(neighbors[:, :, :, 1:], following[:, :, :-1])
    mass = (prev + following).sum(1, keepdim=True).to(features.dtype)
    return (F.pad(left, (0, 0, 0, 0, 1, 0)) + F.pad(right, (0, 0, 0, 0, 0, 1))
            - mass * features)


class GatedMix(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.GroupNorm(4, width)
        self.expand = nn.Conv3d(width, 2*width, 1)
        self.spatial = nn.Conv3d(2*width, 2*width, (1, 3, 3), padding=(0, 1, 1), groups=2*width)
        self.project = nn.Conv3d(width, width, 1)

    def forward(self, x):
        value, gate = self.spatial(self.expand(self.norm(x))).chunk(2, 1)
        return x + self.project(value * F.silu(gate))


class PyramidReadout(nn.Module):
    """Correct the three coarse Haar modes, then resolve the twelve fine modes."""
    def __init__(self, width):
        super().__init__()
        self.register_buffer('basis', _subcell_basis())
        self.register_buffer('coarse_index', torch.tensor([0, 3, 4]))
        self.descriptor = nn.Conv3d(width, 8, 1)
        self.fuse = nn.Conv3d(15*4 + 8 + 8, width, (1, 3, 3), padding=(0, 1, 1))
        self.trunk = nn.Sequential(GatedMix(width), GatedMix(width))
        self.coarse = nn.Conv3d(width, 3, 1)
        self.upsample = nn.Conv3d(width, 4*20, 1)
        self.fine = nn.Sequential(GatedMix(24), nn.Conv3d(24, 3, (1, 3, 3), padding=(0, 1, 1)))
        for head in (self.coarse, self.fine[-1]):
            nn.init.normal_(head.weight, std=.001)
            nn.init.zeros_(head.bias)

    def to_subcells(self, details):
        with torch.autocast(details.device.type, enabled=False):
            return _shuffle(_linear(details.float(), self.basis))

    def from_subcells(self, cells):
        with torch.autocast(cells.device.type, enabled=False):
            packed = F.pixel_unshuffle(cells.float().transpose(1, 2), 2).transpose(1, 2)
            return _linear(packed, self.basis.T)

    def forward(self, estimate, middle, geo, lr, scale):
        spatial = matched_context(self.descriptor(geo.context), lr, scale)
        along, across = directed_curvature(middle, geo.structure)
        condition = torch.cat((estimate, estimate-middle, along, across, geo.structure, spatial), 1)
        features = self.trunk(geo.context + self.fuse(condition))
        # Confidence lives in the rotating chart. Pool it before gating physical
        # bands to avoid identifying PCA directions with fixed Haar channels.
        trust = geo.mobility.mean(1, keepdim=True)
        coarse = trust * self.coarse(features).float().tanh()
        adjusted = estimate.index_add(1, self.coarse_index, coarse)
        cells = self.to_subcells(adjusted)
        phases = _shuffle(self.upsample(features))
        fine = self.fine(torch.cat((phases, cells.to(phases.dtype)), 1)).float().tanh()
        residual = self.from_subcells(torch.cat((torch.zeros_like(cells[:, :1]), fine), 1))
        return adjusted + trust * residual


def tissue_terms(prediction, target, scale, nonedge):
    """Weight reliable interior slices, preserving real through-plane changes."""
    err = (prediction.float()-target.float()) / scale
    # Match the Hann window used in the volume readout, with a floor so each
    # boundary still receives supervision even when it has no other window.
    z = err.shape[2]
    weight = torch.hann_window(z+2, periodic=False, device=err.device)[1:-1]
    weight = (.25 + .75*weight).view(1, 1, z, 1, 1)
    mask = weight * nonedge.reshape_as(err)
    tissue = (mask * err.square()).sum() / mask.sum().clamp_min(1)
    # Penalize the difference of residuals, not the magnitude of the SR
    # gradient itself. The reference anatomy may change sharply between slices.
    if z == 1:
        return tissue, err.sum()*0
    return tissue, .5 * (err[:, :, 1:] - err[:, :, :-1]).square().mean()
