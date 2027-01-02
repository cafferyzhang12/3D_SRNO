"""Confidence-routed detail recovery on the native 4x LR grid.

All three heads see the same pre-correction image. Only the supervision
and the small training probes at the end of this file use a reference.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .phase_transport import null_update, overlap_adjoint
from .ridge_transport import _interpolate_xy, image_jet, steer_shift, taylor_step


def _planes(x):
    b, c, z, h, w = x.shape
    return x.transpose(1, 2).reshape(b*z, c, h, w)


def _unpack(x, b):
    x = F.pixel_shuffle(x, 4)
    return x.reshape(b, -1, *x.shape[1:]).transpose(1, 2)


def _groups(x):
    # Each head is one spatial residue class. Tokens stay in the same
    # plane of the same sample even at the image boundary.
    n, c, h, w = x.shape
    return (x.reshape(n, c, h//4, 4, w//4, 4).permute(0, 3, 5, 2, 4, 1)
            .reshape(n, 16, h*w//16, c).contiguous())


def _opposite(x):
    n, _, count, c = x.shape
    return x.reshape(n, 4, 4, count, c).roll((2, 2), (1, 2)).reshape_as(x)


def retrieve(descriptor, values, support):
    """Cross-attend to 1/16 of a plane, excluding the query's own site.

    The final value channel measures attended foreground mass. Empty banks
    have exactly zero response. Keep the fused SDPA path free of masks.
    """
    n, _, h, w = descriptor.shape
    q = F.normalize(descriptor.float(), dim=1, eps=1.e-5).to(descriptor.dtype)
    v = torch.cat((values*support, support), 1).to(q.dtype)
    if h % 4 or w % 4:
        pad = (0, -w % 4, 0, -h % 4)
        q, v = F.pad(q, pad), F.pad(v, pad)
    hp, wp = q.shape[-2:]
    q = _groups(q)
    bank = F.scaled_dot_product_attention(q, _opposite(q), _opposite(_groups(v)), scale=8.)
    bank = (bank.reshape(n, 4, 4, hp//4, wp//4, -1).permute(0, 5, 3, 1, 4, 2)
            .reshape(n, -1, hp, wp)[..., :h, :w])
    return torch.cat((bank[:, :-1]/(.125 + bank[:, -1:]), bank[:, -1:]), 1)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Sequential(nn.GroupNorm(8, 128), nn.Conv2d(128, 64, 1),
                                 nn.SiLU(), nn.Conv2d(64, 128, 3, padding=1))

    def forward(self, x):
        return x + self.mix(x)


def packed_head(width, channels):
    head = nn.Conv2d(width, 16*channels, 3, padding=1)
    nn.init.normal_(head.weight, std=.0004)
    nn.init.zeros_(head.bias)
    return head


class PackedPhase(nn.Module):
    def __init__(self, channels, flow_width, tangent_dim):
        super().__init__()
        # All 16 HR sites are retained for the four texture skip channels,
        # base residual and two slopes. Include the chart and its normal bend.
        size = channels + flow_width + (30-tangent_dim) + 8 + 16*7
        self.encoder = nn.Sequential(nn.Conv2d(size, 128, 1), _Block(), _Block(), _Block())
        self.head = packed_head(128, 3)

    def forward(self, condition, context, structure, local, texture, jet):
        pieces = [_planes(x) for x in (condition, context, structure, local)]
        pieces.extend(F.pixel_unshuffle(_planes(x), 4) for x in (texture, jet))
        x = torch.cat([t.to(condition.dtype) for t in pieces], 1)
        shared = self.encoder(x.contiguous(memory_format=torch.channels_last))
        return shared, self.head(shared)


class TissueHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Conv2d(128, 64, 1)
        self.decode = nn.Sequential(nn.Conv2d(64, 64, 1), nn.SiLU(), packed_head(64, 1))

    def forward(self, shared, support, *, local_only=False):
        # Only the high-pass residual of a learned descriptor travels between
        # sites. Absolute intensities and raw image patches remain local.
        q, v, local = self.encode(shared).split((16, 16, 32), 1)
        v = v - F.avg_pool2d(v, 3, 1, 1, count_include_pad=False)
        remote = torch.zeros_like(q) if local_only else retrieve(q, v[:, :15], support.to(q.dtype))
        return self.decode(torch.cat((local, v, remote), 1))


@torch.no_grad()
def confidence(gx, gy, orientation, scale):
    """Sign-invariant agreement of the HR normal and the LR structure tensor."""
    c, s = orientation.chunk(2, 1)
    power = gx.square()+gy.square()
    alignment = c*(gx.square()-gy.square())+2*s*gx*gy
    return ((.65*power+.35*alignment)/(power+scale.square())).clamp(0., 1.)


def _corrections(branch, image, base, lr, texture, condition, context, local, structure, scale,
                 probe=None):
    with torch.autocast(image.device.type, enabled=False):
        x = image.float()
        jet = image_jet(x)
        gx, gy = jet[:2]
        descriptor = (torch.cat((x-base.float(), gx, gy), 1)/scale).asinh()
        # Suppress background both in the bank and at synthesis.
        low = _planes(lr.float()).clamp_min(0.)
        bank = low/(low+.5*scale)
        envelope = F.max_pool2d(low, 3, 1, 1)
        support = _interpolate_xy((envelope/(envelope+.25*scale)).reshape_as(lr), 4)
    shared, phase = branch.phase(condition, context, structure, local, texture, descriptor)
    motion = branch.ridge(shared)
    tissue = branch.tissue(shared, bank, local_only=probe == 'no_remote')
    with torch.autocast(image.device.type, enabled=False):
        coef = _unpack(phase.float(), len(x)).tanh()
        wave = .25*scale*overlap_adjoint((coef*support)[..., :-1, :-1])
        u, v, signed = _unpack(motion.float(), len(x)).tanh().chunk(3, 1)
        direction = _interpolate_xy(structure[:, 5:7].float(), 4)
        trust = confidence(gx, gy, direction, scale)
        geometry = support*(.08+.92*trust)
        dx, dy = steer_shift(u, v, gx, gy, direction, scale)
        motion_term = gx*dx+gy*dy if probe == 'linear_shift' else taylor_step(jet, dx, dy)
        ridge = geometry*(motion_term + scale*(1+trust)*signed)
        normal = geometry*(gx.detach()*dx+gy.detach()*dy) / (
            gx.detach().square()+gy.detach().square()+scale.square()).sqrt()
        # Same LR-derived evidence routes the complementary budget. A floor
        # retains a learning signal for weak, non-directional tissue.
        strength = _interpolate_xy(structure[:, 7:8].float(), 4)
        interior = support*(1-.92*trust)*(.25+.75*strength)
        fill = interior*scale*_unpack(tissue.float(), len(x)).tanh()
        # Freeze the inputs to the last head for independent leave-one-out
        # probes. The interventions below remove only the indicated summand.
        rough = (x+wave+ridge+fill).detach() if hasattr(branch, 'loom') else None
        if probe == 'no_wave':
            wave = torch.zeros_like(wave)
        if probe == 'no_ridge':
            ridge = torch.zeros_like(ridge)
        if probe == 'no_tissue':
            fill = torch.zeros_like(fill)
    if rough is None:
        return wave, ridge, fill, normal
    pulse, sign, size = branch.loom(shared, rough, trust, lr, scale, single=probe == 'no_depth')
    if probe == 'no_innovation':
        pulse = torch.zeros_like(pulse)
    return wave, ridge, fill, normal, pulse, sign, size


def weave_readout(model, source, condition, detail, before, diagnostics, probe=None):
    branch = model.flow.pyramid
    with torch.autocast(before.device.type, enabled=False):
        coords = model.chart.inverse(detail, source.geo)
        bend = model.chart.bend(coords[:, :model.chart.dim], source.geo)
        local = torch.cat((coords, bend), 1)
    args = (before, source.base, source.lr, source.texture, condition,
            source.geo.context, local, source.geo.structure)
    if model.training and torch.is_grad_enabled() and model.gradient_checkpointing:
        batches = zip(*(x.split(16) for x in args), strict=True)
        parts = [checkpoint(_corrections, branch, *batch, model.scale, use_reentrant=False,
                            preserve_rng_state=False) for batch in batches]
        outputs = tuple(torch.cat(group) for group in zip(*parts, strict=True))
    else:
        outputs = _corrections(branch, *args, model.scale, probe)
    wave, ridge, fill, normal = outputs[:4]
    # The LR projector is linear. Apply it once to the sum of all corrections.
    residual = wave+ridge+fill
    if model.loom_arm:
        pulse, sign, size = outputs[4:]
        if diagnostics:
            with torch.no_grad():
                rough = before + null_update(model.observation, residual)
        residual = residual + pulse
    lifted = before + null_update(model.observation, residual)
    if not diagnostics:
        return lifted, before
    with torch.no_grad():
        partial = torch.cat((wave[:1], wave[:1]+ridge[:1]))
        probes = before[:1] + null_update(model.observation, partial)
        if model.loom_arm:
            probes = (torch.cat((probes, rough[:1])), rough, sign, size)
    return lifted, before, probes, normal


def regional_terms(prediction, target, base, nonedge, floor):
    """Compare signed texture locally and trade off the two foreground risks.

    Each slab has its own fixed bicubic difficulty for each region. The L2
    norm of these two relative MSEs puts the larger marginal weight on the
    region lagging behind. Neither the masks nor the denominators are learned.
    """
    def smooth(x, size):
        return F.avg_pool2d(_planes(x), size, 1, size//2, count_include_pad=False).reshape_as(x)

    with torch.no_grad():
        energy = smooth((target-smooth(target, 3)).square(), 5)
        edge = (target > 2/255) & ~nonedge
        reference = (base.float().clamp(0., 1.)-target).square() + floor.square()
    residual = prediction-target
    high = residual-smooth(residual, 3)
    texture = ((high.square()/(energy+floor.square()))*nonedge).sum()/nonedge.sum().clamp_min(1)
    error = residual.square()
    def relative(mask):
        axes = (1, 2, 3, 4)
        return (error*mask).sum(axes)/(reference*mask).sum(axes).clamp_min(1.e-8)
    risks = torch.stack((relative(edge), relative(nonedge)))
    return texture, torch.linalg.vector_norm(risks, dim=0).mean()


def weave_terms(model, prediction, hr, lr, lifted, squared, before, normal, nonedge, base):
    from .phase_transport import phase_terms
    from .ridge_transport import _objective
    scale = model.scale
    floor = model.band_std[:, (10, 11, 14, 15)].mean().clamp(.25*scale, scale)
    args = (prediction, hr, before.detach(), normal, scale, floor, True)
    if model.training and torch.is_grad_enabled() and model.gradient_checkpointing:
        scores = checkpoint(_objective, *args, use_reentrant=False, preserve_rng_state=False)
    else:
        scores = _objective(*args)
    result = phase_terms(model, prediction, hr, lr, lifted, squared, scores=scores[3:])
    interior, balance = regional_terms(prediction, hr, base, nonedge, floor)
    result.update(ridge_vector=scores[0], ridge_alignment=scores[1], ridge_detail=scores[2],
                  interior_detail=interior, region_balance=balance)
    return result


@torch.no_grad()
def probe_gains(model, midpoint, before, probes, prediction, target, lr, nonedge):
    """One batched guarded solve for four probes on the same TRAIN slab."""
    images = torch.cat((midpoint[:1], before[:1], probes))
    projected = model.observation.project_bounded(images, lr[:1].expand(len(images), -1, -1, -1, -1))
    errors = (torch.cat((projected[1:], prediction[:1]))-target[:1]).square()
    prior, phase, ridge, *tail = errors.mean((1, 2, 3, 4)).unbind()
    mask = nonedge[:1]
    tissue, final, *end = ((errors[2:]*mask).sum((1, 2, 3, 4))/mask.sum().clamp_min(1)).unbind()
    extra = {}
    if model.loom_arm:
        extra.update(innovation_prior_mse=tail[0], innovation_mse_gain=tail[0]-tail[1],
                     ordinary_prior_mse=final, ordinary_mse_gain=final-end[0])
    return projected[:1], dict(phase_prior_mse=prior, phase_mse_gain=prior-phase,
                               ridge_prior_mse=phase, ridge_mse_gain=phase-ridge,
                               tissue_prior_mse=ridge, tissue_mse_gain=ridge-tail[0],
                               interior_prior_mse=tissue, interior_mse_gain=tissue-final, **extra)
