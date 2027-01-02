"""MRI XY ×4 conditional flow in a moving second-order Haar chart."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .hybrid import IsoHATBridge25D
from .observation_v6 import ObservationV6


LOOM_ARMS = ('A', 'B', 'C', 'D', 'E')
VAL_PROBES = ('no_pyramid', 'no_wave', 'no_ridge', 'no_tissue', 'no_remote',
              'reset_state', 'no_feedback', 'dc0', 'dc24', 'no_depth',
              'no_innovation', 'linear_shift')


def validate_flow(cfg):
    model, train = cfg['model'], cfg['train']
    if (train.get('main_only') is not True or cfg['sampling'].get('solver') != 'euler'
            or cfg['sampling']['steps'] != 2 or train.get('self_conditioned_bridge')
            or cfg.get('atlas_weight') or cfg.get('jetatlas') or model.get('detail_bridge')
            or model.get('residual_correction') or train.get('bridge_weight')
            or not cfg.get('use_band_whitening', True) or model.get('state_codec') != 'pixel_unshuffle'):
        raise ValueError('Geometric flow needs a single two-step Euler readout and a whitened phase prior')
    geometry = cfg.get('geometry', {})
    for key, minimum in [('calibration_cases', 2), ('sites_per_case', 1)]:
        if type(geometry.get(key)) is not int or geometry[key] < minimum:
            raise ValueError(f'Invalid geometry.{key}')
    pyramid = model.get('pyramid_transport', False)
    phase = model.get('phase_transport', False)
    ridge = model.get('ridge_transport', False)
    weave = model.get('weave_transport', False)
    arm = model.get('loom_arm')
    if arm is not None and (arm not in LOOM_ARMS or not weave):
        raise ValueError('Loom requires a registered Weave arm')
    if type(weave) is not bool or (weave and not ridge):
        raise ValueError('Weave transport requires ridge transport')
    if type(ridge) is not bool or (ridge and not phase):
        raise ValueError('Ridge transport requires phase transport')
    if type(phase) is not bool or (phase and (not pyramid or model.get('observation_model') != 'bicubic4')):
        raise ValueError('Phase transport requires full-plane bicubic pyramid transport')
    if type(pyramid) is not bool or (pyramid and not model.get('detail_transport')):
        raise ValueError('The Haar pyramid requires detail transport')
    if pyramid:
        slabs = geometry.get('slabs_per_case')
        width = model.get('flow_width', 48)
        if (type(slabs) is not int or slabs < 2 or type(width) is not int or width < 8 or width % 4
                or cfg['data']['patch_size'][0] < 2):
            raise ValueError('Invalid pyramid width or TRAIN slab configuration')
    elif 'slabs_per_case' in geometry:
        raise ValueError('Stratified calibration requires pyramid transport')
    if model.get('detail_transport', False):
        fraction = geometry.get('edge_fraction')
        if (model['detail_transport'] is not True or model.get('observation_model') not in ('bicubic4', 'fourier4')
                or not train.get('require_full_plane') or train.get('initial_ema')
                or type(fraction) not in (int, float) or not 0 < fraction < 1):
            raise ValueError('Detail transport needs full-plane observations, mixed TRAIN sites and a fresh run')
        weights = cfg.get('detail_loss', {})
        expected = {'edge_nmse', 'edge_gradient', 'correction', 'range_penalty'}
        if pyramid:
            expected.update(('tissue_nmse', 'z_nmse'))
        if phase:
            expected.update(('fine_nmse', 'phase_gradient', 'texture_energy', 'dc_excess'))
        if ridge:
            expected.update(('ridge_vector', 'ridge_alignment', 'ridge_detail'))
        if weave:
            expected.update(('interior_detail', 'region_balance'))
        if arm:
            expected.update(('polarity', 'magnitude', 'pyramid_excess'))
        if set(weights) != expected or any(
                type(w) not in (int, float) or not math.isfinite(w) or w <= 0 for w in weights.values()):
            raise ValueError('Expected positive detail transport loss weights')
    elif cfg.get('detail_loss') or geometry.get('edge_fraction'):
        raise ValueError('Detail transport settings require model.detail_transport')
    losses = cfg.get('flow_loss', {})
    if set(losses) != {'flow_matching', 'hf_nmse', 'coarse_nmse', 'mean_nmse',
                       'midpoint_nmse', 'uncertainty_loss'} or any(
                           type(w) not in (int, float) or not math.isfinite(w) or
                           (w != 0 if k == 'flow_matching' and arm in ('D', 'E') else w <= 0)
                           for k, w in losses.items()):
        raise ValueError('Expected positive geometric flow loss weights except for D/E FM')


@torch.no_grad()
def fit_frame(rows, stats, dim, seed):
    """Global orthonormal reference and normal quadratic initializer on TRAIN only."""
    from .jetatlas_v5 import _regress

    if stats['identity']['split'] != 'train' or rows.ndim != 2 or rows.shape[1] != 15:
        raise ValueError('Expected TRAIN rows of 15 physical Haar details')
    q = (rows.double() - stats['mean'][1:]) / (stats['state_std'][0] + 1.e-6)
    if len(q) < (dim+1)*(dim+2)//2+1 or not torch.isfinite(q).all():
        raise ValueError('Insufficient finite TRAIN rows for a quadratic chart')
    spectrum, frame = torch.linalg.eigh(q.T @ q / len(q))
    frame = frame.flip(1)
    # Fix the PCA polarity for reproducible initialization across eigensolvers.
    frame *= frame[frame.abs().argmax(0), torch.arange(15)].sign()
    indices = torch.randperm(len(q), generator=torch.Generator().manual_seed(seed))[:49152]
    coords = q[indices] @ frame
    weights = q.new_full((len(coords),), 1 / len(coords))
    fit = _regress(coords[:, :dim], coords[:, dim:], weights, 15-dim, 15)
    # Use only the quadratic jet. The local conditional origin and rotations
    # replace the intercept and first derivative. Limit cold-start displacement.
    form = fit[3].T
    form = form * (.08 / form.norm().clamp_min(.08))
    report = dict(sites=len(q), regression_sites=len(coords), ridge=float(fit[9]),
                  tangent_energy=float(spectrum[-dim:].sum()/spectrum.sum().clamp_min(1.e-12)),
                  form_norm=float(form.norm()))
    return dict(frame=frame.float(), form=form.float()), report


def _linear(x, matrix):
    return F.linear(x.movedim(1, -1), matrix).movedim(-1, 1)


def _head(width, n):
    head = nn.Conv3d(width, n, 1)
    nn.init.normal_(head.weight, std=.001)
    nn.init.zeros_(head.bias)
    return head


@dataclass
class LocalGeometry:
    context: torch.Tensor
    origin: torch.Tensor
    rotations: tuple
    gain: torch.Tensor
    uncertainty: torch.Tensor
    structure: torch.Tensor | None = None

    @property
    def mobility(self):
        # Reconstructing harder cases may not relax its own trust region.
        return .12 + .88 * self.uncertainty.detach()


class ConditionalChart(nn.Module):
    """R G2 G1 [z, n + B_y(z)] + mu_y. An exact, triangular inverse for any z."""

    def __init__(self, channels, prior_width, width, dim, detail_transport=False):
        super().__init__()
        self.mode = 'quadratic'
        self.dim = dim
        self.fine = nn.Conv3d(prior_width, width, 1)
        self.coarse = nn.Sequential(nn.Conv3d(channels, width, 1), nn.SiLU(),
                                    nn.Conv3d(width, width, 3, padding=1, groups=width))
        self.fuse = nn.Sequential(nn.SiLU(), nn.Conv3d(width, width, 1), nn.SiLU())
        self.local = _head(width, 15 + 2*dim + 15)
        self.uncertainty = nn.Conv3d(width, 15, 1)
        i, j = torch.triu_indices(dim, dim)
        self.register_buffer('i', i)
        self.register_buffer('j', j)
        self.register_buffer('factors', torch.where(i == j, 1., math.sqrt(2.)).view(1,-1,1,1,1))
        self.register_buffer('frame', torch.eye(15))
        self.register_buffer('form', torch.zeros(15-dim, len(i)))
        self.form_delta = nn.Parameter(torch.randn_like(self.form)*.0002)
        if detail_transport:
            self.structure_features = nn.Conv3d(8, width, 1, bias=False)

    def forward(self, condition, features, structure=None):
        small = F.avg_pool3d(condition, (1, 2, 2), ceil_mode=True)
        multiscale = F.interpolate(self.coarse(small), size=features.shape[2:], mode='nearest')
        combined = multiscale + self.fine(features)
        if structure is not None:
            combined = combined + self.structure_features(structure)
        context = self.fuse(combined)
        origin, angles, scales = self.local(context).float().split([15, 2*self.dim, 15], 1)
        if self.mode == 'fixed':
            origin, angles, scales = map(torch.zeros_like, (origin, angles, scales))
        angles = (.4 * angles.tanh()).chunk(2, 1)
        rotations = tuple((angle.cos(), angle.sin()) for angle in angles)
        return LocalGeometry(context, .35*origin.tanh(), rotations, 1+.6*scales.tanh(),
                             self.uncertainty(context).float().sigmoid(), structure)

    def rotate(self, value, geo, inverse=False):
        d = self.dim
        z, n = value.split((d, 15-d), 1)
        # Two disjoint-within-layer sets of tangent/normal Givens pairs.
        for layer in ((1, 0) if inverse else (0, 1)):
            cosine, sine = geo.rotations[layer]
            if inverse:
                sine = -sine
            offset = layer*(15-2*d)
            a, b, c = n.split((offset, d, 15-2*d-offset), 1)
            z, b = cosine*z - sine*b, sine*z + cosine*b
            n = torch.cat((a, b, c), 1)
        return torch.cat((z, n), 1)

    def bend(self, z, geo):
        if self.mode != 'quadratic':
            return torch.zeros_like(geo.origin[:, self.dim:])
        # Diagonal scaling on both sides gives a conditional symmetric form.
        t = z * geo.gain[:, :self.dim]
        quadratic = t.index_select(1, self.i) * t.index_select(1, self.j)
        design = quadratic * (self.factors / (1 + t.square().sum(1, keepdim=True)/9))
        return _linear(design, self.form + self.form_delta) * geo.gain[:, self.dim:]

    def decode(self, coords, geo):
        with torch.autocast(coords.device.type, enabled=False):
            z, n = coords.float().split((self.dim, 15-self.dim), 1)
            bend = self.bend(z, geo)
            local = self.rotate(torch.cat((z, n + bend), 1), geo)
            return geo.origin + _linear(local, self.frame), bend

    def inverse(self, detail, geo):
        with torch.autocast(detail.device.type, enabled=False):
            local = self.rotate(_linear(detail.float()-geo.origin, self.frame.T), geo, True)
            z, n = local.split((self.dim, 15-self.dim), 1)
            return torch.cat((z, n-self.bend(z, geo)), 1)


class Velocity(nn.Module):
    """Shared conditional transport field on the native LR grid."""
    def __init__(self, width):
        super().__init__()
        self.inputs = nn.Conv3d(48, width, 1)
        self.mix = nn.Sequential(nn.SiLU(), nn.Conv3d(width, width, 3, padding=1, groups=width),
                                 nn.SiLU(), nn.Conv3d(width, width, 1))
        self.output = nn.Sequential(nn.SiLU(), _head(width, 15))

    def forward(self, offset, detail, dc, geo, time):
        t = time.expand_as(dc)
        values = torch.cat((offset, detail, geo.uncertainty.detach(), dc, t, t*(1-t)), 1)
        features = geo.context + self.inputs(values)
        velocity = self.output(features + self.mix(features)).float()
        return geo.mobility * (3 * torch.tanh(velocity / 3))


@dataclass
class Source:
    base: torch.Tensor
    lr: torch.Tensor
    raw_mean: torch.Tensor
    mean: torch.Tensor
    dc: torch.Tensor
    center: torch.Tensor
    geo: LocalGeometry
    texture: torch.Tensor | None = None


class GeometricFlowSR25D(IsoHATBridge25D):
    geometric_flow = True

    def __init__(self, dim=128, bridge_width=96, tangent_dim=6, flow_width=48, source_std=.18,
                 observation_model='box4', observation_size=None, detail_transport=False,
                 pyramid_transport=False, phase_transport=False, ridge_transport=False,
                 weave_transport=False, loom_arm=None, **kwargs):
        super().__init__(dim=dim, bridge_width=bridge_width, **kwargs)
        if (type(tangent_dim) is not int or not 5 <= tangent_dim <= 7 or not 0 < source_std <= 1
                or self.residual_correction or self.detail_bridge or self.solver != 'euler'
                or self.state_codec != 'pixel_unshuffle' or not self.use_band_whitening):
            raise ValueError('Invalid geometric flow prior, chart dimension or source scale')
        # Fold the old zero-state convolution and t=0 embedding into constants.
        del self.state, self.time
        self.start_offset = nn.Parameter(torch.zeros(1, bridge_width, 1, 1, 1))
        self.start_mod = nn.Parameter(torch.zeros(1, bridge_width*2, 1, 1, 1))
        self.detail_transport = detail_transport
        self.pyramid_transport = pyramid_transport
        self.phase_transport = phase_transport
        self.ridge_transport = ridge_transport
        self.weave_transport = weave_transport
        self.loom_arm = loom_arm
        if loom_arm is not None and (loom_arm not in LOOM_ARMS or not weave_transport):
            raise ValueError('Loom requires a registered Weave arm')
        if weave_transport and not ridge_transport:
            raise ValueError('Weave transport requires ridge transport')
        if ridge_transport and not phase_transport:
            raise ValueError('Ridge transport requires phase transport')
        if phase_transport and (not pyramid_transport or observation_model != 'bicubic4'):
            raise ValueError('Phase transport requires bicubic pyramid transport')
        if pyramid_transport and not detail_transport:
            raise ValueError('The Haar pyramid requires detail transport')
        self.chart = ConditionalChart(dim, bridge_width, flow_width, tangent_dim, detail_transport)
        if loom_arm in ('B', 'C', 'E'):
            self.chart.mode = 'fixed' if loom_arm == 'C' else 'affine'
            self.chart.form_delta.requires_grad_(False)
            if loom_arm == 'C':
                self.chart.local.requires_grad_(False)
        self.flow = Velocity(flow_width)
        self.source_std = source_std
        self.whole_plane = observation_model != 'box4'
        if detail_transport:
            from .detail_transport import DetailObservation, MidpointCorrection
            if not self.whole_plane:
                raise ValueError('Detail transport requires a public full-plane operator')
            if phase_transport:
                from .precision_observation import PrecisionObservation
                self.observation = PrecisionObservation(observation_model, observation_size)
            else:
                self.observation = DetailObservation(observation_model, observation_size)
            self.flow.corrector = MidpointCorrection(flow_width)
            if pyramid_transport:
                from .pyramid_transport import PyramidReadout
                self.flow.pyramid = PyramidReadout(flow_width)
                if weave_transport:
                    from .weave_transport import PackedPhase, TissueHead, packed_head
                    self.refinement.texture = nn.Conv3d(self.refinement.output.in_channels, 4, 1)
                    self.flow.pyramid.phase = PackedPhase(dim, flow_width, tangent_dim)
                    self.flow.pyramid.ridge = packed_head(128, 3)
                    self.flow.pyramid.tissue = TissueHead()
                    if loom_arm:
                        from .loom_transport import FineInnovation
                        self.flow.pyramid.loom = FineInnovation()
                elif phase_transport:
                    from .phase_transport import PhaseTransport
                    self.flow.pyramid.phase = PhaseTransport(dim, flow_width)
                    if ridge_transport:
                        from .ridge_transport import RidgeTransport
                        self.refinement.texture = nn.Conv3d(self.refinement.output.in_channels, 4, 1)
                        self.flow.pyramid.ridge = RidgeTransport(dim, flow_width, tangent_dim)
        elif self.whole_plane:
            from .public_observation import PlaneObservation
            self.observation = PlaneObservation(observation_model, observation_size)
        else:
            self.observation = ObservationV6()
        self.register_buffer('observation_tolerance', torch.zeros(()))

    @torch.no_grad()
    def set_band_statistics(self, payload):
        frame, form = payload['frame'], payload['form']
        tol = float(payload['observation_tolerance'])
        if (frame.shape != self.chart.frame.shape or form.shape != self.chart.form.shape
                or not torch.allclose(frame.T @ frame, torch.eye(15, device=frame.device), atol=1.e-5)
                or not torch.isfinite(form).all() or not 0 <= tol <= 5/255 + 1.e-8
                or not (payload['state_std'] == payload['state_std'][0]).all()):
            raise ValueError('Invalid TRAIN frame, quadratic form, shared scale or observation tolerance')
        super().set_band_statistics(payload)
        self.chart.frame.copy_(frame)
        self.chart.form.copy_(form)
        self.observation_tolerance.fill_(tol)

    @torch.no_grad()
    def import_prior(self, saved):
        names = ('lr_encoder.', 'condition.', 'norm.', 'bridge.', 'endpoint.', 'refinement.')
        current = self.state_dict()
        keep = {key for key in current if key.startswith(names)}
        old = {key for key in saved if key.startswith(names)}
        if keep != old or 'correction.weight' not in saved or 'detail_lift.mix.weight' in saved:
            raise ValueError('Expected compatible V4 prior layers')
        embed = saved['time.0.weight'].new_tensor([[0., 0., 0., 1.]])
        hidden = F.silu(F.linear(embed, saved['time.0.weight'], saved['time.0.bias']))
        modulation = F.linear(hidden, saved['time.2.weight'], saved['time.2.bias'])
        current.update({k: saved[k] for k in keep})
        current.update(start_offset=saved['state.bias'].view_as(self.start_offset),
                       start_mod=modulation.view_as(self.start_mod))
        self.load_state_dict(current, strict=True)

    @property
    def scale(self):
        return self.state_std.flatten()[0] + 1.e-6

    def forward(self, condition):
        anchor = self.condition(condition)
        mixed = self.norm(anchor + self.start_offset.to(anchor))
        gain, bias = self.start_mod.to(mixed).chunk(2, 1)
        features = self.bridge(anchor + mixed*(1+gain) + bias)
        return self.endpoint(features), features

    def details(self, image, base):
        return (self.atlas_codec.encode(image.float()-base.float())[:, 1:] - self.band_mean[:, 1:])/self.scale

    def source(self, lr, base, condition):
        first, features = self(condition)
        texture = None
        if self.ridge_transport:
            prior, texture = self.decode_prediction(first.float(), base, condition,
                                                    bridge_features=features, return_texture=True)
        else:
            prior = self.decode_prediction(first.float(), base, condition, bridge_features=features)
        if self.detail_transport:
            from .detail_transport import structure_field
            geo = self.chart(condition, features, structure_field(lr, self.scale))
        else:
            geo = self.chart(condition, features)
        with torch.autocast(lr.device.type, enabled=False):
            # The prior is expressed in the *reference* frame, not the inverse
            # of the moving chart. Decoding cannot cancel the learned geometry.
            center = _linear(self.details(prior, base), self.chart.frame.T)
            if self.whole_plane:
                # The Haar DC is a cell mean. A filtered measurement is not.
                # Preserve the prior's DC and condition the flow on its LR error.
                raw = self.observation.linear(prior)
                dc = 4 * F.avg_pool3d(prior.float() - base.float(), (1, 4, 4))
                return Source(base, lr, raw, raw, dc, center, geo, texture)
            raw = self.observation.downsample(prior)
            tol = self.observation_tolerance
            mean = lr + torch.clamp(raw-lr, -tol, tol)
            dc = 4*(mean - self.observation.downsample(base))
            return Source(base, lr, raw, mean, dc, center, geo)

    def lift(self, source, detail, *, feedback=False):
        # Each of the other 15 bands has exactly zero cell mean. Fixing this
        # one Haar coefficient constrains every state, including FM samples.
        with torch.autocast(detail.device.type, enabled=False):
            high = self.band_mean[:, 1:] + self.scale*detail
            # Keep DC outside TF32 GEMM to avoid rounding the observation.
            bands = torch.cat((torch.zeros_like(source.dc), high), 1)
            image = source.base.float() + self.atlas_codec.decode(bands)
            b, c, z, h, w = source.dc.shape
            blocks = image.reshape(b, c, z, h, 4, w, 4)
            image = (blocks + .25*source.dc[..., :, None, :, None]).reshape_as(image)
            if self.detail_transport:
                delta = self.observation.lift_correction(image, source.lr)
                lifted = image + delta
                if feedback:
                    # Signed DC displacement and range violation in all Haar
                    # phases. This uses the actual intermediate state, LR only.
                    change = self.atlas_codec.encode(lifted.clamp(0, 1)-image)/self.scale
                    return lifted, change
                return lifted
            if self.whole_plane:
                return self.observation.project(image, source.lr)
            return image

    def velocity(self, source, state, t, detail):
        return self.flow(state-source.center, detail, (source.mean-source.lr)/self.scale, source.geo, t)

    def sample_start(self, source, generator=None):
        noise = torch.randn(source.center.shape, device=source.center.device,
                            dtype=source.center.dtype, generator=generator)
        return source.center + self.source_std * source.geo.mobility * noise

    def integrate(self, source, start, *, return_midpoint=False, return_proposal=False, probe=None):
        t = start.new_zeros((len(start), 1, 1, 1, 1))
        initial, _ = self.chart.decode(start, source.geo)
        v0 = self.velocity(source, start, t, initial)
        mid = start + .5*v0
        middle, _ = self.chart.decode(mid, source.geo)
        # Reset only what the second field reads. Keep the actual accumulator
        # and downstream pyramid input unchanged.
        state, observed = (start, initial) if probe == 'reset_state' else (mid, middle)
        v1 = self.velocity(source, state, t+.5, observed)
        if self.detail_transport:
            midpoint, feedback = self.lift(source, observed, feedback=True)
            if probe == 'no_feedback':
                feedback = torch.zeros_like(feedback)
            v1 = v1 + self.flow.corrector(initial, observed, feedback, source.geo)
        proposal, bend = self.chart.decode(mid + .5*v1, source.geo)
        # The shared velocity stays in chart coordinates. Only the final
        # readout works in the fixed, physical Haar basis, before lifting.
        detail = (self.flow.pyramid(proposal, middle, source.geo, source.lr, self.scale)
                  if self.pyramid_transport and probe != 'no_pyramid' else proposal)
        if return_midpoint:
            if not self.detail_transport:
                midpoint = self.lift(source, middle)
            result = detail, middle, bend, v0, v1, midpoint
            return (*result, proposal) if return_proposal else result
        return detail, middle, bend, v0, v1

    def final_readout(self, source, detail, condition, *, diagnostics=False, probe=None):
        before = self.lift(source, detail)
        if self.weave_transport:
            from .weave_transport import weave_readout
            return weave_readout(self, source, condition, detail, before, diagnostics, probe)
        phased = before
        if self.phase_transport:
            from .phase_transport import phase_readout
            phased = phase_readout(self, source, condition, before)
        lifted, normal = phased, None
        if self.ridge_transport:
            from .ridge_transport import ridge_readout
            lifted, normal = ridge_readout(self, source, condition, detail, phased)
        if diagnostics:
            return lifted, before, phased, normal
        return lifted, before

    @torch.no_grad()
    def restore(self, lr, base=None, steps=2, generator=None, atlas=None, *, stochastic=False, probe=None):
        if probe is not None and (probe not in VAL_PROBES or self.training or self.loom_arm != 'A'
                                  or stochastic):
            raise ValueError('Probes require deterministic inference on the full Loom model')
        if steps != 2 or atlas is not None:
            raise ValueError('Geometric flow has a two-step solver with an internal chart')
        condition = self.lr_encoder(lr)
        source = self.source(lr, self.prepare_base(lr) if base is None else base, condition)
        start = self.sample_start(source, generator) if stochastic else source.center
        detail = self.integrate(source, start, probe=probe)[0]
        lifted, _ = self.final_readout(source, detail, condition, probe=probe)
        if probe == 'dc0':
            return lifted.clamp(0., 1.)
        if probe == 'dc24':
            return self.observation.project_bounded(lifted, lr, baseline_only=True)
        return self.observation.project_bounded(lifted, lr, self.observation_tolerance)


def flow_objective(obj, lr, hr, base, condition):
    m = obj.model
    source = m.source(lr, base, condition)
    detail, middle, bend, v0, v1, midpoint, proposal = m.integrate(
        source, source.center, return_midpoint=True, return_proposal=True)
    lifted, before_phase, phased, normal = m.final_readout(source, detail, condition, diagnostics=True)
    prediction = m.observation.project_bounded(lifted, lr) if m.detail_transport else lifted
    # Paired targets only enter supervision. Nothing in the deployed rollout
    # sees the HR endpoint, random time, or a teacher-forced intermediate.
    with torch.no_grad(), torch.autocast(lr.device.type, enabled=False):
        target = m.details(hr, base)
        endpoint = m.chart.inverse(target, source.geo)
        error = (endpoint-source.center).abs()
        uncertainty_target = error / (.35+error)
        start = m.sample_start(source)
        time = torch.rand((len(hr), 1, 1, 1, 1), device=hr.device)
        point = torch.lerp(start, endpoint, time)
        teacher_detail, _ = m.chart.decode(point, source.geo)
        target_velocity = endpoint-start
        if m.detail_transport:
            # The clean rollout starts at the prior, not the noisy FM draw.
            half_target, _ = m.chart.decode(torch.lerp(source.center, endpoint, .5), source.geo)
            remaining = endpoint - (source.center + .5*v0)
    velocity = m.flow(point-source.center.detach(), teacher_detail,
                      (source.mean.detach()-lr)/m.scale, source.geo, time)
    terms = obj.reconstruction(prediction, hr, residual_scale=m.state_std.flatten()[0])
    with torch.autocast(lr.device.type, enabled=False):
        scored_detail = m.details(prediction, base) if m.detail_transport else detail
        squared = (scored_detail-target).square()
        if m.detail_transport:
            from .detail_transport import edge_terms
            # Train on the same bounded image that goes into TEST metrics.
            if m.pyramid_transport:
                from .pyramid_transport import tissue_terms
                edge, signed, nonedge = edge_terms(prediction, hr, m.scale, return_nonedge=True)
                tissue, z = tissue_terms(prediction, hr, m.scale, nonedge)
                terms.update(tissue_nmse=tissue, z_nmse=z)
            else:
                edge, signed = edge_terms(prediction, hr, m.scale)
            terms.update(edge_nmse=edge, edge_gradient=signed,
                         correction=F.smooth_l1_loss(.5*v1, remaining, beta=.25),
                         range_penalty=((lifted-lifted.clamp(0, 1))/m.scale).square().mean())
            if m.weave_transport:
                from .weave_transport import weave_terms
                if m.loom_arm:
                    from .loom_transport import innovation_terms
                    phased, rough, sign, size = phased
                    terms.update(innovation_terms(m.flow.pyramid.loom, rough, sign, size, hr,
                                                  m.scale, proposal, detail, target))
                terms.update(weave_terms(m, prediction, hr, lr, lifted, squared, before_phase,
                                         normal, nonedge, base))
            elif m.phase_transport:
                from .phase_transport import phase_terms
                terms.update(phase_terms(m, prediction, hr, lr, lifted, squared))
            if m.ridge_transport and not m.weave_transport:
                from .ridge_transport import ridge_terms
                terms.update(ridge_terms(m, prediction, hr, phased, normal))
            terms['loss'] = terms['loss'] + sum(terms[k]*w for k,w in obj.cfg['detail_loss'].items())
        mean_target = m.observation.linear(hr) if m.whole_plane else m.observation.downsample(hr)
        terms.update(flow_matching=(velocity-target_velocity).square().mean(),
                     uncertainty_loss=(source.geo.uncertainty-uncertainty_target).square().mean(),
                     hf_nmse=squared.mean(), coarse_nmse=squared[:, (0,3,4)].mean(),
                     midpoint_nmse=(middle-(half_target if m.detail_transport else target)).square().mean(),
                     mean_nmse=((source.raw_mean-mean_target)/m.scale).square().mean())
        terms['loss'] = terms['loss'] + sum(terms[k]*w for k,w in obj.cfg['flow_loss'].items())
    with torch.no_grad(), torch.autocast(lr.device.type, enabled=False):
        violation = torch.zeros((), device=lr.device)
        for image in (midpoint, lifted):
            violation = torch.maximum(violation, (m.observation.downsample(image)-lr).abs().amax())
        if m.detail_transport:
            measured = (m.observation.downsample(prediction)-lr).abs()
            mid_error = (middle-target).square().mean()
            terms.update(bounded_lr_mae=measured.mean(), bounded_lr_peak=measured.amax(),
                         midpoint_endpoint_nmse=mid_error,
                         transport_nmse_gain=mid_error-(detail-target).square().mean())
            if m.pyramid_transport:
                # Separate the physical readout from the flow proposal. Also
                # compare actual images with identical projection at both steps
                # on one TRAIN slab per rank. Neither diagnostic drives gradients.
                if m.weave_transport:
                    from .weave_transport import probe_gains
                    projected, gains = probe_gains(m, midpoint, before_phase, phased, prediction,
                                                    hr, lr, nonedge)
                    terms.update(gains, dc_clip_mae=(m.observation.downsample(
                        lifted.clamp(0, 1))-lr).abs().mean())
                else:
                    projected = m.observation.project_bounded(midpoint[:1], lr[:1])
                midpoint_mse = (projected-hr[:1]).square().mean()
                endpoint_mse = (prediction[:1]-hr[:1]).square().mean()
                terms.update(pyramid_gain=(proposal-target).square().mean()-(detail-target).square().mean(),
                             bounded_midpoint_mse=midpoint_mse,
                             bounded_step_gain=midpoint_mse-endpoint_mse)
                if m.phase_transport and not m.weave_transport:
                    # Same single slab and bounded solve as the midpoint probe.
                    prior = m.observation.project_bounded(before_phase[:1], lr[:1])
                    prior_mse = (prior-hr[:1]).square().mean()
                    phase_mse = endpoint_mse
                    if m.ridge_transport:
                        # Compare consecutive bounded images on the very same
                        # slab so ridge improvements are not credited to phase.
                        projected = m.observation.project_bounded(phased[:1], lr[:1])
                        phase_mse = (projected-hr[:1]).square().mean()
                        terms.update(ridge_prior_mse=phase_mse, ridge_mse_gain=phase_mse-endpoint_mse)
                    terms.update(phase_prior_mse=prior_mse, phase_mse_gain=prior_mse-phase_mse,
                                 dc_clip_mae=(m.observation.downsample(lifted.clamp(0, 1))-lr).abs().mean())
        terms.update(curvature_rms=bend.square().mean().sqrt(),
                     velocity_rms=(.5*(v0.square().mean()+v1.square().mean())).sqrt(),
                     gate_mean=source.geo.mobility.mean(),
                     dc_violation=(violation-m.observation_tolerance).relu(),
                     start_residual_rms_ratio=(source.center.square().mean() /
                                               target.square().mean().clamp_min(1.e-8)).sqrt())
    return terms
