"""TRAIN normal graphs and paired MRI supervision adapted from JetBridge v38.

The reference estimator is neural_atlas/jet_geometry_v9.py + quadratic_fit.py
at 26de48c. MRI has registered endpoint pairs. The projected secant therefore
keeps the observed pairing, with a frozen, endpoint-preserving midpoint.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .jetatlas import SCJetAtlas, case_folds, safe_vector, smooth_bound


def validate_settings(settings):
    for name in ('query_chunk', 'top_m', 'normal_rank', 'centers', 'neighbors'):
        value = settings.get(name, 1)
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    for name in ('curvature_shrinkage_gamma', 'secant_weight', 'complement_weight',
                 'curvature_limit', 'condition_limit', 'support_temperature'):
        value = settings.get(name, 1.)
        if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                or (value == 0 and name in ('curvature_limit', 'condition_limit', 'support_temperature'))):
            raise ValueError(f'Invalid v5 {name}')


def validate_payload(payload):
    settings, provenance = payload['settings'], payload['provenance']
    validate_settings(settings)
    count = int(settings.get('folds', 5))
    cases = provenance['train_cases']
    folds = case_folds(cases, count, int(settings.get('seed', 42)))
    expected = {str(i): sorted(c for c, f in folds.items() if f != i) for i in range(count)}
    if (folds != payload['folds'] or provenance.get('fold_fit_cases') != expected
            or any(len(payload[name]) != count for name in ('pcas', 'atlases', 'routers'))):
        raise ValueError('Invalid TRAIN cross-fit membership in JetAtlas v5')
    for i, atlas in enumerate(payload['atlases']):
        if (atlas['settings'].get('estimator') != 'jetbridge_v38'
                or atlas['settings'].get('seed') != int(settings.get('seed', 42)) + i
                or atlas['basis'].shape[1] != payload['pcas'][i]['basis'].shape[1]):
            raise ValueError('Mismatched JetAtlas v5 fold')


def _regress(z, target, weights, normal_rank, ambient):
    """Equivariant hierarchical ridge fit in normalized chart coordinates.

    Keep all normal outputs in the affine fit. Only the residualized second
    order design sees the low-rank normal subspace. The trace for GCV includes
    both smoothers and their coupling. All chart solves run in float64.
    """
    n, dim = z.shape
    root = weights.sqrt()[:, None]
    scale = ((weights[:, None] * z.square()).sum() / dim).sqrt().clamp_min(1.e-8)
    affine = torch.cat((z.new_ones(n, 1), z / scale), 1)
    i, j = torch.triu_indices(dim, dim, device=z.device)
    factors = torch.where(i == j, z.new_tensor(1.), z.new_tensor(math.sqrt(2.)))
    # The same bounded extension is used by the deployed chart and its jet.
    design = factors * z[:, i] * z[:, j] / (1 + z.square().sum(1, keepdim=True) / 9)
    a, b, y = affine * root, design * root, target * root
    ua, sa, va = torch.linalg.svd(a, full_matrices=False)
    keep = sa > torch.finfo(z.dtype).eps * max(a.shape) * sa[0]
    projection = (va.T * torch.where(keep, sa.reciprocal(), 0.)) @ (ua.T @ b)
    gain = sa / (sa.square() + 1.e-9 * sa[0].square())
    first = (va.T * gain) @ (ua.T @ y)
    residual = y - a @ first
    modes = torch.linalg.svd(residual, full_matrices=False).Vh[:normal_rank].T
    reduced = residual @ modes
    second = b - a @ projection
    rms = (second.square().sum() / second.shape[1]).sqrt().clamp_min(1.e-8)
    u, s, v = torch.linalg.svd(second / rms, full_matrices=False)
    s = torch.where(torch.arange(len(s), device=s.device) < n - keep.sum(), s, 0.)
    ridge = z.new_tensor([1.e-5, 1.e-4, 1.e-3, 1.e-2, .05, .2])
    shrink = s / (s.square() + ridge[:, None] * s[0].square().clamp_min(1.e-20))
    smoother = shrink * s
    affine_hat = gain * sa
    correction = 1 - (u.T @ ua).square() @ affine_hat
    trace = affine_hat.sum() + (modes.shape[1] / ambient) * (smoother @ correction)
    rotated = u.T @ reduced
    errors = reduced - u @ (smoother[..., None] * rotated)
    orthogonal = (residual - reduced @ modes.T).square().sum()
    gcv = (orthogonal + errors.square().sum((1, 2))) / (n - trace).clamp_min(1.e-8).square()
    best = gcv.argmin()
    coef = ((v.T * shrink[best]) @ rotated / rms) @ modes.T
    noise_correction = (1 - trace[best] / n).clamp_min(.5).reciprocal()
    condition = torch.maximum(sa[0] / sa[-1].clamp_min(1.e-24), s[0] / s[-1].clamp_min(1.e-24))
    return (first, scale, projection, coef, factors, modes, affine, design,
            noise_correction, ridge[best], condition)


def _fit_chart(rows, squared, center, dim, rank, gamma, condition_limit):
    n = len(rows)
    terms = (dim + 1) * (dim + 2) // 2
    radius = squared[-1].sqrt().clamp_min(1.e-6)
    # Widen the compact TRAIN kernel only where a remote anchor would carry
    # most of its mass alone. The support radius stays the measured k-NN radius.
    t = squared.sqrt() / (radius * rows.new_tensor([1.25, 1.5, 2.])[:, None])
    kernels = (1 - t).pow(4) * (1 + 4 * t)
    kernels = kernels / kernels.sum(1, keepdim=True)
    effective = kernels.square().sum(1).reciprocal()
    index = (effective < terms).sum().clamp_max(2)
    w, effective = kernels[index], effective[index]
    local = rows - center
    centered = local - w @ local
    eig, frame = torch.linalg.eigh(centered.T @ (w[:, None] * centered))
    basis, normal = frame[:, -dim:].flip(1), frame[:, :-dim]
    z, target = (local @ basis) / radius, local @ normal
    (first, scale, projection, coef, factors, modes, affine, design,
     correction, ridge, condition) = _regress(z, target, w, rank, rows.shape[1])
    supported = ((effective >= terms) & (condition < condition_limit)
                 & (eig[-dim] > radius.square() * 1.e-12) & (n >= terms))

    def noise_trace(error):
        return correction * (w @ (error - w @ error).square().sum(1))

    # Shrink only the curvature unexplained by the affine fit. Re-evaluate
    # noise against the deployed coefficients, including unsupported charts.
    affine_error = target - affine @ first
    signal = (design - affine @ projection) @ coef
    pilot = noise_trace(affine_error - signal)
    shrinkage = supported / (1 + gamma * pilot / radius.square())
    trace = noise_trace(affine_error - shrinkage * signal)
    coef = coef * shrinkage
    linear = (first - projection @ coef) @ normal.T
    i, j = torch.triu_indices(dim, dim, device=rows.device)
    half = (.5 * factors[:, None] * coef) @ normal.T / radius.square()
    form = rows.new_zeros(dim, dim, rows.shape[1])
    form[i, j] += half
    form[j, i] += half
    return dict(centers=center, basis=basis, offset=linear[0], linear=linear[1:].T / (scale * radius),
                quadratic=form, radius=radius.expand(dim), fit_bandwidth=radius, effective=effective,
                supported=supported, condition=condition, ridge=ridge, shrinkage=shrinkage,
                normal_trace=trace, normal_modes=normal @ modes)


class ProjectedJetAtlas(SCJetAtlas):
    """Bounded second-order graphs with fold-local TRAIN residual calibration."""

    def __init__(self, payload):
        super().__init__(payload)
        for name in ('normal_trace', 'shrinkage', 'normal_modes'):
            self.register_buffer(name, payload[name].detach().clone())

    @classmethod
    @torch.no_grad()
    def fit(cls, rows, *, centers, intrinsic, neighbors, normal_rank, blend_gamma, seed,
            condition_limit, curvature_shrinkage_gamma):
        if not 0 < intrinsic < rows.shape[1] or not 0 < blend_gamma <= 1:
            raise ValueError('Invalid v5 chart dimension or bandwidth')
        n = len(rows)
        k = min(n, max(neighbors, (intrinsic + 1) * (intrinsic + 2)))
        work = rows.double()
        # Farthest-first TRAIN coverage. Use one length-N work vector instead
        # of an N-by-chart distance matrix or an N-by-D copy per anchor.
        norm = work.square().sum(1)
        anchor = (norm - 2 * (work @ work.mean(0))).argmin()
        coverage = torch.full_like(norm, torch.inf)
        charts = []
        for _ in range(min(n, centers)):
            center = work[anchor]
            squared = torch.addmv(norm, work, center, alpha=-2).add_(norm[anchor]).clamp_min_(0.)
            distances, ids = squared.topk(k, largest=False)
            charts.append(_fit_chart(work[ids], distances, center, intrinsic, normal_rank,
                                     curvature_shrinkage_gamma, condition_limit))
            coverage = torch.minimum(coverage, squared)
            coverage[anchor] = -1
            anchor = coverage.argmax()
        payload = {key: torch.stack([chart[key] for chart in charts]) for key in charts[0]}
        payload = {key: value if key == 'supported' else value.to(rows) for key, value in payload.items()}
        payload['blend_bandwidth'] = blend_gamma * payload['fit_bandwidth']
        payload['settings'] = dict(estimator='jetbridge_v38', neighbors=k, seed=seed, intrinsic=intrinsic,
                                   normal_rank=normal_rank, blend_gamma=blend_gamma,
                                   curvature_shrinkage_gamma=curvature_shrinkage_gamma)
        return cls(payload)

    @staticmethod
    def _decode(q, intercept, affine, form, scale, order):
        """Differentiate the deployed denominator too. Online EB needs only order one."""
        contracted = (q.unsqueeze(-2) @ form.flatten(-2)).squeeze(-2)
        first = 2 * contracted.unflatten(-1, affine.mT.shape[-2:]).mT
        poly = .5 * (first @ q[..., None]).squeeze(-1)
        inv = (1 + scale * q.square().sum(-1)).reciprocal()
        value = intercept + (affine @ q[..., None]).squeeze(-1) + poly * inv[..., None]
        if order == 0:
            return value, None, None
        grad = (-2 * scale * inv.square())[..., None] * q
        jac = affine + first * inv[..., None, None] + poly[..., None] * grad[..., None, :]
        if order == 1:
            return value, jac, None
        eye = torch.eye(q.shape[-1], device=q.device, dtype=q.dtype)
        second = (2 * grad[..., :, None] * grad[..., None, :] / inv[..., None, None]
                  - (2 * scale * inv.square())[..., None, None] * eye)
        cross = first[..., None] * grad[..., None, None, :]
        hessian = (2 * form.movedim(-1, -3) * inv[..., None, None, None] + cross + cross.mT
                   + poly[..., None, None] * second[..., None, :, :])
        return value, jac, hessian

    def decode_jet(self, chart_ids, q):
        return self._decode(q, self.centers[chart_ids] + self.offset[chart_ids],
                            self.basis[chart_ids] + self.linear[chart_ids], self.quadratic[chart_ids],
                            (9 * self.fit_bandwidth[chart_ids].square()).reciprocal(), 2)

    def _support(self, relative, chart_ids):
        distance = relative.norm(dim=-1) - 1
        return distance, torch.sigmoid(-4 * distance) * self.shrinkage[chart_ids]

    def _projection_jet(self, x, chart_ids, gn_steps, *, return_jacobian=True):
        basis = self.basis[chart_ids]
        radius = self.radius[chart_ids]
        center = self.centers[chart_ids]
        intercept = center + self.offset[chart_ids]
        affine = basis + self.linear[chart_ids]
        form = self.quadratic[chart_ids]
        scale = (9 * self.fit_bandwidth[chart_ids].square()).reciprocal()
        raw = (basis.mT @ (x - center)[..., None]).squeeze(-1)
        q = smooth_bound(raw, radius)
        eye = torch.eye(self.intrinsic, device=x.device, dtype=x.dtype)
        for _ in range(gn_steps):
            value, jac, _ = self._decode(q, intercept, affine, form, scale, 1)
            gram = jac.mT @ jac
            damping = gram.diagonal(dim1=-2, dim2=-1).mean(-1) * 1.e-6
            root, _ = torch.linalg.cholesky_ex(gram + damping[..., None, None] * eye)
            step = torch.cholesky_solve(jac.mT @ (x - value)[..., None], root).squeeze(-1)
            q = q + smooth_bound(step, .5 * radius)
        value, jac, _ = self._decode(q, intercept, affine, form, scale, int(return_jacobian))
        return value, jac, form, raw / radius

    def paired_loss(self, pca, router, prediction, target, state, lr, valid, settings, bound):
        """Score the same sparse sites at both readouts, including non-PCA detail."""
        error = prediction - target.unsqueeze(2)
        adjacent = (error[..., :1, :] - error[..., 1:, :]).square().mean(-1)
        neighbor = ((adjacent * valid.unsqueeze(2)).sum((1, 3))
                    / valid.sum((1, 2)).clamp_min(1)[:, None]).mean(0)
        raw = error[..., 0, :].flatten(0, 1)
        projected = raw @ pca.basis
        complement = raw - projected @ pca.basis.T
        teacher = pca(target[:, :, 0]).flatten(0, 1)
        state = pca(state.detach()).flatten(0, 1)
        low = lr.flatten(0, 1)
        # Compress once per fold. Sparse gathers need [sites, top_m, d*d, rank],
        # never [sites, charts, d*d, ambient]. Each chart keeps its own gauge.
        core = self.quadratic.flatten(1, 2) @ self.normal_modes
        chunk = int(settings.get('query_chunk', 512))
        values = {}
        for start in range(0, len(raw), chunk):
            sl = slice(start, start + chunk)
            local = self._paired_chunk(teacher[sl], projected[sl], state[sl], low[sl],
                                       router, core, settings, bound)
            for key, value in local.items():
                values[key] = values.get(key, 0.) + value.sum(0) / len(raw)
        values['jet_asym'] += float(settings.get('complement_weight', .25)) * complement.square().mean((0, 2))
        values['jet_neighbor'] = neighbor
        return values

    def _paired_chunk(self, truth, error, state, low, router, core, settings, bound):
        count, readouts, dim = error.shape
        with torch.no_grad():
            # Only distances and router logits have a dense chart axis.
            distances = torch.cdist(truth, self.centers).square() / self.fit_bandwidth.square()
            ids = distances.topk(router.top_m, largest=False).indices
            basis, slope, modes = self.basis[ids], self.linear[ids], self.normal_modes[ids]
            radius = self.fit_bandwidth[ids, None]
            factors = core[ids]
            y = (truth[:, None] - self.centers[ids]).unsqueeze(-2)
            q = y @ basis

        def curve(coords):
            # Normal-valued, bounded quadratic part in the physical PCA units.
            outer = (coords[..., None] * coords[..., None, :]).flatten(-2)
            extension = 1 + (coords / radius[..., None]).square().sum(-1, keepdim=True) / 9
            return ((outer @ factors) / extension) @ modes.mT

        with torch.no_grad():
            base = curve(q)
            residual = y - self.offset[ids].unsqueeze(-2) - q @ (basis + slope).mT - base
            energy = residual.square().sum(-1)
            distance = (q.square().sum(-1) + energy) / radius.square()
            # Re-score shortlisted charts by the quadratic sheet residual.
            weights = (-.5 * distance.squeeze(-1) / self.settings['blend_gamma']**2).softmax(-1)
            trace = self.normal_trace[ids, None]
            floor = 1.e-6 * radius.square()
            agreement = ((trace + floor) / (energy + floor)).clamp_max(1.)
            support = self.supported[ids, None] * torch.sigmoid(4 * (1 - distance)) * agreement

        delta = error[:, None] @ basis
        tangent = delta @ basis.mT
        predicted = curve(q + delta)
        change = safe_vector(predicted - base, float(settings.get('curvature_limit', 1.)))
        # Subtract the *change* of the fitted sheet between the prediction and
        # the observed HR. An off-manifold but exact prediction costs zero.
        normal = error[:, None] - tangent - support[..., None] * (delta @ slope.mT + change)
        tangent_weight = float(settings.get('tangent_weight', .25))
        asym = (float(settings.get('normal_weight', 1.)) * normal.square().mean(-1)
                + (1 + (tangent_weight - 1) * support) * tangent.square().mean(-1))
        surface = ((residual + normal).norm(dim=-1) - residual.norm(dim=-1)).square() / dim
        temp = float(settings.get('support_temperature', .25))
        outside = (F.softplus(((q + delta).norm(dim=-1) / radius - 1) / temp)
                   - F.softplus((q.norm(dim=-1) / radius - 1) / temp)).square()
        cost = support * (float(settings.get('surface_weight', 1.)) * surface
                          + float(settings.get('support_weight', .01)) * outside)
        logits = router(low[:, None].expand(-1, readouts, -1), state).log_softmax(-1)
        selected = logits.gather(-1, ids[:, None].expand(-1, readouts, -1))
        distillation = F.kl_div(selected, weights[:, None].expand_as(selected), reduction='none').sum(-1)
        values = dict(jet_asym=(weights[..., None] * asym).sum(1), router_kl=distillation)
        if bound is not None:
            values['jet_potential_raw'] = (weights[..., None] * cost.detach()).sum(1)
            cost = bound * (cost / bound).tanh()
        values['jet_potential'] = (weights[..., None] * cost).sum(1)

        confidence = support[..., 0]
        secant = error.new_zeros(count, readouts)
        if readouts == 2:
            # Keep the anchor fixed. Interpolate each endpoint's off-sheet
            # residual, so only curvature moves the projected midpoint.
            with torch.no_grad():
                a = delta[..., :1, :].detach()
                ha = predicted[..., :1, :].detach()
                bend = (curve(q + .5 * a) - .5 * (ha + base)).squeeze(-2)
                chord = -error[:, :1].detach()
                length = chord.norm(dim=-1).clamp_min(1.e-6)
                detour = (((.5 * chord + bend).norm(dim=-1) + (.5 * chord - bend).norm(dim=-1))
                           / length - 1).clamp_min(0.)
                ratio = bend.norm(dim=-1) / length
                # The MRI pair is observed. Source uncertainty here is the
                # standard error of the TRAIN normal fit in chart-radius units.
                spread = (trace[..., 0] / self.effective[ids]).sqrt() / radius[..., 0]
                confidence = confidence / (1 + (detour / .10)**4 + (ratio / .25)**4 + (spread / .32)**4)
                confidence = torch.where((ratio <= .25) & (confidence >= .05), confidence, 0.)
            midpoint = curve(q + .5 * (a + delta[..., 1:, :])) - .5 * (ha + predicted[..., 1:, :])
            final = error[:, 1:]
            mismatch = final + 2 * (midpoint.squeeze(-2) - bend)
            # With an unreliable chart retain the signed component along
            # the observed missing-detail direction. No free projection to HR.
            along = (final * (chord / length[..., None])).sum(-1).square() / dim
            paired = confidence * mismatch.square().mean(-1) + (1 - confidence) * along
            secant = torch.stack((secant[:, 0], (weights * paired).sum(1)), 1)
        values.update(jet_secant=secant,
                      jet_confidence=(weights * confidence).sum(1, keepdim=True).expand(-1, readouts))
        return values
