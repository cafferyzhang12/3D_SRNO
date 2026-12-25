"""Paired XY4 detail bridge, with a separate TRAIN-only Brownian control target."""

import copy

import torch
from torch.nn import functional as F

from .hybrid import phase_detail


@torch.no_grad()
def pinned_detail_state(target, time, diffusion, noise):
    """Marginal of a Brownian bridge in the zero-mean pixel-phase subspace.

    Each block has 15 degrees of freedom. Projecting white phase noise gives
    identity covariance in any orthonormal basis of that subspace.
    """
    if noise.shape != target.shape or time.shape != (len(target),):
        raise ValueError('Incompatible Brownian bridge inputs')
    tau = time.float()[:, None, None, None, None]
    return tau*phase_detail(target) + diffusion*(tau*(1.-tau)).sqrt()*phase_detail(noise)


def _controls(obj, anchor, condition, target):
    """The clean student never consumes HR. The second batch only supervises drift.

    Conditioned on a paired target y, the pinned drift is (y - x_t)/(1-t).
    Predict the endpoint as anchor + delta, with the first pass treated as
    fixed for drift regression. Sample away from the singular terminal time.
    """
    m = obj.model
    train = obj.cfg['train']
    mid = m.correction_midpoint(anchor.detach())
    paired = train.get('pinned_drift_weight', 0.) > 0 and m.training
    if not paired:
        raw, _ = m(mid,condition,.5,trusted_time=True,correction=True,projected=True)
        delta = phase_detail(raw)
        return delta, delta.new_zeros(())
    n = max(1, int(len(mid)*train.get('pinned_fraction', .25)))
    t = torch.rand(n, device=mid.device)*.5 + .25
    state = pinned_detail_state(target[:n], t, obj.sigma_train, torch.randn_like(target[:n]))
    # IsoHAT uses per-example normalization and attention. The two populations
    # share a kernel launch, never keys, values, or batch statistics.
    delta, _ = m(torch.cat((mid, state)), torch.cat((condition, condition[:n])),
                 torch.cat((t.new_full((len(mid),), .5), t)), trusted_time=True, correction=True, projected=True)
    delta, control = phase_detail(delta).split((len(mid), n))
    target_shift = phase_detail(target[:n]-anchor[:n].detach())
    drift_error = (control-target_shift)/(1.-t[:, None, None, None, None])
    return delta, drift_error.square().mean()


def _geometry(obj, start, end, target, lr, hr, case_ids):
    if obj.atlas is None or case_ids is None:
        raise ValueError('Detail geometry requires cross-fitted TRAIN charts')
    if obj.atlas_scale:
        with torch.autocast(device_type=lr.device.type, enabled=False):
            return obj.atlas(start, target, case_ids, lr_features=lr, reference=hr,
                             phase_to_hf=obj.model.sparse_detail_rows,
                             final_prediction=end, final_fraction=obj.final_fraction,
                             potential_bound=obj.atlas_potential_bound)
    keys = ['jet_asym','jet_neighbor','jet_potential','router_kl','jet_query_sites',
            'jet_endpoint_loss','jet_final_loss']
    if obj.atlas_potential_bound is not None:
        keys.append('jet_potential_raw')
    if obj.cfg['jetatlas'].get('estimator') == 'jetbridge_v38':
        keys.extend(['jet_secant','jet_confidence'])
    zero = start.new_zeros(())
    # DDP must see each trainable router while the geometry ramp is zero.
    connected = sum((p.reshape(-1)[0]*0 for p in obj.atlas.parameters() if p.requires_grad), zero)
    return dict.fromkeys(keys, zero) | {'loss': connected}


def detail_objective(obj, lr, hr, case_ids, base, condition):
    """Give every example both readouts and compare them at identical physical sites."""
    m = obj.model
    with torch.no_grad(), torch.autocast(lr.device.type, enabled=False):
        target = m.normalize_state(m.codec.encode(hr.float()-base.float()))
    # Project the common LR condition once, including the auxiliary population.
    condition = m.condition(condition)
    first, features = m(torch.zeros_like(target), condition, 0., trusted_time=True, projected=True)
    anchor = m.refined_anchor(first, features, base, condition)
    delta, drift = _controls(obj, anchor, condition, target)
    # Let the final image supervise the first pass through an identity skip.
    # Anchor and midpoint are detached only in the dedicated correction losses.
    endpoint = anchor + delta
    image = m.detail_readout(endpoint, base)
    rec = obj.reconstruction(image, hr, residual_scale=m.state_std.flatten()[0])
    loss = rec.pop('loss')
    terms = {'bridge_'+key:value for key,value in rec.items()}
    with torch.autocast(lr.device.type, enabled=False):
        eps = obj.reconstruction.epsilon
        def robust(error):
            return (error.square()+eps**2).sqrt().mean()-eps
        residual = robust(first.float()-target)
        anchor_loss = robust(anchor-target)
        wanted = phase_detail(target-anchor.detach())
        # Guard local neighborhoods against a good global mean hiding regressions.
        reduction = (wanted.square()-(delta-wanted).square()).mean(1)
        window = min(4, *reduction.shape[-2:])
        progress = (-F.avg_pool2d(reduction,window,window,ceil_mode=True)).relu().mean()
        correction = (delta-wanted).square().mean()
        loss = (loss + obj.start_image_weight*anchor_loss + obj.start_residual_weight*residual
                + obj.correction_weight*correction + obj.progress_weight*progress
                + obj.cfg['train'].get('pinned_drift_weight',0.)*drift)
        with torch.no_grad():
            ratio = (anchor.square().mean()/target.square().mean().clamp_min(1.e-12)).sqrt()
            change = delta.square().mean().sqrt()
            dc = delta.mean(1).abs().amax()
        terms.update(start_residual=residual, start_residual_rms_ratio=ratio, anchor_loss=anchor_loss,
                     correction_loss=correction, progress_loss=progress, pinned_drift=drift,
                     correction_rms=change, endpoint_nmse_reduction=reduction.detach().mean(),
                     dc_leakage=dc, bridge_scale=loss.new_tensor(1.), atlas_scale=loss.new_tensor(obj.atlas_scale))
    if obj.atlas_weight:
        geometry = _geometry(obj,anchor,endpoint,target,lr,hr,case_ids)
        loss = loss + obj.atlas_scale*geometry.pop('loss')
        # Stable order across warmup, resume and folds, including optional diagnostics.
        terms.update(sorted(geometry.items()))
    return dict(**terms,loss=loss)


def curvature_probe(model, atlas, cfg, low, high, ids):
    """Hold images, fitted planes and sampling fixed. Vary just the quadratic coefficients.

    A local output-space sensitivity check, independent of network backprop.
    A positive cosine means a small step down the geometric loss would also
    decrease HF MSE at this output. It does not measure a retraining gain.
    """
    with torch.no_grad():
        base = model.prepare_base(low)
        condition = model.lr_encoder(low)
        first, features = model(model.zero_state(low, base), condition, 0., trusted_time=True)
        anchor = model.refined_anchor(first, features, base, condition)
        endpoint, _, _ = model.correct_endpoint(anchor,model.correction_midpoint(anchor),condition)
        target = model.normalize_state(model.codec.encode(high.float()-base))
    devices = [low.device.index] if low.is_cuda else []
    settings = cfg['train']
    with torch.enable_grad(), torch.random.fork_rng(devices=devices):
        point = endpoint.detach().float().requires_grad_()
        convert = model.to_atlas_coefficients
        def gradient(charts):
            with torch.random.fork_rng(devices=devices):
                terms = charts(convert(anchor),convert(target),ids,lr_features=low,reference=high,
                               final_prediction=convert(point),final_fraction=1.,
                               potential_bound=settings.get('atlas_potential_bound'))
            return torch.autograd.grad(cfg['atlas_weight']*terms['loss'],point)[0].flatten()

        curved = gradient(atlas)
        planes = copy.deepcopy(atlas)
        for fold in planes.atlases:
            fold.quadratic.zero_()
        linear = gradient(planes)
        mse = phase_detail(endpoint-target).flatten() * (2./endpoint.numel())
        def cosine(g, h):
            return float(F.cosine_similarity(g,h,dim=0,eps=1.e-16))
        return dict(curved_gradient_norm=float(curved.norm()), linear_gradient_norm=float(linear.norm()),
                    curvature_change_ratio=float((curved-linear).norm()/curved.norm().clamp_min(1.e-16)),
                    cosine_with_detail_mse=cosine(curved,mse), linear_cosine_with_detail_mse=cosine(linear,mse),
                    curvature_cosine_with_detail_mse=cosine(curved-linear,mse))
