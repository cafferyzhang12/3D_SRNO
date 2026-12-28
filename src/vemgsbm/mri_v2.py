"""Opt-in MRI v2 contracts; historical metrics and tiling remain authoritative."""
import math

import torch
from torch import nn


def is_v2(cfg):
    return is_isohat(cfg) or cfg.get('model', {}).get('architecture') == 'HybridWaveletNAFNet25D'


def is_v6(cfg):
    return cfg.get('model', {}).get('architecture') == 'GeometricFlowSR25D'


def is_isohat(cfg):
    return is_v6(cfg) or cfg.get('model', {}).get('architecture') == 'IsoHATBridge25D'


def validate_config(cfg):
    if cfg['mode'] != 'haar_bridge' or cfg.get('predict_target') != 'x1':
        raise ValueError('Hybrid v2 requires the native-LR Haar endpoint API')
    if set(cfg['data']) & {'test'}:
        raise ValueError('v2 development configurations must contain TRAIN/VAL only')
    if cfg['data']['scale'] != 4 or cfg['data']['degradation'] != 'paired_xy':
        raise ValueError('v2 requires paired XY x4 data')
    z, h, w = cfg['data']['patch_size']
    if z < 1 or min(h,w) < 12 or h % 4 or w % 4:
        raise ValueError('Expected positive depth and XY patches divisible by four')
    train = cfg['train']
    if min(train['epochs'], train['batch_size'], train['samples_per_epoch']) < 1:
        raise ValueError('Positive training budget required')
    if train['selection_metric'] != 'ssim_soft_pareto':
        raise ValueError('v2 uses whole-VAL SSIM soft Pareto selection')
    sampling = cfg['sampling']
    if train.get('main_only') and (train.get('val_first_epoch_compare_steps') or cfg.get('online_atlas')
            or cfg.get('tta_mode','none') != 'none' or sampling.get('steps') != 2):
        raise ValueError('Main-only evaluation requires a single offline two-step readout')
    if sampling.get('solver', 'heun') not in {'euler','heun'}:
        raise ValueError('Expected Euler or Heun solver')
    if sampling.get('sampler_type', 'ode') not in {'ode','sde'}:
        raise ValueError('Expected ODE or SDE')
    if type(sampling['steps']) is not int or sampling['steps'] < 1 or not 0 <= sampling.get('temperature', 0.) <= .3:
        raise ValueError('Invalid inference steps or SDE temperature')
    if sampling.keys() & {'eb_tau','eb_noise_variance','max_geometry_update'}:
        from .jetatlas import validate_eb_settings

        validate_eb_settings(sampling.get('eb_tau',.1),sampling.get('eb_noise_variance',.001),
                             sampling.get('max_geometry_update',.05))
    for key in ('bridge_weight', 'noise_weight', 'rollout_weight'):
        weight = train.get(key, 0.)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f'Invalid {key}')
    if is_isohat(cfg):
        if is_v6(cfg):
            from .mri_v6 import validate_flow
            validate_flow(cfg)
        correction = cfg['model'].get('residual_correction', False)
        fraction = train.get('final_geometry_fraction', 0.)
        if not 0 <= fraction <= 1 or (fraction and not cfg.get('atlas_weight', 0)):
            raise ValueError('Final geometry needs a fraction in [0,1] and a TRAIN atlas')
        for key in ('start_image_weight', 'correction_weight', 'progress_weight', 'pinned_drift_weight'):
            weight = train.get(key, 0.)
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f'Invalid {key}')
        if correction and (not train.get('bridge_weight') or sampling['steps'] != 2
                           or sampling.get('online_geometry_start', 1.) != 1.):
            raise ValueError('Residual correction requires a two-step bridge and terminal geometry')
        if not correction and (train.get('correction_weight') or train.get('progress_weight')):
            raise ValueError('Correction supervision requires a correction head')
        detail = cfg['model'].get('detail_bridge', False)
        if detail and (not correction or train.get('bridge_warmup_epochs',0)
                       or train.get('bridge_weight') != 1 or train.get('bridge_noise_fraction',0)):
            raise ValueError('Detail bridge requires a clean, full-weight correction branch from step zero')
        if detail and cfg.get('atlas_weight') and not fraction:
            raise ValueError('Detail geometry requires two readouts and final supervision')
        if train.get('pinned_drift_weight',0) and (
                not detail or not train.get('sigma_train') or not 0 < train.get('pinned_fraction',.25) <= 1):
            raise ValueError('Pinned drift requires a detail bridge, positive TRAIN diffusion and sample fraction')
        scaled = any(cfg.get('loss', {}).get(k) for k in ('normalized_mse','detail_nmse'))
        if (correction or fraction or scaled) and not (train.get('self_conditioned_bridge') or is_v6(cfg)):
            raise ValueError('V4 supervision requires a self-conditioned bridge')
        for key in ('bridge_warmup_epochs', 'atlas_warmup_epochs'):
            value = train.get(key, 0)
            if type(value) is not int or value < 0:
                raise ValueError(f'{key} must be a nonnegative integer')
        if (cfg.get('sigma_bridge', 0.) != 0. or sampling.get('sampler_type', 'ode') != 'ode'
                or sampling.get('temperature', 0.) or train.get('noise_weight', 0.)
                or train.get('rollout_weight', 0.)):
            raise ValueError('IsoHAT requires the zero-noise conditional bridge')
        if not cfg.get('frequency_split', True):
            raise ValueError('IsoHAT requires its residual bridge')
        if train.get('self_conditioned_bridge', False):
            if sampling.get('solver', 'heun') != 'euler' or sampling['steps'] not in (1,2):
                raise ValueError('Self-conditioned training uses the midpoint of deterministic two-step Euler')
            for key in ('start_residual_weight', 'sigma_train'):
                value = train.get(key, 0.)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'Invalid {key}')
            if not 0 <= train.get('bridge_noise_fraction', .5) <= .5:
                raise ValueError('At most half the bridge items may use training noise')
            potential_bound = train.get('atlas_potential_bound')
            if potential_bound is not None and (not math.isfinite(potential_bound) or potential_bound <= 0):
                raise ValueError('Atlas potential bound must be positive and finite')
    if train.get('rollout_weight', 0.):
        steps = train.get('rollout_steps', 3)
        if not 0 < train.get('rollout_fraction', .25) <= 1 or type(steps) is not int or steps < 2:
            raise ValueError('A rollout requires a fraction in (0, 1] and at least two steps')
    if cfg.get('atlas_weight',0) and not cfg.get('jetatlas'):
        raise ValueError('Atlas weight requires explicit TRAIN atlas settings')
    if cfg.get('online_atlas',False) and not cfg.get('atlas_weight',0):
        raise ValueError('Online geometry requires a trained atlas and router')
    if cfg.get('sigma_0',0) != 0:
        raise ValueError('v2 starts LL deterministically and HF at zero by default')
    return cfg


def make_model(cfg):
    from . import hybrid
    model = dict(cfg['model'])
    architecture = model.pop('architecture')
    sampling = cfg['sampling']
    if is_v6(cfg):
        from .mri_v6 import GeometricFlowSR25D
        if model.get('observation_model', 'box4') != 'box4':
            # Preserve FP32 in the resampling matrices. Convolution kernels
            # and the BF16 backbone continue to use tensor cores.
            torch.backends.cuda.matmul.allow_tf32 = False
        model_type = GeometricFlowSR25D
    elif architecture == 'IsoHATBridge25D':
        model_type = hybrid.IsoHATBridge25D
    else:
        model_type = hybrid.HybridWaveletNAFNet25D
    result = model_type(**model, sigma_bridge=cfg.get('sigma_bridge', 0.),
        frequency_split=cfg.get('frequency_split',True),
        use_band_whitening=cfg.get('use_band_whitening',True),
        sampler_type=sampling.get('sampler_type', 'ode'), solver=sampling.get('solver', 'heun'),
        temperature=sampling.get('temperature', 0.),
        base_interpolation=cfg.get('base_interpolation','bicubic'))
    result.online_geometry_start = sampling.get('online_geometry_start', 1.)
    result.eb_tau = sampling.get('eb_tau', .1)
    result.eb_noise_variance = sampling.get('eb_noise_variance')
    result.max_geometry_update = sampling.get('max_geometry_update')
    return result


def soft_pareto(metrics, baseline_psnr, tolerance=.5):
    """SSIM leads; LPIPS/FID/PSNR break ties, with a broad divergence floor."""
    names = ('psnr','ssim','lpips','fid')
    if any(not math.isfinite(metrics[k]) for k in names):
        raise ValueError('Finite four-metric VAL results required')
    eligible = metrics['psnr'] >= baseline_psnr-tolerance
    return eligible, (metrics['ssim'], -metrics['lpips'], -metrics['fid'], metrics['psnr'])


class V2Objective(nn.Module):
    def __init__(self, model, cfg, atlas=None, lpips_model=None):
        super().__init__()
        from .mri_v2_losses import ReconstructionLoss

        self.model, self.cfg, self.atlas = model, cfg, atlas
        self.reconstruction = ReconstructionLoss(cfg.get('loss'), lpips_model)
        train = cfg['train']
        self.bridge_weight = train.get('bridge_weight', 0.) if model.frequency_split else 0.
        self.noise_weight = train.get('noise_weight', 0.) if model.sigma_bridge else 0.
        self.rollout_weight = train.get('rollout_weight', 0.) if model.frequency_split else 0.
        self.atlas_weight = cfg.get('atlas_weight', 0.)
        self.isohat = is_isohat(cfg)
        self.self_conditioned = self.isohat and train.get('self_conditioned_bridge', False)
        self.correction = getattr(model, 'residual_correction', False)
        self.start_image_weight = train.get('start_image_weight', 1.)
        self.correction_weight = train.get('correction_weight', 0.)
        self.progress_weight = train.get('progress_weight', 0.)
        self.final_fraction = train.get('final_geometry_fraction', 0.)
        self.use_nmse = any(self.reconstruction.weights.get(k) for k in ('normalized_mse','detail_nmse'))
        if self.use_nmse and (not (self.self_conditioned or is_v6(cfg)) or not model.use_band_whitening
                              or model.state_codec != 'pixel_unshuffle'):
            raise ValueError('Normalized MSE requires shared TRAIN pixel-residual statistics')
        self.start_residual_weight = train.get('start_residual_weight', 0.)
        self.sigma_train = train.get('sigma_train', 0.)
        self.bridge_noise_fraction = train.get('bridge_noise_fraction', .5)
        self.atlas_potential_bound = train.get('atlas_potential_bound')
        self.bridge_warmup = train.get('bridge_warmup_epochs', 0)
        self.atlas_warmup = train.get('atlas_warmup_epochs', 0)
        self.set_epoch(0)
        if not self.isohat:
            self.model.epsilon.requires_grad_(bool(self.noise_weight))
        self.has_unused_parameters = (not self.self_conditioned and atlas is not None
            and (not self.atlas_weight or self.isohat and bool(self.atlas_warmup))
            and any(parameter.requires_grad for parameter in atlas.parameters()))

    def set_epoch(self, epoch):
        """Apply linear loss-weight ramps at a fractional, zero-based epoch."""
        if not math.isfinite(epoch) or epoch < 0:
            raise ValueError('Curriculum epoch must be finite and nonnegative')
        self.bridge_scale = self.bridge_weight * (min(1., epoch/self.bridge_warmup) if self.bridge_warmup else 1.)
        self.atlas_scale = self.atlas_weight * (min(1., epoch/self.atlas_warmup) if self.atlas_warmup else 1.)

    def _self_conditioned_forward(self, lr, hr, case_ids, base, condition):
        from .frequency_bridge import self_conditioned_bridge_state

        model = self.model
        with torch.no_grad(), torch.autocast(lr.device.type, enabled=False):
            target = model.normalize_state(model.codec.encode(hr-base))
        start, start_features = model(torch.zeros_like(target), condition, 0.,
                                      predict_noise=False, trusted_time=True)

        # Only the latter half needs a second bridge prediction. Both subsets
        # use their deployment readout through one batch of HR refinement.
        split = len(lr)//2 if self.bridge_scale else 0
        endpoint, features = start, start_features
        if split:
            state, time = self_conditioned_bridge_state(start[split:], sigma=self.sigma_train,
                noise_fraction=self.bridge_noise_fraction, preserve_ll=model.state_codec == 'haar')
            if self.correction:
                bridge, bridge_features, delta = model.correct_endpoint(start[split:], state, condition[split:])
            else:
                bridge, bridge_features = model(state, condition[split:], time,
                                                 predict_noise=False, trusted_time=True)
            endpoint = torch.cat((start[:split],bridge))
            features = torch.cat((start_features[:split],bridge_features))
        prediction = model.decode_prediction(endpoint, base, condition, bridge_features=features)
        rec_args = {'residual_scale': model.state_std.flatten()[0]} if self.use_nmse else {}
        if split:
            start_terms, bridge_terms = self.reconstruction(prediction, hr, split_at=split, **rec_args)
            loss = self.start_image_weight*start_terms.pop('loss') + self.bridge_scale*bridge_terms.pop('loss')
        else:
            start_terms = self.reconstruction(prediction, hr, **rec_args)
            loss = self.start_image_weight*start_terms.pop('loss')
            bridge_terms = {key: loss.new_zeros(()) for key in start_terms}
        terms = {f'start_{key}': value for key, value in start_terms.items()}
        terms.update({f'bridge_{key}': value for key, value in bridge_terms.items()})

        with torch.autocast(lr.device.type, enabled=False):
            epsilon = self.reconstruction.epsilon
            start_fp32 = start.float()
            residual = ((start_fp32-target).square()+epsilon**2).sqrt().mean()-epsilon
            with torch.no_grad():
                ratio = (start_fp32.square().mean()/target.square().mean().clamp_min(1.e-12)).sqrt()
        loss = loss + self.start_residual_weight*residual
        terms.update(start_residual=residual, start_residual_rms_ratio=ratio,
                     bridge_scale=loss.new_tensor(self.bridge_scale), atlas_scale=loss.new_tensor(self.atlas_scale))
        if self.correction:
            # Evaluate improvement per patch on exactly the same held-fixed first
            # prediction. The noisy midpoint never enters the residual target.
            if split:
                wanted = target[split:] - start_fp32[split:].detach()
                error = delta - wanted
                correction_loss = (error.square()+epsilon**2).sqrt().mean()-epsilon
                reduction = (wanted.square()-error.square()).flatten(1).mean(1)
                progress = (-reduction).relu().mean()
                loss = loss + self.bridge_scale*(self.correction_weight*correction_loss +
                                                 self.progress_weight*progress)
                change = delta.detach().square().mean().sqrt()
                improvement = reduction.detach().mean()
            else:
                # Keep DDP's fixed parameter set at zero curriculum weight.
                loss = loss + sum(p.flatten()[0]*0 for p in model.correction.parameters())
                correction_loss = progress = change = improvement = loss.new_zeros(())
            terms.update(correction_loss=correction_loss, progress_loss=progress,
                         correction_rms=change, endpoint_nmse_reduction=improvement)

        if self.atlas_weight:
            if self.atlas is None or case_ids is None:
                raise ValueError('TRAIN geometry requires cross-fitted atlas and case IDs')
            keys = ('jet_asym','jet_neighbor','jet_potential','router_kl','jet_query_sites')
            if self.atlas_potential_bound is not None:
                keys += ('jet_potential_raw',)
            if self.final_fraction:
                keys += ('jet_endpoint_loss', 'jet_final_loss')
            terms.update({key: loss.new_zeros(()) for key in keys})
        if self.atlas_scale:
            with torch.autocast(lr.device.type, enabled=False):
                # Fitted rows and deployment shrinkage are clean HR residuals
                # in TRAIN-whitened Haar HF units. Query the same endpoint,
                # without rescinding part of the residual at an interior time.
                options = {} if self.atlas_potential_bound is None else {'potential_bound': self.atlas_potential_bound}
                if self.final_fraction:
                    physical = prediction.float() - base.float()
                    options.update(final_prediction=model.normalize_haar(model.atlas_codec.encode(physical)),
                                   final_fraction=self.final_fraction)
                geometry = self.atlas(model.to_atlas_coefficients(endpoint.float()),
                    model.to_atlas_coefficients(target), case_ids, lr_features=lr, reference=hr, **options)
            loss = loss + self.atlas_scale*geometry.pop('loss')
            terms.update(geometry)
        elif self.atlas is not None:
            # Step zero has no atlas contribution. Keep every trainable router
            # in the DDP graph without running its geometry queries.
            loss = loss + sum(p.reshape(-1)[0]*0 for p in self.atlas.parameters() if p.requires_grad)
        terms['loss'] = loss
        return terms

    def _isohat_forward(self, lr, hr, case_ids, base, condition):
        from .frequency_bridge import sample_frequency_bridge

        model = self.model
        with torch.no_grad(), torch.autocast(lr.device.type, enabled=False):
            target = model.normalize_state(model.codec.encode(hr-base))
        start, features = model(torch.zeros_like(target), condition, 0.,
                                predict_noise=False, trusted_time=True)
        start_terms = self.reconstruction(model.decode_prediction(
            start, base, condition, bridge_features=features), hr)
        loss = start_terms.pop('loss')
        terms = {f'start_{key}': value for key, value in start_terms.items()}
        zero = loss.new_zeros(())
        terms.update({f'bridge_{key}': zero for key in start_terms})
        terms.update(bridge_scale=zero.new_tensor(self.bridge_scale), atlas_scale=zero.new_tensor(self.atlas_scale))
        endpoint = start
        anchor = .5
        if self.bridge_scale:
            state, time, _ = sample_frequency_bridge(target)
            endpoint, features = model(state, condition, time, predict_noise=False, trusted_time=True)
            bridge_terms = self.reconstruction(model.decode_prediction(
                endpoint, base, condition, bridge_features=features), hr)
            loss = loss + self.bridge_scale*bridge_terms.pop('loss')
            terms.update({f'bridge_{key}': value for key, value in bridge_terms.items()})
            anchor = time[:, None, None, None, None]

        if self.atlas_weight:
            if self.atlas is None or case_ids is None:
                raise ValueError('TRAIN geometry requires cross-fitted atlas and case IDs')
            terms.update({key: zero for key in ('jet_asym', 'jet_neighbor', 'jet_potential', 'router_kl',
                                                'jet_query_sites')})
            if self.atlas_scale:
                # The phase-packed bridge has no LL channel. Fit/query geometry
                # in a separately whitened physical Haar basis.
                with torch.autocast(lr.device.type, enabled=False):
                    geometry = self.atlas(
                        model.to_atlas_coefficients(endpoint.float()), model.to_atlas_coefficients(target),
                        case_ids, lr_features=lr,
                        state=model.to_atlas_coefficients(anchor*endpoint.float()), reference=hr)
                loss = loss + self.atlas_scale*geometry.pop('loss')
                terms.update(geometry)
        terms['loss'] = loss
        return terms

    def _bridge_supervision(self, clean, target_coefficients, prefix, terms):
        model = self.model
        epsilon = self.reconstruction.epsilon
        with torch.autocast(clean.device.type, enabled=False):
            bands = model.denormalize_haar(clean.float())-target_coefficients
            haar = bands.abs().mean()
            pixels = model.codec.decode(bands)
            pixel = (pixels.square()+epsilon**2).sqrt().mean()-epsilon
        terms[f'{prefix}_haar'] = haar
        terms[f'{prefix}_pixel'] = pixel
        return haar+pixel

    def forward(self, lr, hr, case_ids=None):
        from .frequency_bridge import sample_frequency_bridge, integrate_frequency_bridge

        m = self.model
        base = m.prepare_base(lr)
        condition = m.lr_encoder(lr)
        if is_v6(self.cfg):
            from .mri_v6 import flow_objective
            return flow_objective(self, lr, hr, base, condition)
        if self.self_conditioned:
            if getattr(m, 'detail_bridge', False):
                from .mri_v5 import detail_objective
                return detail_objective(self, lr, hr, case_ids, base, condition)
            return self._self_conditioned_forward(lr, hr, case_ids, base, condition)
        if self.isohat:
            return self._isohat_forward(lr, hr, case_ids, base, condition)
        with torch.no_grad(), torch.autocast(lr.device.type, enabled=False):
            target_coefficients = m.codec.encode(hr-base)
            target = m.normalize_haar(target_coefficients)
        zero = torch.zeros_like(target)

        # Every item receives structural/variance supervision from deployment X0.
        start, _ = m(zero, condition, 0., predict_noise=False, trusted_time=True)
        values = self.reconstruction(m.decode_prediction(start, base, condition), hr)
        loss = values['loss']
        terms = {f'start_{key}': value for key, value in values.items() if key != 'loss'}
        clean = start
        generated = .5*start if self.atlas_weight else None
        if self.bridge_weight or self.noise_weight:
            state, t, noise = sample_frequency_bridge(target, sigma_max=m.sigma_bridge)
            clean, epsilon = m(state, condition, t, predict_noise=bool(self.noise_weight), trusted_time=True)
            if self.bridge_weight:
                loss = loss + self.bridge_weight*self._bridge_supervision(clean, target_coefficients, 'bridge', terms)
            tau = t[:, None, None, None, None]
            if self.noise_weight:
                # Epsilon is defined only in the interior of a noisy bridge.
                interior = (tau > 0) & (tau < 1)
                hf_error = (epsilon[:, 1:].float()-noise[:, 1:]).square()*interior
                noise_loss = hf_error.sum()/(interior.sum()*hf_error[0].numel()).clamp_min(1)
                terms['noise_loss'] = noise_loss
                loss = loss + self.noise_weight*noise_loss
            if self.atlas_weight:
                # The generated state carries endpoint gradients into the potential.
                generated = tau*clean
                if m.sigma_bridge:
                    generated = generated+(state-tau*target)

        if self.rollout_weight:
            train = self.cfg['train']
            n = max(1, round(len(lr)*train.get('rollout_fraction', .25)))
            sub = [c[:n] for c in condition]
            with torch.no_grad():
                prefix, last_t = integrate_frequency_bridge(
                    lambda x, t: m(x, sub, t, predict_noise=False, trusted_time=True), zero[:n],
                    train.get('rollout_steps', 3), solver=self.model.solver, return_prefix=True)
            rollout, _ = m(prefix, sub, last_t, predict_noise=False, trusted_time=True)
            loss = loss + self.rollout_weight*self._bridge_supervision(rollout, target_coefficients[:n], 'rollout', terms)

        if self.atlas_weight:
            if self.atlas is None or case_ids is None:
                raise ValueError('TRAIN geometry requires cross-fitted atlas and case IDs')
            geometry = self.atlas(clean, target, case_ids, lr_features=lr, state=generated, reference=hr)
            terms.update({k:v for k,v in geometry.items() if k != 'loss'})
            loss = loss + self.atlas_weight*geometry['loss']
        terms['loss'] = loss
        return terms


def inference_predictor(model, cfg, atlas=None, steps=None):
    atlas = atlas if cfg.get('online_atlas',False) else None
    sampling = cfg['sampling']
    options = ({key: sampling[key] for key in ('eb_tau','eb_noise_variance','max_geometry_update')
                if key in sampling} if atlas is not None else {})

    def predict(lr, generator):
        return model.restore(lr, steps=steps or sampling['steps'],generator=generator,atlas=atlas,**options)
    return predict
