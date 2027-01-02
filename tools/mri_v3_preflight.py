"""Size and verify IsoHAT and geometric flow on real TRAIN data in Slurm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import yaml


GIB = 2**30
PEAK_LIMIT = 68 * GIB


def reservation_limit(cfg):
    # Leave at least ~9 GiB for CUDA/NCCL on the A800-80GB. Avoid dropping
    # another full encoder group for a sub-GiB difference in allocator bins.
    return 70 * GIB if cfg['model'].get('loom_arm') else PEAK_LIMIT


CANDIDATES = ((32, 3), (48, 4), (28, 2), (32, 4))
PROGRESSIVE_CANDIDATES = (
    ((32, 2), (48, 3), (48, 4), (32, 3)),
    ((12, 2), (8, 2), (8, 1), (4, 2)),
)
CORRECTION_CANDIDATES = (
    ((48, 4), (32, 2), (32, 4), (24, 4)),
    ((12, 2), (8, 2), (8, 3), (4, 4)),
)
DETAIL_CANDIDATES = (
    ((48, 4), (32, 3), (24, 4), (16, 4)),
    ((12, 3), (8, 2), (8, 4), (4, 4)),
)
FLOW_FALLBACKS = (((32, 3), (24, 4), (16, 4)), ((8, 2), (6, 4), (4, 4)))
# Keep the IXI optimizer batch fixed. Only the number of LR groups whose
# activations are recomputed changes. Pixel refinement stays checkpointed.
PYRAMID_CANDIDATES = (((32, 2), (32, 3), (32, 4)), ((32, 1), (32, 2), (32, 3), (32, 4)))
PYRAMID_PROBE_HEADROOM = 10 * GIB
PYRAMID_TERMS = ('tissue_nmse', 'z_nmse', 'pyramid_gain')
# Removing stage 2's last encoder checkpoint cost 7.7 GiB on the IXI pyramid.
PHASE_PROBE_HEADROOM = 9 * GIB
PHASE_TERMS = ('fine_nmse', 'phase_gradient', 'texture_energy', 'dc_excess')
RIDGE_LOSSES = ('ridge_vector', 'ridge_alignment', 'ridge_detail')
RIDGE_TERMS = (*RIDGE_LOSSES, 'ridge_prior_mse', 'ridge_mse_gain')
WEAVE_LOSSES = ('interior_detail', 'region_balance')
WEAVE_TERMS = (*WEAVE_LOSSES, 'tissue_prior_mse', 'tissue_mse_gain',
               'interior_prior_mse', 'interior_mse_gain')
FLOW_TERMS = ('loss', 'flow_matching', 'hf_nmse', 'mean_nmse', 'curvature_rms',
              'velocity_rms', 'dc_violation', 'gate_mean', 'uncertainty_loss',
              'start_residual_rms_ratio')


def is_flow(cfg):
    # The launch controller stays free of torch and CUDA imports.
    return cfg['model'].get('architecture') == 'GeometricFlowSR25D'


def required_gpus(cfg):
    model = cfg['model']
    phase = model.get('phase_transport', False)
    ridge = model.get('ridge_transport', False)
    weave = model.get('weave_transport', False)
    if type(weave) is not bool or weave and not ridge:
        raise ValueError('weave_transport requires ridge_transport')
    if (type(phase) is not bool
            or phase and (not is_flow(cfg) or model.get('pyramid_transport') is not True)):
        raise ValueError('phase_transport requires geometric flow with pyramid_transport')
    if type(ridge) is not bool or ridge and (not phase or model.get('detail_transport') is not True):
        raise ValueError('ridge_transport requires phase_transport and detail_transport')
    if is_flow(cfg) and (not cfg['train'].get('main_only') or 'stage2' not in cfg['train']):
        raise ValueError('Geometric flow requires two-stage main-only training')
    if ridge and (cfg.get('benchmark', {}).get('name') != 'ixi_t2'
                  or model.get('observation_model') != 'bicubic4' or model.get('observation_size') != 256
                  or cfg['data']['scale'] != 4 or cfg['train'].get('require_full_plane') is not True
                  or cfg['data']['patch_size'] != [7, 256, 256]
                  or cfg['train']['stage2']['patch_size'] != [5, 256, 256]
                  or cfg['evaluation']['patch_size'] != [5, 256, 256]):
        raise ValueError('ridge_transport requires full-plane IXI T2 x4 training and validation')
    return 3 if cfg['train'].get('main_only') else 4


STAGES = ('dataloader_h2d', 'lr_encoder', 'bridge_head', 'pixel_refinement',
          'reconstruction_loss', 'jetatlas_regularizer', 'backward', 'optimizer_and_ema_step')
FLOW_STAGES = ('dataloader_h2d', 'lr_encoder', 'bridge_head', 'pixel_refinement',
               'reconstruction_loss', 'chart', 'flow', 'backward', 'optimizer_and_ema_step')


def prepare_config(config, inventory, scratch, run_dir, weights, geometry):
    cfg = yaml.safe_load(config.read_text(encoding='utf-8'))
    with gzip.open(inventory, 'rt', encoding='utf-8') as stream:
        cohort = json.load(stream)
    if cohort['version'] != 1 or set(cohort['splits']) != {'train', 'val'} or 'test' in cohort['data']:
        raise ValueError('Expected indexed TRAIN/VAL cohorts')
    ids = [row['id'].casefold() for rows in cohort['splits'].values() for row in rows]
    if len(ids) != len(set(ids)) or any(not rows for rows in cohort['splits'].values()):
        raise ValueError('Expected nonempty isolated TRAIN and VAL cases')
    data = {**cohort['data'], **{key: cfg['data'][key] for key in ('patch_size', 'augment', 'memmap_dir')}}
    if data['scale'] != 4 or data.get('debug_case_limit') is not None:
        raise ValueError('Expected the full paired XY4 cohort')
    data['memmap_dir'] = str(Path(data['memmap_dir']).resolve(strict=True))
    expected_manifest = cfg['train'].get('memmap_manifest_sha256')
    if expected_manifest is not None:
        manifest = json.loads((Path(data['memmap_dir'])/'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('manifest_sha256') != expected_manifest:
            raise ValueError('TRAIN memmap manifest does not match the expected SHA-256')
        print(json.dumps({'memmap_manifest_sha256': expected_manifest, 'pairs': manifest['pair_count'],
                          'bytes': sum(manifest['sizes'].values())}), flush=True)
    root = Path(os.environ['MRI_DATA_ROOT']).resolve(strict=True) if is_flow(cfg) else None
    for split in ('train', 'val'):
        if not all(Path(path).is_absolute() and Path(path).is_dir() for path in data[split].values()):
            raise ValueError(f'The inventory must identify accessible absolute {split} roots')
        if root is not None:
            for key in ('root_lq', 'root_hq'):
                prefix = root if cfg.get('benchmark') else Path('data/MRI_SR')
                relative = Path(cfg['data'][split][key]).relative_to(prefix)
                if Path(data[split][key]).resolve() != (root / relative).resolve():
                    raise ValueError(f'{split}.{key} inventory path differs from MRI_DATA_ROOT/{relative}')
    cfg.update(data=data, run_dir=str(run_dir))
    cfg['perceptual']['weights_dir'] = str(weights)
    cfg['train']['geometry_cache'] = str(geometry)
    with gzip.open(scratch / 'trainval_inventory.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump({**cohort, 'data': data}, stream, allow_nan=False)
    return cfg


class StageTimer:
    def __init__(self, torch):
        self.torch = torch
        self.events = None

    @contextmanager
    def mark(self, name):
        if self.events is None:
            yield
            return
        start, end = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        yield
        end.record()
        self.events.setdefault(name, []).append((start, end))

    def wrap(self, module, method, name, stack):
        original = getattr(module, method)

        def timed(*args, **kwargs):
            with self.mark(name):
                return original(*args, **kwargs)

        stack.callback(setattr, module, method, original)
        setattr(module, method, timed)

    def read(self):
        return {key: sum(start.elapsed_time(end) for start, end in pairs)
                for key, pairs in self.events.items()}


def validation_pair(model, cases, cfg, context, scratch):
    from vemgsbm.mri_infer import _infer_case
    from vemgsbm.mri_v2 import inference_predictor

    cases = sorted(cases, key=lambda case: (len(case.lq), case.id))[:context.world_size]
    metrics = {}
    for steps in (1, 2):
        totals, error = [0., 0., 0., 0.], None
        try:
            for case in cases[context.rank::context.world_size]:
                with tempfile.TemporaryDirectory(dir=scratch) as temporary:
                    _, row = _infer_case(case, Path(temporary) / 'case', model, None, cfg, context.device,
                                         cfg['train']['validation_seed'], steps, 1,
                                         volume_predictor=inference_predictor(model, cfg, steps=steps))
                ssim_count = row['ssim_slice_count']
                totals = [a+b for a,b in zip(totals, (row['squared_error_sum'], row['pixel_count'],
                                                     row['mean_slice_ssim']*ssim_count, ssim_count))]
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        context.check_errors(error)
        sse, pixels, ssim, slices = context.sum(totals)
        metrics[str(steps)] = dict(psnr=-10*math.log10(max(sse/pixels, 1.e-30)), ssim=ssim/slices)
    return dict(cases=[case.id for case in cases], metrics=metrics,
                two_minus_one={key: metrics['2'][key]-metrics['1'][key] for key in ('psnr','ssim')})


def compare_shrinkage(model,atlas,cfg,lr):
    from vemgsbm.mri_v2 import inference_predictor

    reference = inference_predictor(model,cfg,atlas,steps=2)(lr,None).float()
    legacy = {**cfg,'online_atlas':True,'sampling':{**cfg['sampling'],
              'eb_tau':.1,'eb_noise_variance':.001,'max_geometry_update':.05}}
    calibrated = {**cfg,'online_atlas':True}
    values = {}
    for label,settings in (('default',legacy),('preset',calibrated)):
        online = inference_predictor(model,settings,atlas,steps=2)(lr,None).float()
        change = online-reference
        values[label] = {'image_rms':float(change.square().mean().sqrt()),'image_max_abs':float(change.abs().max())}
        if not all(math.isfinite(value) for value in values[label].values()):
            raise FloatingPointError('Nonfinite online Atlas shrinkage')
    return values


def flow_bank_diagnostics(bank, case_count):
    summary = bank['diagnostics']
    if (bank['jetatlas'] is not None or summary['train_case_count'] != case_count
            or not 0 <= summary['observation']['tolerance'] < math.inf):
        raise ValueError(f'Invalid TRAIN geometric flow statistics: {summary}')
    return summary


def flow_measurements(terms, *, final, pyramid=False, phase=False, ridge=False, weave=False, arm=None):
    import torch

    weave = weave or bool(arm)
    ridge = ridge or weave
    phase = phase or ridge
    pyramid = pyramid or phase
    if pyramid and not all(key in terms for key in PYRAMID_TERMS):
        raise RuntimeError('Missing pyramid supervision or gain')
    if phase and (missing := [key for key in PHASE_TERMS if key not in terms]):
        raise RuntimeError(f'Missing phase supervision: {missing}')
    if ridge and (missing := [key for key in RIDGE_TERMS if key not in terms]):
        raise RuntimeError(f'Missing ridge supervision: {missing}')
    if weave and (missing := [key for key in WEAVE_TERMS if key not in terms]):
        raise RuntimeError(f'Missing weave supervision: {missing}')
    values = torch.stack([value.detach().reshape(()) for value in terms.values()]).float().tolist()
    checks = dict(zip(terms, values, strict=True))
    if arm:
        required = ('polarity', 'magnitude', 'pyramid_excess', 'innovation_prior_mse', 'ordinary_prior_mse')
        if (any(checks.get(k, -1.) < 0 for k in required)
                or not {'ordinary_mse_gain', 'innovation_mse_gain'} <= checks.keys()
                or arm in ('B', 'C', 'E') and checks['curvature_rms'] != 0):
            raise RuntimeError('Invalid Loom supervision or chart mode')
    if (not all(math.isfinite(value) for value in values)
            or not 0 <= checks['dc_violation'] <= 2.e-5
            or pyramid and min(checks['tissue_nmse'], checks['z_nmse']) < 0
            or phase and min(checks[key] for key in PHASE_TERMS) < 0
            or phase and final and checks['fine_nmse'] == 0
            or ridge and min(checks[key] for key in (*RIDGE_LOSSES, 'ridge_prior_mse')) < 0
            or weave and min(checks[key] for key in (*WEAVE_LOSSES, 'tissue_prior_mse',
                                                      'interior_prior_mse')) < 0
            or final and (checks['velocity_rms'] <= 0 or
                          arm not in ('B', 'C', 'E') and checks['curvature_rms'] <= 0)):
        raise RuntimeError(f'Invalid geometric flow supervision: {checks}')
    if pyramid or 'bounded_lr_mae' in checks:
        return checks
    return {key: checks[key] for key in FLOW_TERMS}


def flow_parameter_groups(model, *, pyramid, phase, ridge=False):
    # Assign sibling heads before their parents so a live child
    # cannot conceal a dead pyramid or flow module on any rank.
    modules = {}
    if ridge:
        modules['ridge'] = model.flow.pyramid.ridge
        if getattr(model, 'weave_transport', False):
            modules['tissue'] = model.flow.pyramid.tissue
        if getattr(model, 'loom_arm', None):
            modules['innovation'] = model.flow.pyramid.loom
    if phase:
        modules['phase'] = model.flow.pyramid.phase
    if pyramid:
        modules['pyramid'] = model.flow.pyramid
    if model.detail_transport:
        modules['corrector'] = model.flow.corrector
    modules['flow'] = model.flow
    groups, assigned = {}, set()
    for name, module in modules.items():
        groups[name] = [p for p in module.parameters() if p not in assigned]
        assigned.update(groups[name])
    return groups


def gradient_norms(groups, *, flow, final):
    import torch

    norms = {}
    for name, group in groups.items():
        grads = [p.grad.detach().float().norm() for p in group if p.grad is not None]
        if flow and len(grads) != sum(p.requires_grad for p in group):
            raise RuntimeError(f'Missing trainable parameter gradients in {name}')
        norms[name] = float(torch.stack(grads).norm()) if grads else 0.
    required = ('chart', 'flow', 'refinement')
    if 'pyramid' in groups:
        required += ('pyramid', 'corrector')
    if 'phase' in groups:
        required += ('phase',)
    if 'ridge' in groups:
        required += ('ridge',)
    if 'tissue' in groups:
        required += ('tissue',)
    if 'innovation' in groups:
        required += ('innovation',)
    if flow and (not all(math.isfinite(value) for value in norms.values())
                 or final and min(norms[key] for key in required) <= 0):
        raise RuntimeError(f'Invalid geometric flow gradients: {norms}')
    return norms


def fit_train_bank(config, inventory, geometry):
    """Run once in a short-lived worker on the allocated node, never in the controller."""
    import torch
    from vemgsbm.datasets import training_data
    from vemgsbm.mri_v2 import make_model
    from vemgsbm.mri_v2_train import (geometry_contract, initialize_from_ema,
                                      prepare_train_geometry)
    from vemgsbm.runtime import atomic_save, load_checkpoint, read_config, setup

    cfg = read_config(config)
    count = required_gpus(cfg)
    if torch.cuda.device_count() != count or any('A800' not in torch.cuda.get_device_name(i) for i in range(count)):
        raise RuntimeError(f'TRAIN geometry fitting requires {count} allocated A800s')
    device = setup(cfg['train']['seed'], 'cuda:0', cfg['train']['threads'])
    train, _, digest, identity = training_data(cfg, inventory, return_base=False, fast_trusted=True)
    if {row['split'] for row in identity} != {'train','val'}:
        raise ValueError('Unexpected geometry inventory')
    model = make_model(cfg).to(device)
    cached = geometry.is_file()
    bank = (load_checkpoint(geometry) if cached else
            prepare_train_geometry(model, train, cfg, device, digest))
    if bank['contract'] != geometry_contract(cfg,digest):
        raise ValueError('Stale TRAIN geometry in this run')
    model.set_band_statistics(bank['statistics'])
    initialize_from_ema(model, cfg, digest)
    if is_flow(cfg):
        summary = flow_bank_diagnostics(bank, len(train.cases))
        print(json.dumps({'flow_statistics':summary, 'cached':cached},allow_nan=False),flush=True)
    else:
        from vemgsbm.jetatlas import JetAtlasRegularizer
        atlas = JetAtlasRegularizer.from_payload(bank['jetatlas'])
        summary = atlas.diagnostics()
        if (atlas.version != 5 or summary['quadratic_support_fraction'] <= 0 or
                summary['train_case_count'] != len(train.cases)):
            raise RuntimeError(f'Insufficient TRAIN chart coverage: {summary}')
        print(json.dumps({'detail_atlas':summary, 'cached':cached},allow_nan=False),flush=True)
    if not cached:
        atomic_save(bank, geometry)


def rank_trial(args):
    import torch
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader
    from vemgsbm.datasets import training_data
    from vemgsbm.distributed import initialize_distributed
    from vemgsbm.mri_perceptual import load_extractors
    from vemgsbm.mri_v2 import V2Objective, make_model
    from vemgsbm.mri_v2_train import (EpochPatchSampler, _compile_backbone, _cuda_convolution_layout,
                                    _optimizer, _optimizer_groups, geometry_contract, initialize_from_ema,
                                    training_stage_config, validate)
    from vemgsbm.runtime import atomic_save, load_checkpoint, read_config, setup
    from vemgsbm.training_state import ModelEMA

    context = initialize_distributed('cuda', timeout_minutes=12)
    try:
        root_config = read_config(args.config)
        expected = required_gpus(root_config) if args.compiled else 1
        if context.world_size != expected or 'A800' not in torch.cuda.get_device_name(context.device):
            raise ValueError('A800 rank allocation does not match the preflight mode')
        cfg = training_stage_config(root_config,args.stage) if 'stage2' in root_config['train'] else root_config
        settings = cfg['train']
        flow = is_flow(cfg)
        pyramid = cfg['model'].get('pyramid_transport', False)
        phase = cfg['model'].get('phase_transport', False)
        ridge = cfg['model'].get('ridge_transport', False)
        stage_names = FLOW_STAGES if flow else STAGES
        main_only = settings.get('main_only', False)
        if main_only and (args.quality or not args.compiled):
            raise ValueError('Main model preflight only runs a distributed training smoke test')
        batch_size = settings['batch_size']
        setup(settings['seed'], str(context.device), settings['threads'] if args.compiled else 1)
        train, val, digest, _ = training_data(cfg, args.inventory, return_base=False, fast_trusted=True)
        bank = load_checkpoint(settings['geometry_cache'])
        if bank['contract'] != geometry_contract(root_config,digest):
            raise ValueError('Preflight requires the matching fitted TRAIN geometry')
        model = make_model(cfg).to(context.device).train()
        _cuda_convolution_layout(model)
        model.set_band_statistics(bank['statistics'])
        initialize_from_ema(model,cfg,digest)
        if flow:
            flow_bank_diagnostics(bank, len(train.cases))
            atlas = None
        else:
            from vemgsbm.jetatlas import JetAtlasRegularizer
            atlas = JetAtlasRegularizer.from_payload(bank['jetatlas']).to(context.device)
        extractors = load_extractors(cfg['perceptual']['weights_dir'], context.device)
        objective = V2Objective(model, cfg, atlas)
        if objective.has_unused_parameters:
            raise RuntimeError('The formal objective must use all trainable parameters')
        parameters = [parameter for parameter in objective.parameters() if parameter.requires_grad]
        optimizer = _optimizer(_optimizer_groups(parameters, settings, model), settings, context.device)
        ema = ModelEMA(model, settings['ema_decay'], warmup=settings['ema_warmup'])

        sample = EpochPatchSampler(train, context.world_size, context.rank, seed=settings['seed'])
        loader = DataLoader(train, batch_size=batch_size, sampler=sample, num_workers=settings['workers'],
                            pin_memory=True, persistent_workers=True, prefetch_factor=4)
        torch.manual_seed(settings['seed'] + context.rank)
        iterator = iter(loader)
        timer = StageTimer(torch)
        steps = 9 if main_only else 76 if args.quality else (14 if args.compiled else 4)
        tail_batch = sample.num_samples % batch_size if args.quality else 0
        warmup = 3 if args.compiled else 2
        records, losses, gradients = [], [], []
        counters = None
        shrinkage_input = None
        detail_input = None
        with ExitStack() as stack:
            if args.compiled:
                _compile_backbone(model, settings, context, stack)
                from torch._dynamo.utils import counters

                if not hasattr(model.lr_encoder.forward, '_torchdynamo_orig_callable'):
                    raise RuntimeError('LR encoder was not wrapped by torch.compile')
                wrapped = DistributedDataParallel(objective, device_ids=[context.local_rank],
                    broadcast_buffers=False, gradient_as_bucket_view=True, find_unused_parameters=False)
            else:
                wrapped = objective
            timer.wrap(model.lr_encoder, 'forward', 'lr_encoder', stack)
            timer.wrap(model, 'forward', 'bridge_head', stack)
            timer.wrap(objective.reconstruction, 'forward', 'reconstruction_loss', stack)
            groups = dict(lr_encoder=list(model.lr_encoder.parameters()), refinement=list(model.refinement.parameters()))
            if flow:
                timer.wrap(model.refinement, 'forward', 'pixel_refinement', stack)
                for name in ('chart', 'flow'):
                    timer.wrap(getattr(model, name), 'forward', name, stack)
                groups['chart'] = list(model.chart.parameters())
                groups.update(flow_parameter_groups(model, pyramid=pyramid, phase=phase, ridge=ridge))
            else:
                timer.wrap(model, 'decode_prediction', 'pixel_refinement', stack)
                timer.wrap(atlas, 'forward', 'jetatlas_regularizer', stack)
                groups['jetatlas'] = [p for p in atlas.parameters() if p.requires_grad]
                if model.residual_correction:
                    groups['correction'] = list(model.correction.parameters())
                if model.detail_bridge:
                    groups['detail_lift'] = list(model.detail_lift.parameters())
            other = {id(p) for group in groups.values() for p in group}
            groups['bridge_head'] = [p for p in parameters if id(p) not in other]
            for index in range(steps + bool(tail_batch)):
                # The first update checks DDP at zero curriculum weight. Later
                # measurements use the fully active training graph and peak LR.
                objective.set_epoch(5. if index or args.stage==2 else 0.)
                if index == warmup and not flow:
                    torch.cuda.reset_peak_memory_stats(context.device)
                if index == steps:
                    sample.set_progress(0,sample.num_samples//batch_size,batch_size)
                    iterator = iter(loader)
                timed = warmup <= index < (steps-1 if main_only else warmup+10)
                timer.events = {} if timed else None
                start = time.perf_counter()
                batch = next(iterator)
                loader_ms = (time.perf_counter()-start)*1000
                with timer.mark('h2d'):
                    lr = batch['lr'].to(context.device, non_blocking=True)
                    hr = batch['hr'].to(context.device, non_blocking=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    terms = wrapped(lr, hr, batch['id'])
                if flow:
                    flow_values = flow_measurements(terms, final=index == steps-1,
                                                    pyramid=pyramid, phase=phase, ridge=ridge,
                                                    weave=cfg['model'].get('weave_transport', False),
                                                    arm=cfg['model'].get('loom_arm'))
                elif not torch.isfinite(terms['loss']):
                    raise FloatingPointError('Nonfinite preflight loss')
                with timer.mark('backward'):
                    terms['loss'].backward()
                if not flow and model.residual_correction and index == steps-1:
                    required = ('jet_final_loss', 'jet_endpoint_loss', 'correction_loss',
                                'bridge_normalized_mse', 'bridge_texture_ssim')
                    if not torch.stack([terms[k].detach() for k in required]).isfinite().all():
                        raise FloatingPointError('Nonfinite correction supervision')
                    if not model.correction.weight.grad.norm() > 0:
                        raise RuntimeError('Inactive correction head')
                    if model.detail_bridge:
                        checks = {key:float(terms[key].detach()) for key in (
                            'pinned_drift','bridge_detail_nmse','bridge_texture_contrast',
                            'jet_confidence','jet_secant','dc_leakage','endpoint_nmse_reduction')}
                        if (not all(math.isfinite(value) for value in checks.values())
                                or checks['dc_leakage'] > 2.e-5 or checks['jet_confidence'] <= 0
                                or checks['pinned_drift'] <= 0 or not model.detail_lift.mix.weight.grad.norm() > 0):
                            raise RuntimeError(f'Invalid HF correction: {checks}')
                        print(json.dumps({'rank':context.rank, 'detail_checks':checks}),flush=True)
                if not timed and (index in {0, steps-1} or args.quality and index % 8 == 0):
                    gradients.append(gradient_norms(groups, flow=flow, final=index == steps-1))
                with timer.mark('optimizer_and_ema_step'):
                    grad = torch.nn.utils.clip_grad_norm_(parameters, settings['clip_grad_norm'], error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    ema.update(model)
                torch.cuda.synchronize(context.device)
                elapsed = (time.perf_counter()-start)*1000
                if flow:
                    losses.append(dict(**flow_values, norm=float(grad)))
                else:
                    loss = float(terms['loss'].detach())
                    potential = float(terms['jet_potential'].detach())
                    if not math.isfinite(potential):
                        raise FloatingPointError('Nonfinite JetAtlas potential')
                    losses.append(dict(loss=loss, jet_potential=potential, norm=float(grad),
                                       residual_rms_ratio=float(terms['start_residual_rms_ratio'].detach())))
                if timed:
                    row = timer.read()
                    row.update(dataloader_h2d=loader_ms+row['h2d'], loader_ms=loader_ms, wall_ms=elapsed)
                    records.append(row)
                if context.is_main and (index < 4 or (index+1) % 8 == 0):
                    print(json.dumps(dict(update=index+1, ms=elapsed, peak_gib=torch.cuda.max_memory_allocated()/GIB,
                                          **losses[-1])), flush=True)
                if index == steps and len(lr) != tail_batch:
                    raise RuntimeError('Preflight did not exercise the expected short last batch')
                if not main_only and args.compiled and args.stage==2 and index==steps-1:
                    shrinkage_input = lr[:1].clone()
                    if model.detail_bridge:
                        detail_input = (lr[:2].clone(),hr[:2].clone(),batch['id'][:2])
                del lr, hr, batch, terms
        peaks = dict(peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
        graph_count = counters['stats']['unique_graphs'] if counters is not None else 0
        if args.compiled and not graph_count:
            raise RuntimeError('No compiled graph executed')
        stages = {key: statistics.mean(row.get(key,0.) for row in records) for key in (*stage_names,'loader_ms','h2d')}
        local = dict(rank=context.rank, **peaks, timings=stages,
                     wall_ms=statistics.mean(row['wall_ms'] for row in records),
                     gradients=gradients, losses=losses, compiled_graphs=graph_count)
        if shrinkage_input is not None:
            with torch.no_grad():
                local['shrinkage']=compare_shrinkage(ema.model,atlas,cfg,shrinkage_input)
        if detail_input is not None:
            from vemgsbm.mri_v5 import curvature_probe
            local['curvature_probe'] = curvature_probe(ema.model,atlas,cfg,*detail_input)
            print(json.dumps({'rank':context.rank, 'curvature_probe':local['curvature_probe']},
                             allow_nan=False),flush=True)
        scratch = os.environ['GSBM_SCRATCH_DIR']
        paired = validation_pair(ema.model, val.all_cases, cfg, context, scratch) if args.quality else None
        smoke = None
        # Skip VAL when even one worker already exceeded the budget. Include
        # the peak during validation in the accepted flow trial's reservation.
        if args.measure_val and (not flow or not context.sum([peaks['peak_reserved'] > reservation_limit(cfg)])[0]):
            start = time.perf_counter()
            metrics, _ = validate(ema.model,val.all_cases,cfg,context,scratch,atlas,extractors)
            smoke = {**metrics,'seconds':time.perf_counter()-start}
            if flow:
                local.update(peak_reserved=torch.cuda.max_memory_reserved(),
                             peak_allocated=torch.cuda.max_memory_allocated())
        ranks = [local]
        if context.is_distributed:
            ranks = [None]*context.world_size
            torch.distributed.all_gather_object(ranks,local)
        wall_ms = max(row['wall_ms'] for row in ranks)
        result = dict(batch_size=batch_size, checkpointing=cfg['model']['gradient_checkpointing'], ranks=ranks,
                      peak_allocated=max(row['peak_allocated'] for row in ranks),
                      peak_reserved=max(row['peak_reserved'] for row in ranks),
                      wall_ms=wall_ms, patches_per_second=1000*batch_size*context.world_size/wall_ms,
                      tail_batch=tail_batch,
                      validation=paired, validation_smoke=smoke, stage=args.stage,
                      patch_size=settings.get('patch_size',cfg['data']['patch_size']),
                      stage_mean_ms={key:statistics.mean(row['timings'][key] for row in ranks)
                                                        for key in stage_names})
        if flow and args.stage == 1:
            result['flow_diagnostics'] = bank['diagnostics']
        context.main_call(lambda: atomic_save(result, args.output, json_file=True))
        del extractors
    finally:
        context.cleanup()


def preflight(args):
    scratch = args.scratch.resolve()
    cfg = prepare_config(args.config,args.inventory,scratch,args.run_dir.resolve(),
                         args.weights.resolve(strict=True),args.geometry.resolve())
    devices = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(devices) != required_gpus(cfg) or not all(devices):
        raise RuntimeError(f'Expected {required_gpus(cfg)} Slurm CUDA devices')
    local_fit = is_flow(cfg) or cfg['model'].get('detail_bridge')
    if local_fit:
        if args.geometry.resolve() != scratch/'train_geometry.pt':
            raise ValueError('The new TRAIN fit belongs in the run scratch directory')
        if cfg.get('benchmark'):
            if cfg['train'].get('initial_ema') or not cfg['benchmark'].get('inventory_sha256'):
                raise ValueError('Public benchmarks require scratch training and a locked inventory')
        elif is_flow(cfg) and not Path(cfg['train']['initial_ema']).is_file():
            raise FileNotFoundError(cfg['train']['initial_ema'])
        fit_config = scratch/'fit.yaml'
        fit_config.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--fit-geometry',
                        '--config',str(fit_config),'--inventory',str(scratch/'trainval_inventory.json.gz'),
                        '--geometry',str(args.geometry.resolve())],check=True)
    elif not args.geometry.is_file():
        raise FileNotFoundError(args.geometry)

    def trial(batch, checkpoint, tag, device=None, quality=False, stage=1, measure_val=False):
        candidate = copy.deepcopy(cfg)
        if stage==2:
            candidate['train']['stage2'].update(batch_size=batch,gradient_checkpointing=checkpoint)
        else:
            candidate['train'].update(batch_size=batch, accumulation_steps=1)
            candidate['model']['gradient_checkpointing'] = checkpoint
        config, output, log = (scratch/f'{tag}.{extension}' for extension in ('yaml','json','log'))
        config.write_text(yaml.safe_dump(candidate,sort_keys=False),encoding='utf-8')
        command = [sys.executable]
        env = dict(os.environ)
        if device is None:
            command.extend(('-m','torch.distributed.run','--standalone',f'--nproc-per-node={len(devices)}'))
        else:
            env['CUDA_VISIBLE_DEVICES'] = device
        command.extend((str(Path(__file__).resolve()),'--worker','--config',str(config),
                        '--inventory',str(scratch/'trainval_inventory.json.gz'),'--output',str(output),
                        '--stage',str(stage)))
        if device is None:
            command.append('--compiled')
        if quality:
            command.append('--quality')
        if measure_val:
            command.append('--measure-val')
        print(json.dumps(dict(trial=tag,batch_size=batch,checkpointing=checkpoint)),flush=True)
        with log.open('w',encoding='utf-8') as stream:
            process = subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
        details = log.read_text(encoding='utf-8',errors='replace')
        if process.returncode:
            if 'out of memory' in details.lower() or 'OutOfMemoryError' in details:
                print(json.dumps(dict(trial=tag,result='oom')),flush=True)
                return None
            raise RuntimeError(f'Preflight trial failed ({log})\n{details[-6000:]}')
        stride_warning = device is None and 'Grad strides do not match bucket view strides' in details
        if stride_warning and not local_fit:
            raise RuntimeError(f'DDP gradient stride warning ({log})')
        row = json.loads(output.read_text(encoding='utf-8'))
        if local_fit:
            # A stride conversion adds a copy. Its cost is included in the
            # measured time, so keep the result and record the diagnostic.
            row['gradient_stride_warning'] = stride_warning
        print(json.dumps({key:value for key,value in dict(trial=tag,**row).items() if key!='ranks'}),flush=True)
        return candidate,row

    if 'stage2' in cfg['train']:
        progressive_preflight(cfg,scratch,devices,trial)
        return

    with ThreadPoolExecutor(max_workers=4) as executor:
        trials = [executor.submit(trial,batch,mode,f'eager_{index}',devices[index])
                  for index,(batch,mode) in enumerate(CANDIDATES)]
        tested = [result for future in trials if (result := future.result()) is not None]
    # The compiled graph retains fewer activations. Apply the memory limit to
    # compiled measurements rather than discarding a fit based on eager peaks.
    eligible = [row for _,row in tested]
    if not eligible:
        raise RuntimeError('No real-data eager trial fit on the allocated A800s')
    compiled = []
    for index,row in enumerate(eligible):
        result = trial(row['batch_size'],row['checkpointing'],f'ddp_{index}')
        if result is not None and result[1]['peak_reserved'] <= PEAK_LIMIT:
            compiled.append(result)
            if len(compiled) == 2:
                break
    if not compiled:
        raise RuntimeError('No compiled four-rank trial fit within the A800 reservation budget')
    selected, profile = max(compiled,key=lambda result: (result[1]['peak_reserved'] >= 59*GIB,
                                                        result[1]['patches_per_second']))
    quality = trial(profile['batch_size'],profile['checkpointing'],'quality',quality=True)
    if quality is None:
        raise RuntimeError('Selected candidate did not complete the real-data convergence trial')
    profile.update(convergence=quality[1],gate_job_id=os.environ['SLURM_JOB_ID'])
    (scratch/'measured.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
    delta = quality[1]['validation']['two_minus_one']
    if min(delta.values()) < 0:
        raise RuntimeError(f'Two-step preflight scores are below the one-step readout: {delta}')
    serialized = yaml.safe_dump(selected,sort_keys=False).encode('utf-8')
    (scratch/'formal.yaml').write_bytes(serialized)
    profile['formal_sha256'] = hashlib.sha256(serialized).hexdigest()
    (scratch/'selected.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')


def progressive_preflight(cfg,scratch,devices,trial):
    selected = copy.deepcopy(cfg)
    flow = is_flow(cfg)
    pyramid = flow and cfg['model'].get('pyramid_transport', False)
    phase = cfg['model'].get('phase_transport', False)
    ridge = cfg['model'].get('ridge_transport', False)
    main_only = cfg['train'].get('main_only',False)
    limit = reservation_limit(cfg)
    world = required_gpus(cfg)
    if len(devices) != world:
        raise ValueError('Preflight device count does not match the training profile')
    stage_reports = []
    val_seconds = None
    validation_smoke = None
    plan_candidates = (CORRECTION_CANDIDATES if cfg['model'].get('residual_correction')
                       else PROGRESSIVE_CANDIDATES)
    if cfg['model'].get('detail_bridge'):
        plan_candidates = DETAIL_CANDIDATES
    if pyramid:
        train = cfg['train']
        if train.get('accumulation_steps', 1) != 1 or train['stage2'].get('accumulation_steps', 1) != 1:
            raise ValueError('Pyramid preflight requires one optimizer update per global batch of 96')
        plan_candidates = PYRAMID_CANDIDATES
        if phase:
            # Keep the global batch at 96 even on OOM. The encoder accepts
            # partial group counts as integers and full checkpointing as True.
            groups = cfg['model'].get('groups', 6)
            plan_candidates = tuple(tuple((32, mode) for mode in (*range(start, groups), True))
                                    for start in (2, 1))
    elif flow:
        train, second = cfg['train'], cfg['train']['stage2']
        preferred = ((train['batch_size'], cfg['model']['gradient_checkpointing']),
                     (second['batch_size'], second['gradient_checkpointing']))
        fallbacks = FLOW_FALLBACKS
        if cfg.get('benchmark'):
            fallbacks = (((24, 4), (16, 4), (12, 4), (8, 4)),) * 2
        plan_candidates = [[first, *(p for p in smaller if p[0] < first[0])]
                           for first, smaller in zip(preferred, fallbacks, strict=True)]
    for stage,candidates in enumerate(plan_candidates,1):
        eager = []
        if not main_only:
            with ThreadPoolExecutor(max_workers=world) as executor:
                screens = [executor.submit(trial,batch,mode,f's{stage}_eager_{i}',devices[i],stage=stage)
                           for i,(batch,mode) in enumerate(candidates)]
                eager = [row for f in screens if (row:=f.result()) is not None]
        # Some shapes only fit after compilation drops eager activations.
        # Probe the preferred large batches before the conservative fallbacks.
        compiled = []
        for i,(batch,mode) in enumerate(candidates):
            result = trial(batch,mode,f's{stage}_ddp_{i}',stage=stage,measure_val=(val_seconds is None))
            if result is None:
                continue
            _,row = result
            if flow and row['peak_reserved'] > limit:
                continue
            if not flow and row['validation_smoke'] is not None:
                val_seconds = row['validation_smoke']['seconds']
                validation_smoke = row['validation_smoke']
            if row['peak_reserved'] <= limit:
                compiled.append(row)
                if main_only or len(compiled)==2:
                    break
        if not compiled:
            raise RuntimeError(f'No compiled {world}-rank candidate completed stage {stage} under {limit//GIB} GiB')
        if flow and stage == 1:
            # The sole accepted stage-1 trial must have passed VAL with the
            # same weights, graph and reservation, even after an OOM retry.
            validation_smoke = compiled[0]['validation_smoke']
            if not validation_smoke:
                raise RuntimeError('Geometric flow requires whole-VAL smoke on the selected first stage')
            val_seconds = validation_smoke['seconds']
        if pyramid:
            # The shorter second stage may fit all encoder activations. Allow
            # one extra compile only with clear headroom on every rank. An
            # OOM keeps the proven plan.
            first = compiled[0]
            headroom = PHASE_PROBE_HEADROOM if phase else PYRAMID_PROBE_HEADROOM
            if (stage == 2 and type(first['checkpointing']) is int and first['checkpointing'] == 1
                    and first['peak_reserved'] <= limit - headroom):
                result = trial(first['batch_size'], 'refinement_only', 's2_ddp_refinement_only',
                               stage=2, measure_val=False)
                if result is not None and result[1]['peak_reserved'] <= limit:
                    compiled.append(result[1])
            chosen = max(compiled, key=lambda row: row['patches_per_second'])
            # The short smoke timing is noisy. For ridge only, spend spare
            # memory on saved encoder activations within 1% of peak throughput.
            if ridge and not cfg['model'].get('weave_transport') and len(compiled) == 2:
                extra = compiled[1]
                if (extra['peak_reserved'] > first['peak_reserved']
                        and extra['patches_per_second'] >= .99 * chosen['patches_per_second']):
                    chosen = extra
        else:
            maximum = max(row['patches_per_second'] for row in compiled)
            in_target = [row for row in compiled if row['peak_reserved'] >= 60*GIB
                         and row['patches_per_second'] >= .98*maximum]
            chosen = max(in_target or compiled,key=lambda row:row['patches_per_second'])
        if stage==1:
            plan = selected['train']
            selected['model']['gradient_checkpointing'] = chosen['checkpointing']
            plan['batch_size'] = chosen['batch_size']
        else:
            plan = selected['train']['stage2']
            plan.update(batch_size=chosen['batch_size'],gradient_checkpointing=chosen['checkpointing'])
        if main_only and plan['samples_per_epoch'] % (world*chosen['batch_size']):
            raise ValueError('Main model uses full batches to avoid tail recompilation')
        steps = math.ceil(plan['samples_per_epoch']/(world*chosen['batch_size'])) * plan['epochs']
        stage_reports.append({**chosen,'training_steps':steps,'training_seconds':steps*chosen['wall_ms']/1000,
                              'eager_survivors':len(eager),
                              'candidates':[{k:row[k] for k in ('batch_size','checkpointing','wall_ms',
                                  'patches_per_second','peak_allocated','peak_reserved')} for row in compiled]})
        print(json.dumps({'selected_stage':stage,'batch_size':chosen['batch_size'],
                          'checkpointing':chosen['checkpointing'],'step_ms':chosen['wall_ms']}),flush=True)
    val_count = sum(epoch==1 and selected['train'].get('val_first_epoch',False)
                    or epoch % selected['train']['val_every_epochs']==0
                    or epoch==selected['train']['epochs'] for epoch in range(1,selected['train']['epochs']+1))
    val_count += selected['train']['stage2']['epochs'] + bool(selected['train'].get('val_first_epoch_compare_steps'))
    serialized = yaml.safe_dump(selected,sort_keys=False).encode('utf-8')
    profile = dict(main_only=main_only,world_size=world,
                   gate_job_id=os.environ['SLURM_JOB_ID'],formal_sha256=hashlib.sha256(serialized).hexdigest(),
                   stages=stage_reports,validation_seconds=val_seconds,validation_count=val_count,
                   validation_smoke=validation_smoke,
                   projected_hours=(sum(stage['training_seconds'] for stage in stage_reports)+
                                    val_count*val_seconds)/3600)
    if flow:
        profile['architecture'] = cfg['model']['architecture']
    (scratch/'formal.yaml').write_bytes(serialized)
    (scratch/'selected.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--inventory',type=Path,required=True)
    for path in ('scratch','run-dir','weights','geometry','output'):
        parser.add_argument('--'+path,type=Path)
    parser.add_argument('--fit-geometry','--fit-detail',action='store_true')
    for flag in ('worker','compiled','quality','measure-val'):
        parser.add_argument('--'+flag,action='store_true')
    parser.add_argument('--stage',type=int,choices=(1,2),default=1)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Use sbatch to allocate A800 GPUs')
    if args.fit_geometry and args.geometry:
        fit_train_bank(args.config,args.inventory,args.geometry)
    elif args.worker and args.output:
        rank_trial(args)
    elif not args.worker and all((args.scratch,args.run_dir,args.weights,args.geometry)):
        preflight(args)
    else:
        parser.error('Expected worker output or controller scratch, run directory, weights and TRAIN geometry')


if __name__ == '__main__':
    main()
