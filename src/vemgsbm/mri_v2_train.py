"""Four-metric, TRAIN/VAL-only training for the opt-in MRI v2 ablations."""
import argparse
from contextlib import ExitStack, nullcontext
import copy
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .datasets import build_mri_split_dataset, training_data
from .distributed import initialize_distributed
from .mri_v2 import V2Objective, is_isohat, is_v6, make_model, soft_pareto, inference_predictor
from .runtime import atomic_save, fingerprint, read_config, project_path, load_checkpoint, setup
from .training_state import ModelEMA, warmup_cosine


class EpochPatchSampler(DistributedSampler):
    """Send epoch identity to persistent workers, and resume without decoding skipped batches."""

    offset = 0

    def set_progress(self, epoch, next_batch, batch_size):
        self.set_epoch(epoch)
        self.offset = min(self.num_samples, next_batch * batch_size)

    def __iter__(self):
        indices = islice(super().__iter__(), self.offset, None)
        return ((self.epoch, index) for index in indices)

    def __len__(self):
        return self.num_samples - self.offset


def _capture_rng(device):
    algorithm, keys, position, has_gauss, cached_gauss = np.random.get_state()
    return dict(python=random.getstate(), numpy=(algorithm, keys.tolist(), position, has_gauss, cached_gauss),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _restore_rng(state, device):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _should_validate(epoch, settings):
    completed = epoch + 1
    return (completed == settings["epochs"]
            or completed == 1 and settings.get("val_first_epoch", False)
            or completed % settings.get("val_every_epochs", 1) == 0
            or completed > settings["epochs"] - settings.get("val_final_epochs", 10))


def _check_patch(value, scale, name):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(type(n) is not int or n < 1 for n in value)
            or any(n % scale for n in value[1:])):
        raise ValueError(f'{name} must contain positive ZYX sizes with XY divisible by scale')


def training_stage_config(cfg, stage):
    """Project stage-specific optimizer, loader and memory settings from the run config."""
    if stage == 1:
        return cfg
    if stage != 2 or not is_isohat(cfg) or not isinstance(cfg['train'].get('stage2'), dict):
        raise ValueError('Stage 2 requires an IsoHAT train.stage2 mapping')
    overrides = cfg['train']['stage2']
    required = {'epochs', 'samples_per_epoch', 'batch_size', 'learning_rate', 'patch_size'}
    allowed = required | {'schedule_epochs', 'warmup_epochs', 'min_lr_ratio', 'loss',
                          'gradient_checkpointing', 'refinement_chunk', 'accumulation_steps'}
    if required - overrides.keys() or overrides.keys() - allowed:
        raise ValueError(f'Invalid train.stage2 fields: missing={sorted(required-overrides.keys())}, '
                         f'unknown={sorted(overrides.keys()-allowed)}')
    for name in ('epochs', 'samples_per_epoch', 'batch_size', 'accumulation_steps'):
        if name in overrides and (type(overrides[name]) is not int or overrides[name] < 1):
            raise ValueError(f'train.stage2.{name} must be a positive integer')
    if ('refinement_chunk' in overrides and overrides['refinement_chunk'] is not None
            and (type(overrides['refinement_chunk']) is not int or overrides['refinement_chunk'] < 1)):
        raise ValueError('train.stage2.refinement_chunk must be a positive integer or null')
    if not math.isfinite(overrides['learning_rate']) or overrides['learning_rate'] <= 0:
        raise ValueError('train.stage2.learning_rate must be positive and finite')
    _check_patch(overrides['patch_size'], cfg['data']['scale'], 'train.stage2.patch_size')
    settings = {k: v for k, v in cfg['train'].items() if k != 'stage2'}
    settings.update(warmup_epochs=0, schedule_epochs=overrides['epochs'], val_first_epoch=False,
                    val_first_epoch_compare_steps=False, val_every_epochs=1, val_final_epochs=0,
                    require_full_plane=True)
    model_keys = {'gradient_checkpointing', 'refinement_chunk'}
    settings.update({k: v for k, v in overrides.items() if k not in model_keys | {'loss'}})
    return {**cfg, 'train': settings, 'loss': {**cfg['loss'], **overrides.get('loss', {})},
            'model': {**cfg['model'], **{k: overrides[k] for k in model_keys if k in overrides}}}


def evaluation_config(cfg):
    """Select a common evaluation tile without changing the inventory or checkpoint config."""
    patch = cfg.get('evaluation', {}).get('patch_size')
    if patch is None:
        return cfg
    _check_patch(patch, cfg['data']['scale'], 'evaluation.patch_size')
    return {**cfg, 'data': {**cfg['data'], 'patch_size': patch}}


def _optimizer_groups(parameters, settings, model):
    if getattr(model, 'geometric_flow', False):
        multiplier = settings.get('flow_lr_multiplier', 1.)
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError('Invalid learning rate multiplier for the new flow and chart')
        new = set(model.chart.parameters()) | set(model.flow.parameters())
        parameters = [dict(params=[p for p in parameters if p not in new]),
                      dict(params=[p for p in parameters if p in new], lr=settings['learning_rate']*multiplier)]
    return parameters


def _optimizer(parameters, settings, device):
    kwargs = dict(lr=settings["learning_rate"], weight_decay=settings.get("weight_decay", 1.e-4))
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(parameters, **kwargs, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(parameters, **kwargs)


def _cuda_convolution_layout(model):
    torch.nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
    torch.nn.utils.convert_conv3d_weight_memory_format(model, torch.channels_last_3d)
    # The single-channel stem receives planar input and returns a contiguous
    # weight gradient. Depthwise convolutions consume channels-last features
    # and keep that layout, including in their compiled backward passes.
    for layer in model.modules():
        if isinstance(layer, torch.nn.Conv3d) and layer.in_channels == 1 and layer.groups == 1:
            layer.weight.data = layer.weight.detach().clone(memory_format=torch.contiguous_format)
    # Bound cuDNN v8 autotuning probes on the full HR patch shape.
    torch.backends.cudnn.benchmark_limit = 4


def _compile_backbone(model, settings, context, stack):
    # DDP owns the eager objective and original parameters. Compile stable tensor
    # subgraphs without specializing on case IDs, fold sizes, or logging.
    if context.device.type != "cuda" or not settings.get("compile", True):
        return
    compile_encoder = settings.get('compile_lr_encoder', not hasattr(model, 'atlas_codec'))
    require_encoder = compile_encoder and hasattr(model, 'atlas_codec')
    try:
        from torch._dynamo import config as dynamo_config
        from torch._inductor import config as inductor_config

        stack.enter_context(dynamo_config.patch(suppress_errors=not require_encoder))
        threads = int(os.environ.get("TORCHINDUCTOR_COMPILE_THREADS", "1"))
        stack.enter_context(inductor_config.patch(compile_threads=threads))
        modules = (('bridge_head',model), ('refinement',model.refinement))
        if compile_encoder:
            modules += (('lr_encoder',model.lr_encoder),)
        compiled = [torch.compile(module.forward, fullgraph=require_encoder and name=='lr_encoder')
                    for name,module in modules]
    except (AttributeError, ImportError, RuntimeError, ValueError) as exc:
        if require_encoder:
            raise
        if context.is_main:
            print(json.dumps({"compile_fallback": f"{type(exc).__name__}: {exc}"}), flush=True)
        return
    for (_,module), forward in zip(modules, compiled, strict=True):
        stack.callback(setattr,module,'forward',module.forward)
        module.forward = forward
    if context.is_main:
        print(json.dumps({'compile_modules': [name for name,_ in modules]}),flush=True)


def geometry_contract(cfg, digest):
    contract = dict(manifest=digest, base=cfg['base_interpolation'],
        whitening=cfg.get('use_band_whitening',True),patch=cfg['data']['patch_size'],
        atlas=cfg.get('jetatlas'),atlas_weight=cfg.get('atlas_weight',0),seed=cfg['train']['seed'])
    if is_isohat(cfg):
        contract.update(state_codec=cfg['model'].get('state_codec','pixel_unshuffle'),
                        atlas_codec='haar', geometry_augmentation=False)
    if is_v6(cfg):
        contract.update(chart='conditional_quadratic_v6', tangent_dim=cfg['model']['tangent_dim'],
                        geometry=cfg['geometry'], observation=cfg['model'].get('observation_model','box4_train_p95'))
        if 'observation_size' in cfg['model']:
            contract['observation_size'] = cfg['model']['observation_size']
        if cfg['model'].get('detail_transport'):
            from .detail_transport import DetailObservation
            contract.update(detail_transport='steered_midpoint_v1',
                            bounded_iterations=DetailObservation.iterations)
        if cfg['model'].get('pyramid_transport'):
            contract.update(slab_sampling='stratified_depth_v1',
                            geometry=dict(cfg['geometry']),
                            patch=list(cfg['train'].get('patch_size', cfg['data']['patch_size'])))
        if cfg['model'].get('phase_transport'):
            from .precision_observation import PrecisionObservation
            contract.update(phase_transport='overlapping_haar_v1',
                            bounded_iterations=PrecisionObservation.iterations)
        if cfg['model'].get('ridge_transport'):
            contract.update(ridge_transport='chart_hr_jet_v1')
        if cfg['model'].get('weave_transport'):
            contract.update(weave_transport='packed_xy_confidence_tissue_v1')
        if cfg['model'].get('loom_arm'):
            contract.update(loom_arm=cfg['model']['loom_arm'])
    return contract


def _stratified_geometry_slabs(dataset, slabs_per_case, seed):
    """Choose one real, contiguous TRAIN slab wholly inside each depth stratum."""
    if dataset.split != 'train' or type(slabs_per_case) is not int or slabs_per_case < 2:
        raise ValueError('Stratified calibration requires multiple slabs per TRAIN case')
    if len({case.id.casefold() for case in dataset.cases}) != len(dataset.cases):
        raise ValueError('Duplicate TRAIN case in stratified calibration')

    # Reuse the paired dataset's PNG and memmap readers. Each entry in this
    # private view has just one legal start, so worker RNG cannot move a slab.
    view = copy.copy(dataset)
    view.augment = False
    view.samples_per_epoch, view.samples_per_volume = None, 1
    view.cases, view._windows = [], []
    depth = dataset.patch_size[0]
    pairs = zip(dataset.cases, dataset._windows, strict=True)
    for case, starts in sorted(pairs, key=lambda pair: pair[0].id):
        rng = random.Random(f'{seed}:{case.id}')
        length = len(case.indices)
        for i in range(slabs_per_case):
            first = i * length // slabs_per_case
            stop = (i + 1) * length // slabs_per_case
            valid = [z for z in starts if first <= z and z + depth <= stop]
            if not valid:
                raise ValueError(f'No contiguous TRAIN slab of depth {depth} in {case.id} [{first}, {stop})')
            view.cases.append(case)
            view._windows.append([rng.choice(valid)])
    view.set_epoch(0)
    return view


@torch.no_grad()
def _prepare_isohat_geometry(model, dataset, cfg, device, digest):
    from .jetatlas import _site_rows, JetAtlasRegularizer

    device = torch.device(device)
    settings = cfg.get('jetatlas',{})
    seed = cfg['train']['seed']
    lr_dim = int(settings.get('lr_dim',9))
    if lr_dim not in (1,9):
        raise ValueError('IsoHAT TRAIN geometry expects one or nine raw LR router features')
    generator = torch.Generator().manual_seed(seed)
    flow = is_v6(cfg)
    pyramid = flow and cfg['model'].get('pyramid_transport', False)
    samples = (_stratified_geometry_slabs(dataset, cfg['geometry']['slabs_per_case'], seed)
               if pyramid else dataset)
    loader = DataLoader(samples,batch_size=8,shuffle=False,num_workers=cfg['train'].get('workers',6),
                        pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(seed))
    total = torch.zeros(16,device=device,dtype=torch.float64)
    squared = torch.zeros_like(total)
    phase_sum, phase_squared = total.new_zeros(()), total.new_zeros(())
    is_phase = cfg['model'].get('state_codec','pixel_unshuffle') == 'pixel_unshuffle'
    use_atlas = bool(cfg.get('atlas_weight',0.))
    patches, lows, case_ids = [], [], []
    count = processed = 0
    model.eval()
    for item in loader:
        lr = item['lr'].to(device,non_blocking=True)
        hr = item['hr'].to(device,non_blocking=True)
        residual = hr-model.prepare_base(lr)
        coeff = model.atlas_codec.encode(residual)
        haar = coeff.double()
        axes = (0,2,3,4)
        total += haar.sum(axes)
        squared += haar.square().sum(axes)
        if is_phase:
            # PixelUnshuffle permutes residual pixels. Sharing moments avoids
            # scaling otherwise equivalent subpixel phases differently.
            physical = residual.double()
            phase_sum += physical.sum()
            phase_squared += physical.square().sum()
        count += coeff.numel()//16
        if flow:
            # Preserve the original site budget and edge fraction per slab.
            sites = cfg['geometry']['sites_per_case']
            if model.detail_transport:
                from .detail_transport import geometry_sites
                locations = geometry_sites(lr, sites, cfg['geometry']['edge_fraction'], generator)
            else:
                locations = torch.randint(math.prod(coeff.shape[2:]), (len(lr), sites), generator=generator)
            patches.append(_site_rows(coeff[:,1:], locations.to(device)).flatten(0,1).cpu())
        elif use_atlas:
            grid_sites = math.prod(coeff.shape[2:])
            locations = torch.stack([torch.randperm(grid_sites,generator=generator)[:settings.get('sites_per_case',64)]
                                     for _ in range(len(lr))]).to(device)
            patches.append(_site_rows(coeff[:,1:],locations,1).flatten(0,1).cpu())
            lows.append(_site_rows(lr,locations,int(lr_dim==9)).flatten(0,1).cpu())
            case_ids.extend(case for case in item['id'] for _ in range(locations.shape[1]))
        processed += len(lr)
        if processed % 104 == 8 or processed == len(samples):
            print(json.dumps({'TRAIN_bank_patches':processed,'total':len(samples)}),flush=True)
    if not count:
        raise ValueError('No usable TRAIN patches for geometry')
    mean = total/count
    std = (squared/count-mean.square()).clamp_min(1.e-8).sqrt().float().cpu()
    mean = mean.float().cpu()
    if is_phase:
        state_mean = phase_sum/(16*count)
        state_std = (phase_squared/(16*count)-state_mean.square()).clamp_min(1.e-8).sqrt()
        state_mean = state_mean.float().cpu().repeat(16)
        state_std = state_std.float().cpu().repeat(16)
    else:
        state_mean,state_std = mean,std
    contract = geometry_contract(cfg,digest)
    stats = dict(mean=mean,std=std,state_mean=state_mean,state_std=state_std,
                 identity={'split':'train',**contract},coefficient_count=count)
    if flow:
        from .observation_v6 import fit_observation_v6
        from .mri_v6 import fit_frame
        if model.whole_plane:
            report = dict(operator=model.observation.kind, tolerance=0.5/65535,
                          source='synthetic_uint16_rounding', bounded_projection='alternating_8')
            if model.detail_transport:
                report.update(bounded_projection=f'accelerated_{model.observation.iterations}',
                              lift='cell_mean_right_inverse')
            if model.phase_transport:
                report.update(bounded_projection=f'guarded_{model.observation.iterations}',
                              readout='overlapping_haar_null_update')
            if model.ridge_transport:
                report.update(readout='overlapping_haar_then_chart_hr_jet')
            if model.weave_transport:
                report.update(readout='packed_haar_confidence_jet_tissue')
            if model.loom_arm:
                report.update(readout='signed_fine_innovation', chart_mode=model.chart.mode)
        else:
            report = fit_observation_v6(dataset, max_cases=cfg['geometry']['calibration_cases'], seed=seed)
        chart, diagnostics = fit_frame(torch.cat(patches), stats, model.chart.dim, seed)
        if pyramid:
            diagnostics['sampled_slab_count'] = stats['sampled_slab_count'] = processed
        stats.update(chart, observation_tolerance=report['tolerance'])
        model.set_band_statistics(stats)
        return dict(statistics=stats, jetatlas=None, manifest=digest, contract=contract,
                    diagnostics=dict(train_case_count=len(dataset.cases), observation=report, **diagnostics))
    model.set_band_statistics(stats)
    atlas = None
    if use_atlas:
        rows = torch.cat(patches)
        if cfg.get('use_band_whitening',True):
            rows = (rows-mean[1:].repeat_interleave(9))/(std[1:].repeat_interleave(9)+1.e-6)
        atlas = JetAtlasRegularizer.fit_from_bank(rows,case_ids,settings,
                                                lr_features=torch.cat(lows),split='train')
    return dict(statistics=stats,jetatlas=None if atlas is None else atlas.payload(),manifest=digest,contract=contract)


def prepare_train_geometry(model, dataset, cfg, device, digest):
    """Deterministic case-balanced TRAIN bank. No VAL tensors or cached old bases."""
    from .jetatlas import hf_patches, lr_router_rows, JetAtlasRegularizer
    if dataset.split != 'train':
        raise ValueError('Only TRAIN may fit whitening/PCA/router/atlas')
    ds = copy.copy(dataset)
    if hasattr(ds,'augment'):
        ds.augment = False
    ds.samples_per_epoch = None
    ds.samples_per_volume = cfg.get('jetatlas',{}).get('patches_per_case',1)
    ds.set_epoch(0)
    if is_isohat(cfg):
        return _prepare_isohat_geometry(model,ds,cfg,device,digest)
    count, total, squared = 0, torch.zeros(16,dtype=torch.float64), torch.zeros(16,dtype=torch.float64)
    # Store selected coefficient neighborhoods before whitening; fold PCA is fitted later.
    patches, lows, cases = [], [], []
    settings = cfg.get('jetatlas',{})
    sites = settings.get('sites_per_case',64)
    gen = torch.Generator().manual_seed(cfg['train']['seed'])
    model.eval()
    with torch.no_grad():
        for idx in range(len(ds)):
            item = ds[idx]
            lr, hr = item['lr'][None].to(device), item['hr'][None].to(device)
            coeff = model.codec.encode(hr-model.prepare_base(lr))
            flat = coeff.movedim(1,0).reshape(16,-1).double().cpu()
            count += flat.shape[1]
            total += flat.sum(1)
            squared += flat.square().sum(1)
            if cfg.get('atlas_weight',0):
                rows = hf_patches(coeff).cpu()
                selected = torch.randperm(len(rows), generator=gen)[:sites]
                patches.append(rows[selected])
                # Router uses raw LR+state, so its conditioning does not become stale as the encoder learns.
                low_rows = lr_router_rows(lr, int(settings.get('lr_dim',9)), grid_shape=coeff.shape[2:]).cpu()
                lows.append(low_rows[selected])
                cases.extend([item['id']]*len(selected))
            if idx % 100 == 0:
                print(json.dumps({'TRAIN_bank_patches':idx+1,'total':len(ds)}),flush=True)
    mean = (total/count).float()
    std = (squared/count-(total/count).square()).clamp_min(1.e-8).sqrt().float()
    stats = {'mean':mean,'std':std,'identity':{'split':'train','manifest':digest,
        'base':cfg['base_interpolation'],'patch_size':cfg['data']['patch_size'],
        'patches_per_case':ds.samples_per_volume,'seed':cfg['train']['seed']},'coefficient_count':count}
    model.set_band_statistics(stats)
    atlas = None
    if cfg.get('atlas_weight',0):
        rows = torch.cat(patches)
        # hf_patches flattens channel-major 3x3 neighborhoods.
        if cfg.get('use_band_whitening',True):
            rows = (rows-mean[1:].repeat_interleave(9))/(std[1:].repeat_interleave(9)+1.e-6)
        atlas = JetAtlasRegularizer.fit_from_bank(rows, cases, settings,
            lr_features=torch.cat(lows),split='train')
    return {'statistics':stats, 'jetatlas':None if atlas is None else atlas.payload(),
        'manifest':digest,'contract':geometry_contract(cfg,digest)}


@torch.no_grad()
def validate(model, cases, cfg, context, directory, atlas=None, extractors=None, steps=None,
             *, predictor_factory=None, slice_psnr=False, on_scored_case=None):
    """Unchanged Hann inference, pooled SSE, equal slices, exact perceptual models."""
    from .mri_infer import _infer_case
    from .mri_perceptual import FeatureMoments, consume_case, frechet_distance, load_extractors
    from .mri_v2_diagnostics import textured_region_ssim
    from .mri_v2_losses import local_moments
    predictor = inference_predictor(model,cfg,atlas,steps)
    inference_cfg = evaluation_config(cfg)
    if cfg.get('tta_mode','none') != 'none':
        from .mri_transforms import ensemble_predictor
        predictor = ensemble_predictor(predictor,cfg['tta_mode'])
    scratch = os.environ.get('GSBM_SCRATCH_DIR') or directory
    paired, features = extractors or load_extractors(project_path(cfg['perceptual']['weights_dir']),context.device)
    predicted, reference = FeatureMoments(), FeatureMoments()
    totals = np.zeros(9,dtype=np.float64)
    records = []
    error = None
    try:
        for case in cases[context.rank::context.world_size]:
            with tempfile.TemporaryDirectory(dir=scratch) as temp:
                folder = Path(temp)/'case'
                _, row = _infer_case(case,folder,model,None,inference_cfg,context.device,
                    cfg['train']['validation_seed'],steps or cfg['sampling']['steps'],1,
                    volume_predictor=predictor_factory(case, predictor) if predictor_factory else predictor)
                if slice_psnr:
                    # Reuse the scored final slices. Match the pooled PSNR floor for exact matches.
                    slices = row['slices']
                    row['mean_slice_psnr'] = math.fsum(
                        -10*math.log10(max(s['mse'], 1.e-30)) for s in slices) / len(slices)
                    row['perfect_slice_count'] = sum(s['perfect_match'] for s in slices)
                diagnostics = np.zeros(4, dtype=np.float64)

                def observe(prediction, truth):
                    p = torch.from_numpy(np.array(prediction, copy=True))[None, None].to(context.device)
                    y = torch.from_numpy(truth)[None, None].to(context.device)
                    _, vp = local_moments(p)
                    _, vy = local_moments(y)
                    diagnostics[0] += float(vp.double().sum())
                    diagnostics[1] += float(vy.double().sum())
                    for z in range(len(truth)):
                        value = textured_region_ssim(p[:, :, z:z+1], y[:, :, z:z+1])
                        if value is not None and math.isfinite(value):
                            diagnostics[2] += value
                            diagnostics[3] += 1

                volume = np.load(folder/'mean.npy', mmap_mode='r', allow_pickle=False)
                try:
                    perceptual = consume_case(volume,case,paired,features,predicted,reference,
                        context.device,cfg['perceptual'].get('batch_size',8),observe=observe)
                    if on_scored_case is not None:
                        extra = on_scored_case(case, volume)
                        if extra is not None:
                            row['texture_stats'] = extra
                finally:
                    volume._mmap.close()
                totals += [row['squared_error_sum'],row['pixel_count'],
                    row['mean_slice_ssim']*row['ssim_slice_count'],row['ssim_slice_count'],
                    perceptual['lpips_sum'],*diagnostics]
                records.append({'case_id':case.id,**{k:v for k,v in row.items() if k!='slices'},**perceptual})
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    context.check_errors(error)
    result = context.sum(totals.tolist())
    predicted.reduce(context); reference.reduce(context)
    # FID eigensolve once on rank zero, then broadcast identical model-selection metrics.
    fid = context.main_call(lambda:frechet_distance(predicted,reference),broadcast_result=True)
    mse = result[0]/result[1]
    metrics = dict(psnr=-10*math.log10(max(mse,1.e-30)),ssim=result[2]/result[3],
        lpips=result[4]/result[3],fid=fid,local_variance_ratio=result[5]/max(result[6],1.e-30),
        textured_region_ssim=result[7]/max(result[8],1),pixel_count=int(result[1]),slice_count=int(result[3]))
    if context.is_distributed:
        gathered = [None]*context.world_size
        torch.distributed.all_gather_object(gathered,records)
        records = [r for shard in gathered for r in shard]
    if sorted(r['case_id'] for r in records) != sorted(c.id for c in cases):
        raise RuntimeError('Incomplete or duplicated whole-case VAL coverage')
    if is_v6(cfg):
        from .mri_infer import observation_summary
        metrics.update(observation_summary(records))
    return metrics, records


@torch.no_grad()
def midpoint_probe(model, low, high):
    """Small TRAIN diagnostic. Freeze skip and LR, vary only the second predictor input."""
    base = model.prepare_base(low)
    condition = model.lr_encoder(low)
    first, features = model(model.zero_state(low, base), condition, 0., trusted_time=True)
    detail = getattr(model, 'detail_bridge', False)
    if detail:
        first = model.refined_anchor(first, features, base, condition)
    midpoint = model.correction_midpoint(first)
    result = {}
    if detail:
        step1 = model.detail_readout(first, base)
        result['first_image_mse'] = float((step1-high).square().mean())
    for label, state in [('clean', midpoint), ('zero', torch.zeros_like(midpoint)),
                         ('permuted', midpoint.roll(1, 0))]:
        endpoint, features, delta = model.correct_endpoint(first, state, condition)
        sr = (model.detail_readout(endpoint, base) if detail
              else model.decode_prediction(endpoint, base, condition, bridge_features=features))
        if label == 'clean':
            reference, reference_delta = sr, delta
            if detail:
                result['max_cell_mean_change'] = float(model.codec.encode(sr-step1).mean(1).abs().amax())
        else:
            result[label + '_delta_rms'] = float((reference_delta-delta).square().mean().sqrt())
            result[label + '_image_rms'] = float((reference-sr).square().mean().sqrt())
        result[label + '_image_mse'] = float((sr-high).square().mean())
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError('Nonfinite midpoint sensitivity')
    return result


def initialize_from_ema(model, cfg, digest):
    """Load only compatible weights from a pinned, VAL-selected run. Refit the atlas."""
    settings = cfg['train']
    if not settings.get('initial_ema'):
        return
    path = project_path(settings['initial_ema'])
    if fingerprint(path) != settings.get('initial_sha256'):
        raise ValueError('Initial EMA checksum differs from the run configuration')
    parent = load_checkpoint(path)
    if (parent.get('format_version') != 6 or parent.get('manifest_sha256') != digest
            or parent.get('evaluation_weights') != 'ema' or parent.get('next_batch', 0)
            or 'test' in parent['config']['data'] or not (model.detail_bridge or is_v6(cfg))
            or parent['config']['base_interpolation'] != cfg['base_interpolation']):
        raise ValueError('Incompatible initial EMA or different TRAIN/VAL cohort')
    current = model.state_dict()
    saved = parent['ema_model']
    for key in ('state_std','state_mean','band_mean','band_std'):
        if not torch.allclose(saved[key], current[key].cpu(), rtol=1.e-4, atol=1.e-6):
            raise ValueError('Initial EMA TRAIN residual scales do not match the new fit')
        saved[key] = current[key]
    if is_v6(cfg):
        model.import_prior(saved)
        print(json.dumps({'initial_ema_epoch':parent['epoch'], 'new_modules':['chart', 'flow'],
                          'initial_sha256':settings['initial_sha256']}),flush=True)
        return
    missing = {key for key in current if key.startswith('detail_lift.')}
    if not missing or set(saved) != set(current)-missing:
        raise ValueError('Only the new detail lift may be missing from the v4 EMA')
    model.load_state_dict({**current, **saved}, strict=True)
    print(json.dumps({'initial_ema_epoch':parent['epoch'], 'new_parameters':sorted(missing),
                      'initial_sha256':settings['initial_sha256']}),flush=True)


def run(config, inventory=None, device='auto', resume=None, evaluate=False):
    from .jetatlas import JetAtlasRegularizer
    from .mri_perceptual import load_extractors
    cfg = read_config(config)
    settings = cfg['train']
    isohat = is_isohat(cfg)
    stages = [cfg]
    if 'stage2' in settings:
        stages.append(training_stage_config(cfg, 2))
    evaluation_config(cfg)
    if evaluate and resume is None:
        raise ValueError('--evaluate requires --resume with a frozen checkpoint')
    for key, default, minimum in (
            ('workers', 6, 0), ('val_every_epochs', 1, 1), ('val_final_epochs', 10, 0),
            ('save_every_updates', 0, 0), ('accumulation_steps', 1, 1), ('report_every_updates', 32, 1)):
        value = settings.get(key, default)
        if type(value) is not int or value < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}')
    context = initialize_distributed(device)
    run_dir = project_path(cfg['run_dir'])
    run_dir.mkdir(parents=True,exist_ok=True)
    lock = None
    try:
        def acquire():
            nonlocal lock
            if os.name == 'posix':
                import fcntl
                lock = open(run_dir/'.v2.lock','a')
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (run_dir/'last.pt').exists() and not resume:
                raise FileExistsError('Run already exists; use --resume')
        context.main_call(acquire)
        setup(settings['seed'],str(context.device),settings.get('threads',4))
        train, val, digest, identity = training_data(cfg,inventory,return_base=False,fast_trusted=True)
        if any(row['split'] == 'test' for row in identity):
            raise ValueError('TEST may not enter v2 development identity')
        model = make_model(cfg).to(context.device)
        cuda = context.device.type == 'cuda'
        if cuda:
            _cuda_convolution_layout(model)
        old = load_checkpoint(resume) if resume else None
        if old and (old['manifest_sha256'] != digest or old['config'] != cfg or old['world_size'] != context.world_size):
            raise ValueError('Resume identity/config/WORLD_SIZE differs')
        if evaluate:
            model.set_band_statistics(old['band_statistics'])
            model.load_state_dict(old['ema_model'])
            atlas = JetAtlasRegularizer.from_payload(old['jetatlas']).to(context.device) if old['jetatlas'] else None
            if atlas is not None:
                atlas.load_state_dict(old['jetatlas_state'])
                atlas.eval()
            metrics, records = validate(model.eval(),val.all_cases,cfg,context,run_dir,atlas)
            context.main_call(lambda:atomic_save({'metrics':metrics,'cases':records,'checkpoint_sha256':fingerprint(resume)},
                run_dir/'final_val.json',json_file=True))
            return metrics
        bank_path = run_dir/'train_geometry.pt'
        if isohat:
            if settings.get('geometry_cache'):
                bank_path = project_path(settings['geometry_cache'])
            elif os.environ.get('GSBM_SCRATCH_DIR'):
                bank_path = Path(os.environ['GSBM_SCRATCH_DIR'])/'train_geometry.pt'
        def prepare():
            if bank_path.exists():
                bank = load_checkpoint(bank_path)
                if bank.get('contract') != geometry_contract(cfg,digest):
                    raise ValueError('TRAIN geometry identity/base/whitening/atlas settings differ')
            else:
                bank = prepare_train_geometry(model,train,cfg,context.device,digest)
                atomic_save(bank,bank_path)
            return bank
        # Payloads are read per rank from shared storage rather than NCCL object-broadcast.
        context.main_call(prepare); context.barrier()
        bank = load_checkpoint(bank_path)
        model.set_band_statistics(bank['statistics'])
        atlas = JetAtlasRegularizer.from_payload(bank['jetatlas']).to(context.device) if bank['jetatlas'] else None
        if old:
            model.load_state_dict(old['model'])
            if atlas is not None: atlas.load_state_dict(old['jetatlas_state'])
        elif settings.get('initial_ema') or is_v6(cfg):
            if settings.get('initial_ema'):
                initialize_from_ema(model,cfg,digest)
            # Match the probe's independent marginal noise streams across ranks.
            torch.manual_seed(settings['seed']+context.rank)
        paired, features = load_extractors(project_path(cfg['perceptual']['weights_dir']),context.device)
        ema = ModelEMA(model,settings.get('ema_decay',.999),warmup=settings.get('ema_warmup',False))
        start, best, history = 0, None, []
        if old:
            ema.model.load_state_dict(old['ema_model']);ema.updates=old['ema_updates']
            start,best,history = old['epoch'],old['best'],old['history']
            best = tuple(best) if best else None

        stage_datasets = [train]
        if len(stages) == 2:
            full_planes = build_mri_split_dataset(stages[1], 'train', train.all_cases,
                                                  return_base=False, fast_trusted=True)
            if [case.id for case in full_planes.cases] != [case.id for case in train.cases]:
                raise ValueError('Stage 2 full planes require the same usable TRAIN cases as Stage 1')
            stage_datasets.append(full_planes)
        stage_batches = []
        for stage_cfg, dataset in zip(stages, stage_datasets, strict=True):
            if len(dataset) % context.world_size:
                raise ValueError('TRAIN patch budget must divide WORLD_SIZE in every stage')
            stage_batches.append(math.ceil((len(dataset)//context.world_size)/stage_cfg['train']['batch_size']))
        total_epochs = sum(stage['train']['epochs'] for stage in stages)
        total_updates = sum(stage['train']['epochs']*math.ceil(batches/stage['train'].get('accumulation_steps',1))
                            for stage,batches in zip(stages,stage_batches,strict=True))
        five_percent = math.ceil(total_updates / 20)
        checkpoint_stage = old.get('stage', 1) if old else 1
        if old:
            if type(checkpoint_stage) is not int or not 1 <= checkpoint_stage <= len(stages):
                raise ValueError('Checkpoint has an invalid training stage')
            offset = sum(stage['train']['epochs'] for stage in stages[:checkpoint_stage-1])
            end = offset + stages[checkpoint_stage-1]['train']['epochs']
            if not offset <= start <= end or start == end and old.get('next_batch',0):
                raise ValueError('Checkpoint epoch and cursor do not agree with the saved stage')
            rank_progress = old.get('rank_progress')
            if rank_progress:
                _restore_rng(rank_progress[context.rank]['rng'],context.device)

        def train_stage(stage, offset, stage_cfg, dataset, epoch_batches, stack):
            nonlocal best
            settings = stage_cfg['train']
            continuing = old is not None and checkpoint_stage == stage
            if stage == 2:
                # Start full-plane optimization at the final Stage 1 EMA. Keep
                # its statistics and router, but restart AdamW and the cosine.
                if not continuing:
                    model.load_state_dict(ema.model.state_dict())
                model.set_gradient_checkpointing(stage_cfg['model'].get('gradient_checkpointing',
                                                                         model.gradient_checkpointing))
                model.refinement_chunk = stage_cfg['model'].get('refinement_chunk',model.refinement_chunk)
                if cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(context.device)
            objective = V2Objective(model,stage_cfg,atlas,paired if stage_cfg['loss'].get('lpips',0) else None)
            sampler = EpochPatchSampler(dataset,context.world_size,context.rank,seed=settings['seed'])
            workers, batch_size = settings.get('workers',6), settings['batch_size']
            loader = DataLoader(dataset,batch_size=batch_size,sampler=sampler,num_workers=workers,
                pin_memory=True,persistent_workers=workers > 0,
                generator=torch.Generator().manual_seed(settings['seed']+context.rank),
                **({'prefetch_factor':4} if workers else {}))
            parameters = [p for p in objective.parameters() if p.requires_grad]
            optimizer = _optimizer(_optimizer_groups(parameters, settings, model), settings, context.device)
            accumulation = settings.get('accumulation_steps',1)
            scheduler = warmup_cosine(optimizer,settings,math.ceil(epoch_batches/accumulation))
            next_batch = old.get('next_batch',0) if continuing else 0
            progress = None
            if continuing:
                optimizer.load_state_dict(old['optimizer']);scheduler.load_state_dict(old['scheduler'])
                rank_progress = old.get('rank_progress')
                progress = rank_progress[context.rank] if rank_progress else None
            if not 0 <= next_batch <= epoch_batches or (next_batch != epoch_batches and next_batch % accumulation):
                raise ValueError('Checkpoint batch cursor must land on an optimizer update boundary')
            if next_batch and (progress is None or progress['batches'] != next_batch):
                raise ValueError('Incomplete rank progress for a mid-epoch checkpoint')
            _compile_backbone(model,settings,context,stack)
            wrapped = DDP(objective,device_ids=[context.local_rank] if cuda else None,
                          broadcast_buffers=False,gradient_as_bucket_view=True,
                          find_unused_parameters=objective.has_unused_parameters) if context.is_distributed else objective
            bf16 = settings.get('amp_dtype')=='bfloat16' and cuda
            if context.is_main and len(stages) > 1:
                print(json.dumps({'stage':stage,'training_patch_size':dataset.patch_size,
                                  'batch_size':batch_size,'total_updates':total_updates}),flush=True)

            def save_checkpoint(epoch, cursor, names, sums, batches, improved=False):
                local = dict(names=names, sums=None if sums is None else sums.detach().cpu(),
                             batches=batches, rng=_capture_rng(context.device))
                all_ranks = [local]
                if context.is_distributed:
                    all_ranks = [None] * context.world_size
                    torch.distributed.all_gather_object(all_ranks,local)

                def save():
                    algorithm = 'conditional_geometric_flow' if is_v6(cfg) else 'frequency_split_conditional_bridge'
                    checkpoint=dict(format_version=6,algorithm=algorithm,config=cfg,
                        epoch=epoch,next_batch=cursor,rank_progress=all_ranks,stage=stage,
                        model=model.state_dict(),ema_model=ema.model.state_dict(),ema_updates=ema.updates,
                        evaluation_weights='ema',jetatlas=bank['jetatlas'],
                        jetatlas_state=None if atlas is None else atlas.state_dict(),band_statistics=bank['statistics'],
                        optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),best=best,history=history,
                        data_identity=identity,manifest_sha256=digest,world_size=context.world_size)
                    if improved:
                        atomic_save(checkpoint,run_dir/'best.pt')
                    atomic_save(checkpoint,run_dir/'last.pt')
                context.main_call(save)

            for epoch in range(max(start,offset),offset+settings['epochs']):
                sampler.set_progress(epoch,next_batch,batch_size)
                objective.train()
                paired.eval()
                optimizer.zero_grad(set_to_none=True)
                names, sums, batches = [], None, 0
                if next_batch:
                    names, sums, batches = progress['names'],progress['sums'].to(context.device),progress['batches']
                report_start, report_batches = time.perf_counter(), 0
                for index,batch in enumerate(loader,start=next_batch):
                    if isohat:
                        objective.set_epoch(epoch + index/epoch_batches)
                    final = (index+1) % accumulation == 0 or index+1 == epoch_batches
                    sync = wrapped.no_sync() if context.is_distributed and not final else nullcontext()
                    with sync:
                        with torch.autocast(context.device.type,dtype=torch.bfloat16,enabled=bf16):
                            terms = wrapped(batch['lr'].to(context.device,non_blocking=True),
                                batch['hr'].to(context.device,non_blocking=True),batch['id'])
                            # Correct the final partial accumulation window as well.
                            window = min(accumulation,epoch_batches-(index//accumulation)*accumulation)
                            loss = terms['loss']/window
                        if not torch.isfinite(loss):
                            raise FloatingPointError('Nonfinite TRAIN loss')
                        loss.backward()
                    if final:
                        grad_norm = torch.nn.utils.clip_grad_norm_(parameters,settings['clip_grad_norm'],error_if_nonfinite=True)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        ema.update(model)
                    measured = torch.stack([value.detach().reshape(()) for value in terms.values()]).double()
                    if sums is None:
                        names, sums = list(terms), measured
                    else:
                        sums.add_(measured)
                    batches += 1
                    report_batches += 1
                    milestone = (final and ema.updates == five_percent and
                                 (is_v6(cfg) or cfg['model'].get('residual_correction', False))) if isohat else False
                    if (index==next_batch or (index+1)%settings.get('report_every_updates',32)==0 or milestone) and context.is_main:
                        loss_value = float(terms['loss'].detach())
                        report_end = time.perf_counter()
                        sample = {'epoch':epoch+1,'batch':index+1,'update':ema.updates,
                            'batches_per_epoch':epoch_batches,'total_epochs':total_epochs,
                            'stage':stage,'stage_epoch':epoch-offset+1,'total_updates':total_updates,
                            'loss':loss_value,'seconds_per_batch':(report_end-report_start)/report_batches,
                            'gpu_peak_gib':torch.cuda.max_memory_allocated(context.device)/2**30 if cuda else None,
                            'gpu_peak_reserved_gib':torch.cuda.max_memory_reserved(context.device)/2**30 if cuda else None}
                        if final:
                            sample['gradient_norm']=float(grad_norm.detach())
                        if 'jet_potential' in terms:
                            sample['jet_potential']=float(terms['jet_potential'].detach())
                        if is_v6(cfg):
                            for key in (*cfg['flow_loss'], *cfg.get('detail_loss', ()),
                                        'curvature_rms', 'velocity_rms', 'gate_mean', 'bounded_lr_mae',
                                        'bounded_lr_peak', 'transport_nmse_gain', 'midpoint_endpoint_nmse',
                                        'pyramid_gain', 'bounded_midpoint_mse', 'bounded_step_gain',
                                        'phase_prior_mse', 'phase_mse_gain', 'dc_clip_mae',
                                        'ridge_prior_mse', 'ridge_mse_gain',
                                        'tissue_prior_mse', 'tissue_mse_gain',
                                        'interior_prior_mse', 'interior_mse_gain',
                                        'innovation_prior_mse', 'innovation_mse_gain',
                                        'ordinary_prior_mse', 'ordinary_mse_gain',
                                        'dc_violation', 'start_residual_rms_ratio', 'normalized_mse',
                                        'texture_ssim', 'texture_contrast'):
                                if key in terms:
                                    sample[key] = float(terms[key].detach())
                        if 'start_residual' in terms:
                            sample['start_residual']=float(terms['start_residual'].detach())
                            sample['start_residual_rms_ratio']=float(terms['start_residual_rms_ratio'].detach())
                        if 'correction_loss' in terms:
                            for key in ('correction_loss','progress_loss','correction_rms','endpoint_nmse_reduction',
                                        'bridge_normalized_mse','bridge_raw_mse','bridge_texture_ssim',
                                        'jet_endpoint_loss','jet_final_loss','bridge_scale','atlas_scale',
                                        'bridge_detail_nmse','bridge_texture_contrast','pinned_drift',
                                        'jet_secant','jet_confidence','dc_leakage'):
                                if key in terms:
                                    sample[key] = float(terms[key].detach())
                            if milestone and not settings.get('main_only'):
                                sample['train_midpoint_probe'] = midpoint_probe(
                                    ema.model, batch['lr'][:4].to(context.device), batch['hr'][:4].to(context.device))
                        print(json.dumps(sample),flush=True)
                        report_start, report_batches = report_end, 0
                    interval = settings.get('save_every_updates',0)
                    if milestone or (final and interval and ema.updates % interval == 0):
                        save_checkpoint(epoch,index+1,names,sums,batches)
                        if milestone and context.is_main:
                            print(json.dumps({'five_percent_checkpoint':ema.updates, 'total_updates':total_updates}),flush=True)
                next_batch, progress = 0, None
                metrics, records, eligible, improved = {}, None, None, False
                one_step, one_step_records = None, None
                if _should_validate(epoch-offset,settings):
                    metrics, records = validate(ema.model,val.all_cases,cfg,context,run_dir,atlas,(paired,features))
                    if epoch == 0 and settings.get('val_first_epoch_compare_steps',False):
                        one_step,one_step_records = validate(ema.model,val.all_cases,cfg,context,run_dir,
                                                            atlas,(paired,features),steps=1)
                    eligible, score = soft_pareto(metrics,settings['baseline_psnr'],settings.get('psnr_tolerance',.5))
                    if isohat:
                        # A completed run always has a VAL-selected checkpoint.
                        # Eligible candidates take priority over the fallback.
                        score = (eligible,*score)
                    improved = (isohat or eligible) and (best is None or score>best)
                    if improved:
                        best = score
                reduced = context.sum([*sums.tolist(),batches])
                row = dict(epoch=epoch+1,stage=stage,stage_epoch=epoch-offset+1,**metrics,train={k:v/reduced[-1] for k,v in zip(names,reduced)},
                           selection_eligible=eligible,learning_rate=optimizer.param_groups[0]['lr'])
                if one_step is not None:
                    row.update(val_one_step={key:one_step[key] for key in ('psnr','ssim')},
                               val_two_minus_one={key:metrics[key]-one_step[key] for key in ('psnr','ssim')})
                history.append(row)

                def save_history():
                    atomic_save({'history':history,'selection':'SSIM soft Pareto; VAL only'},run_dir/'history.json',json_file=True)
                    if records is not None:
                        atomic_save({'metrics':metrics,'cases':records},run_dir/f'val_epoch_{epoch+1:04}.json',json_file=True)
                    if one_step is not None:
                        atomic_save({'metrics':one_step,'cases':one_step_records},
                                    run_dir/f'val_epoch_{epoch+1:04}_one_step.json',json_file=True)
                    print(json.dumps(row),flush=True)
                # Publish the epoch's VAL records before advancing the durable
                # cursor. Resuming at the boundary can then skip the old stage
                # without skipping its metrics or per-case output.
                context.main_call(save_history)
                save_checkpoint(epoch+1,0,[],None,0,improved)

        offset = 0
        for stage, (stage_cfg,dataset,epoch_batches) in enumerate(zip(stages,stage_datasets,stage_batches,strict=True),1):
            end = offset + stage_cfg['train']['epochs']
            if start < end:
                with ExitStack() as stack:
                    train_stage(stage,offset,stage_cfg,dataset,epoch_batches,stack)
            offset = end
        return history[-1]
    finally:
        if lock:lock.close()
        context.cleanup()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--case-inventory');p.add_argument('--device',default='auto')
    p.add_argument('--resume');p.add_argument('--evaluate',action='store_true')
    a=p.parse_args();run(a.config,a.case_inventory,a.device,a.resume,a.evaluate)


if __name__=='__main__':main()
