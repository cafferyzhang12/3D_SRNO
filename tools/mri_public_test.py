"""Evaluate the VAL-selected V6 EMA once on the full locked IXI T2 or fastMRI knee TEST."""
import argparse
import gzip
import json
import math
from pathlib import Path

from vemgsbm.distributed import initialize_distributed
from vemgsbm.mri_data import data_fingerprint, index_cases, validate_case_splits
from vemgsbm.mri_inventory import load_inventory
from vemgsbm.mri_perceptual import load_extractors
from vemgsbm.mri_v2 import is_v6, soft_pareto
from vemgsbm.mri_v2_compare import verify_identity
from vemgsbm.mri_v2_train import evaluation_config, validate
from vemgsbm.runtime import atomic_save, build_models, fingerprint, load_checkpoint, project_path, setup


def _contract(data):
    storage = {'test', 'scan_cache', 'legacy_scan_cache', 'memmap_dir', 'scan_workers', 'patch_size', 'augment'}
    return {key: value for key, value in data.items() if key not in storage}


def _extent(cases):
    return (sum(len(c.stems) for c in cases),
            sum(len(c.stems) * math.prod(c.lr_shape) * c.scale**2 for c in cases))


def _check_best(checkpoint, val):
    history = checkpoint.get('history')
    if (not history or history[-1]['epoch'] != checkpoint['epoch']
            or any(key not in history[-1] for key in ('psnr', 'ssim', 'lpips', 'fid'))
            or _extent(val) != (history[-1].get('slice_count'), history[-1].get('pixel_count'))):
        raise ValueError('Expected a completed whole-VAL evaluation at the checkpoint epoch')
    train = checkpoint['config']['train']

    def score(row):
        eligible, values = soft_pareto(row, train['baseline_psnr'], train.get('psnr_tolerance', .5))
        return (eligible, *values)

    current = score(history[-1])
    if (tuple(checkpoint.get('best') or ()) != current
            or any(score(row) >= current for row in history[:-1] if 'psnr' in row)):
        raise ValueError('Checkpoint is not the best VAL-selected EMA')


def locked_cases(inventory, checkpoint):
    """Check the frozen training identity and the separately pinned TEST files before inference."""
    cfg = checkpoint['config']
    sampling = cfg['sampling']
    benchmark = cfg.get('benchmark', {})
    if benchmark.get('name') not in {'ixi_t2', 'fastmri_knee'}:
        raise ValueError('Expected an IXI T2 or fastMRI knee public benchmark')
    if (checkpoint.get('format_version') != 6 or checkpoint.get('next_batch', 0)
            or checkpoint.get('evaluation_weights') != 'ema' or not is_v6(cfg)
            or cfg['train'].get('main_only') is not True or cfg.get('online_atlas')
            or cfg['train'].get('selection_metric', 'ssim_soft_pareto') != 'ssim_soft_pareto'
            or cfg.get('tta_mode', 'none') != 'none' or sampling.get('steps') != 2
            or sampling.get('solver') != 'euler' or sampling.get('sampler_type', 'ode') != 'ode'
            or sampling.get('readout', 'endpoint') != 'endpoint' or sampling.get('temperature')
            or sampling.get('sigma') or sampling.get('inference_sigma') or cfg.get('sigma_bridge')
            or cfg.get('sigma_0') or 'test' in cfg['data']):
        raise ValueError('Expected a deterministic main-only, offline two-step V6 EMA trained on TRAIN/VAL')
    if fingerprint(inventory) != benchmark.get('inventory_sha256'):
        raise ValueError('Full inventory differs from the benchmark locked before training')
    with gzip.open(inventory, 'rt', encoding='utf-8') as stream:
        data = json.load(stream)['data']
    if (_contract(data) != _contract(cfg['data']) or data.get('kind') != 'paired_mri_png'
            or data.get('degradation') != 'paired_xy' or data.get('scale') != 4
            or data.get('debug_case_limit') is not None):
        raise ValueError('The public TEST inventory differs from the fitted TRAIN/VAL data contract')
    cases, identity = load_inventory(inventory, data, ('train', 'val', 'test'))
    if any(not split for split in cases.values()) or {row['split'] for row in identity} != set(cases):
        raise ValueError('Expected complete, nonempty TRAIN/VAL/TEST splits')
    validate_case_splits(cases)
    verify_identity(checkpoint, [row for row in identity if row['split'] != 'test'])
    fitted = checkpoint.get('band_statistics', {}).get('identity', {})
    if fitted.get('split') != 'train' or fitted.get('manifest') != checkpoint['manifest_sha256']:
        raise ValueError('V6 geometry must be fitted on the matching TRAIN split')
    operator, side = cfg['model'].get('observation_model'), cfg['model'].get('observation_size')
    patch = evaluation_config(cfg)['data']['patch_size']
    if (operator not in {'bicubic4', 'fourier4'} or fitted.get('observation') != operator
            or fitted.get('observation_size') != side or tuple(patch[1:]) != (side, side)
            or any(case.scale != 4 or case.bits != 16 or case.lr_shape != (side // 4, side // 4)
                   for split in cases.values() for case in split)):
        raise ValueError('Public TEST requires the fitted full-plane XY x4 observation operator')
    _check_best(checkpoint, cases['val'])

    # The inventory pins the cohort. A fresh header/stat scan also detects changes
    # to the prepared PNG files after indexing, including missing or extra cases.
    roots = data['test']
    options = {key: data[key] for key in ('normalization_scale', 'normalization_offset',
                                          'channel_policy', 'scan_workers') if key in data}
    scanned = index_cases(project_path(roots['root_lq']), project_path(roots['root_hq']), 4, **options)
    if data_fingerprint(scanned) != data_fingerprint(cases['test']):
        raise ValueError('TEST case IDs or file fingerprints changed after indexing')
    return scanned


def _summarize(metrics, records, cases):
    """Give each case one vote for macro scores, each slice one for the slice means."""
    if ((metrics['slice_count'], metrics['pixel_count']) != _extent(cases)
            or sorted(row['case_id'] for row in records) != sorted(c.id for c in cases)):
        raise RuntimeError('Incomplete or duplicated public TEST coverage')
    order = {case.id: index for index, case in enumerate(cases)}
    records.sort(key=lambda row: order[row['case_id']])
    for row, case in zip(records, cases, strict=True):
        if ((row['slice_count'], row['pixel_count']) != _extent([case])
                or row['evaluated_slices'] != row['ssim_slice_count'] or row['ssim_slice_count'] != len(case.stems)):
            raise RuntimeError(f'Incomplete public TEST slices for {case.id}')
    return dict(metrics, case_count=len(records),
                case_macro_psnr=math.fsum(-10*math.log10(max(r['all_mse'], 1.e-30)) for r in records) / len(records),
                case_macro_ssim=math.fsum(r['mean_slice_ssim'] for r in records) / len(records),
                mean_slice_psnr=math.fsum(r['mean_slice_psnr'] * r['slice_count'] for r in records)
                                / metrics['slice_count'],
                mean_slice_ssim=metrics['ssim'],
                perfect_slice_count=sum(r['perfect_slice_count'] for r in records))


def save_central_slice(directory, case, volume):
    """Archive one fixed index per subject after scoring, without an extra forward pass."""
    import numpy as np
    from vemgsbm.mri_data import read_plane

    directory.mkdir(exist_ok=True, parents=True)
    index = len(case.lq)//2
    def load(path):
        return read_plane(path, case.normalization_scale, case.normalization_offset,
                          channel_policy=case.channel_policy, expected_bits=case.bits)
    hr = load(case.hq[index])
    sr = np.array(volume[index], copy=True)
    np.savez_compressed(directory/(case.id+'.npz'), z=index, lr=load(case.lq[index]),
                        sr=sr, hr=hr, error=sr-hr)


def run(checkpoint, inventory, output, device='cuda'):
    context = initialize_distributed(device)
    try:
        source, inventory, output = map(project_path, (checkpoint, inventory, output))
        if source.name != 'best.pt':
            raise ValueError('Public TEST requires best.pt from training')
        digest = context.main_call(lambda: fingerprint(source), broadcast_result=True)
        error = None
        try:
            ck = load_checkpoint(source)
        except Exception as exc:
            error = f'Loading best.pt: {type(exc).__name__}: {exc}'
        context.check_errors(error)

        def freeze():
            # All ranks have loaded the EMA into RAM. Keep only one large checkpoint on disk.
            if fingerprint(source) != digest:
                raise RuntimeError('Checkpoint changed while loading the frozen EMA')
            if output.exists():
                raise FileExistsError(f'TEST output already exists: {output}')
            return locked_cases(inventory, ck)

        cases = context.main_call(freeze, broadcast_result=True)
        cfg = ck['config']
        last = ck['history'][-1]
        validation = {k: last[k] for k in ('psnr', 'ssim', 'lpips', 'fid', 'slice_count', 'pixel_count')}
        validation.update({k: v for k, v in last.items() if k.startswith('observation_')})
        identity = dict(benchmark=cfg['benchmark']['name'], checkpoint_sha256=digest,
                        inventory_sha256=cfg['benchmark']['inventory_sha256'],
                        development_manifest_sha256=ck['manifest_sha256'], test_fingerprint=data_fingerprint(cases),
                        epoch=ck['epoch'], validation=validation, selection='ssim_soft_pareto',
                        architecture=cfg['model']['architecture'], weights='ema', main_only=True, online_atlas=False,
                        tta_mode='none', sampling=cfg['sampling'], validation_seed=cfg['train']['validation_seed'],
                        evaluation_patch_zyx=evaluation_config(cfg)['data']['patch_size'], world_size=context.world_size,
                        split='test', test_fraction=1., test_reselection=False, case_ids=[case.id for case in cases],
                        observation_operator=cfg['model']['observation_model'],
                        observation_size=cfg['model']['observation_size'],
                        psnr_mse_floor=1.e-30)
        try:
            setup(cfg['train']['seed'], str(context.device), cfg['train'].get('threads', 4))
            model, _ = build_models(ck, context.device)
            del ck
            extractors = load_extractors(project_path(cfg['perceptual']['weights_dir']), context.device)
        except Exception as exc:
            error = f'Model setup: {type(exc).__name__}: {exc}'
        context.check_errors(error)
        context.main_call(lambda: output.mkdir(parents=True, exist_ok=False))
        # validate distributes complete cases by rank stride, with no padding or repeated examples.
        ordered = sorted(cases, key=lambda c: len(c.stems), reverse=True)
        observer = None
        if cfg['model'].get('detail_transport'):
            from functools import partial
            observer = partial(save_central_slice, output/'central_slices')
            identity.update(detail_transport=True, bounded_iterations=model.observation.iterations,
                            central_slices='Each case at retained index floor(depth/2), zero based')
            if cfg['model'].get('phase_transport'):
                identity.update(phase_transport=True, pyramid_transport=True,
                                projection='guarded', phase_readout='overlapping_haar_null_update')
            if cfg['model'].get('ridge_transport'):
                identity.update(ridge_transport=True, ridge_readout='chart_hr_jet_null_update')
            if cfg['model'].get('weave_transport'):
                identity.update(weave_transport=True, ridge_readout='packed_confidence_jet',
                                tissue_readout='same_plane_opposite_lattice')
            if cfg['model'].get('loom_arm'):
                from vemgsbm.loom_transport import texture_stats
                def observer(case, volume):
                    save_central_slice(output/'central_slices', case, volume)
                    return texture_stats(case, volume, model.scale)
                identity.update(loom_arm=model.loom_arm, chart_mode=model.chart.mode,
                                fm_weight=cfg['flow_loss']['flow_matching'],
                                innovation='signed_xy_depth_consensus')
        metrics, records = validate(model, ordered, cfg, context, output, extractors=extractors,
                                    slice_psnr=True, on_scored_case=observer)
        report = dict(**identity, metrics=_summarize(metrics, records, cases), cases=records)
        context.main_call(lambda: atomic_save(report, output / 'test.json', json_file=True))
        if context.is_main:
            print(json.dumps(dict(benchmark=identity['benchmark'], **report['metrics'])), flush=True)
        return report
    finally:
        context.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--inventory', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    run(**vars(parser.parse_args()))
