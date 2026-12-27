"""Confirm one frozen VAL-selected IsoHAT EMA on the locked MRI XY×4 TEST cohort."""
import argparse
import gzip
import json
import math
from pathlib import Path
import shutil

from vemgsbm.distributed import initialize_distributed
from vemgsbm.infer import tile_starts
from vemgsbm.mri_infer import checked_test_subset
from vemgsbm.mri_inventory import load_inventory
from vemgsbm.mri_perceptual import load_extractors
from vemgsbm.mri_v2 import is_isohat, is_v6
from vemgsbm.mri_v2_compare import verify_identity
from vemgsbm.mri_v2_train import evaluation_config, validate
from vemgsbm.runtime import atomic_save, build_models, fingerprint, load_checkpoint, project_path, setup


TEST_EXTENT = (84, 14991, 3929800704)


def _contract(data):
    # The complete inventory predates training-time caches and patch augmentation.
    storage = {'test', 'scan_cache', 'legacy_scan_cache', 'memmap_dir', 'scan_workers',
               'patch_size', 'augment'}
    return {key: value for key, value in data.items() if key not in storage}


def _extent(cases):
    return (len(cases), sum(len(c.stems) for c in cases),
            sum(len(c.stems)*math.prod(c.lr_shape)*c.scale**2 for c in cases))


def _balance_cases(cases, depth, world_size):
    """Balance full-plane Z tiling while preserving validate's rank-strided contract."""
    def tile_count(case):
        return sum(len(tile_starts(end-start,depth,max(1,depth//2))) for start,end in case.runs)

    assigned = [[] for _ in range(world_size)]
    loads = [0]*world_size
    capacity = [len(range(rank,len(cases),world_size)) for rank in range(world_size)]
    for case in sorted(cases,key=tile_count,reverse=True):
        rank = min((i for i in range(world_size) if len(assigned[i]) < capacity[i]),key=loads.__getitem__)
        assigned[rank].append(case)
        loads[rank] += tile_count(case)
    ordered = [assigned[i%world_size][i//world_size] for i in range(len(cases))]
    return ordered, loads


def locked_cases(inventory, manifest, checkpoint):
    """Verify TRAIN and VAL provenance before resolving the locked 84 TEST cases."""
    cfg = checkpoint['config']
    if is_v6(cfg):
        sampling = cfg['sampling']
        if (cfg['train'].get('main_only') is not True or cfg.get('tta_mode', 'none') != 'none'
                or sampling.get('solver', 'euler') != 'euler' or sampling.get('temperature', 0.)
                or sampling.get('inference_sigma', 0.) or cfg.get('sigma_bridge', 0.)):
            raise ValueError('V6 TEST requires a deterministic main-only checkpoint without TTA')
    if (checkpoint.get('format_version') != 6 or checkpoint.get('next_batch', 0)
            or checkpoint.get('evaluation_weights') != 'ema' or not is_isohat(cfg)
            or cfg.get('online_atlas') or cfg['sampling']['steps'] != 2
            or cfg['sampling'].get('sampler_type', 'ode') != 'ode' or 'test' in cfg['data']):
        raise ValueError('Expected an offline two-step IsoHAT EMA from a completed VAL epoch')
    with gzip.open(inventory, 'rt', encoding='utf-8') as stream:
        data = json.load(stream)['data']
    if (_contract(data) != _contract(cfg['data']) or data['scale'] != 4
            or data.get('debug_case_limit') is not None):
        raise ValueError('The TEST inventory does not share the fitted TRAIN/VAL data contract')
    cases, identity = load_inventory(inventory, data, ('val', 'test'))
    if {row['split'] for row in identity} != {'train', 'val', 'test'}:
        raise ValueError('Expected complete TRAIN/VAL/TEST inventory')
    verify_identity(checkpoint, [row for row in identity if row['split'] != 'test'])
    if len({row['id'].casefold() for row in identity}) != len(identity):
        raise ValueError('TRAIN, VAL and TEST case identities overlap')
    last = checkpoint['history'][-1]
    if (last['epoch'] != checkpoint['epoch']
            or any(not math.isfinite(last.get(key, math.nan)) for key in ('psnr', 'ssim'))
            or _extent(cases['val'])[1:] != (last.get('slice_count'), last.get('pixel_count'))):
        raise ValueError('Checkpoint selection requires a complete whole-VAL evaluation')
    selected, subset = checked_test_subset(cases['test'], .15, 20261110, manifest)
    if _extent(selected) != TEST_EXTENT:
        raise ValueError('Historical XY×4 TEST extent differs')
    return selected, subset


def run(checkpoint, inventory, manifest, output, device='auto', *, main_only=False):
    context = initialize_distributed(device)
    try:
        checkpoint, inventory, manifest, output = map(project_path, (checkpoint, inventory, manifest, output))
        frozen = output/'checkpoint.pt'

        def freeze():
            digest = fingerprint(checkpoint)
            output.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(checkpoint, frozen)
            if fingerprint(frozen) != digest:
                raise RuntimeError('Checkpoint changed during freeze')
            return digest

        digest = context.main_call(freeze, broadcast_result=True)
        ck = load_checkpoint(frozen)
        cfg = ck['config']
        v6 = is_v6(cfg)
        if v6 and not main_only:
            raise ValueError('V6 TEST requires --main-only')
        cases, subset = context.main_call(lambda: locked_cases(inventory, manifest, ck), broadcast_result=True)
        patch = evaluation_config(cfg)['data']['patch_size']
        cases, loads = _balance_cases(cases,patch[0],context.world_size)
        case_order = {name:i for i,name in enumerate(subset['case_ids'])}
        setup(cfg['train']['seed'], str(context.device), cfg['train'].get('threads', 4))
        model, _ = build_models(ck, context.device)
        extractors = load_extractors(project_path(cfg['perceptual']['weights_dir']), context.device)
        identity = dict(checkpoint_sha256=digest, source_checkpoint=str(checkpoint), epoch=ck['epoch'],
                        inventory_sha256=fingerprint(inventory), manifest_sha256=fingerprint(manifest),
                        weights='ema', world_size=context.world_size, sampling=cfg['sampling'],
                        validation_seed=cfg['train']['validation_seed'],
                        evaluation_patch_zyx=patch, z_tiles_by_rank=loads,
                        subset=subset, split='test', online_atlas=False, test_reselection=False,
                        validation={key: ck['history'][-1][key] for key in ('psnr','ssim')})
        if v6:
            identity.update(architecture=cfg['model']['architecture'], main_only=True,
                            observation_operator='native LR vs. final 4x4 XY block mean in [0,1]')
            identity['validation'].update({k:v for k,v in ck['history'][-1].items() if k.startswith('observation_')})
        results = {}
        variants = [('offline', 'none')]
        if not main_only:
            variants.append(('offline_tta_x8', 'x8'))
        for name, tta in variants:
            folder = output/name
            context.main_call(lambda: folder.mkdir())
            metrics, records = validate(model, cases, {**cfg, 'tta_mode': tta}, context, folder,
                                        extractors=extractors)
            if (len(records), metrics['slice_count'], metrics['pixel_count']) != TEST_EXTENT:
                raise RuntimeError('Incomplete historical TEST coverage')
            records.sort(key=lambda row: case_order[row['case_id']])
            results[name] = metrics
            report = dict(**identity, tta_mode=tta, metrics=metrics, cases=records)
            context.main_call(lambda: atomic_save(report, folder/'test.json', json_file=True))
            if context.is_main:
                print(json.dumps(dict(test_variant=name, checkpoint_sha256=digest, **metrics)), flush=True)
        combined = dict(**identity, results=results)
        context.main_call(lambda: atomic_save(combined, output/'test.json', json_file=True))
        return combined
    finally:
        context.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--main-only', action='store_true',
                        help='Evaluate only the offline two-step EMA from training best.pt without TTA.')
    run(**vars(parser.parse_args()))
