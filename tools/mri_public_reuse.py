"""Prepare a fresh IXI T2 x4 run from the frozen public V6 data artifacts."""
import argparse
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re

import yaml

from vemgsbm.datasets import index_mri_data
from vemgsbm.mri_v2 import validate_config

if __package__:
    from .mri_pack_memmap import verify_memmap
else:
    from mri_pack_memmap import verify_memmap


LOSS_KEYS = {'texture_contrast', 'texture_ssim', 'normalized_mse', 'grad_l1'}
RECIPE_KEYS = {
    'model': {'detail_transport'},
    'geometry': {'edge_fraction'},
    'detail_loss': {'edge_nmse', 'edge_gradient', 'correction', 'range_penalty'},
    'flow_loss': {'flow_matching', 'uncertainty_loss', 'hf_nmse', 'coarse_nmse',
                  'mean_nmse', 'midpoint_nmse'},
    'loss': LOSS_KEYS,
    'train': {'stage2': {'loss': LOSS_KEYS}},
}
PYRAMID_RECIPE_KEYS = {
    **RECIPE_KEYS,
    'model': RECIPE_KEYS['model'] | {'pyramid_transport', 'flow_width'},
    'geometry': RECIPE_KEYS['geometry'] | {'slabs_per_case'},
    'detail_loss': RECIPE_KEYS['detail_loss'] | {'tissue_nmse', 'z_nmse'},
    'train': {
        'epochs': None, 'schedule_epochs': None, 'learning_rate': None,
        'flow_lr_multiplier': None, 'ema_decay': None,
        'stage2': {'epochs': None, 'learning_rate': None, 'loss': LOSS_KEYS},
    },
}
PHASE_LOSSES = {'fine_nmse', 'phase_gradient', 'texture_energy', 'dc_excess'}
PHASE_RECIPE_KEYS = {
    **PYRAMID_RECIPE_KEYS,
    'model': PYRAMID_RECIPE_KEYS['model'] | {'phase_transport'},
    'detail_loss': PYRAMID_RECIPE_KEYS['detail_loss'] | PHASE_LOSSES,
}
RIDGE_LOSSES = {'ridge_vector', 'ridge_alignment', 'ridge_detail'}
RIDGE_RECIPE_KEYS = {
    **PHASE_RECIPE_KEYS,
    # The three earlier transport switches must come from the comparison run.
    'model': {'ridge_transport', 'flow_width'},
    'detail_loss': PHASE_RECIPE_KEYS['detail_loss'] | RIDGE_LOSSES,
}
WEAVE_LOSSES = {'interior_detail', 'region_balance'}
WEAVE_RECIPE_KEYS = {
    **RIDGE_RECIPE_KEYS,
    'model': {'weave_transport'},
    'detail_loss': RIDGE_RECIPE_KEYS['detail_loss'] | WEAVE_LOSSES,
}
LOOM_LOSSES = {'polarity', 'magnitude', 'pyramid_excess'}
LOOM_RECIPE_KEYS = {'detail_loss': WEAVE_RECIPE_KEYS['detail_loss'] | LOOM_LOSSES,
                    'train': {'flow_lr_multiplier': None,
                              'stage2': {'learning_rate': None, 'loss': LOSS_KEYS}}}
PROFILES = {'detail': RECIPE_KEYS, 'pyramid': PYRAMID_RECIPE_KEYS,
            'loom': LOOM_RECIPE_KEYS,
            'phase': PHASE_RECIPE_KEYS, 'ridge': RIDGE_RECIPE_KEYS, 'weave': WEAVE_RECIPE_KEYS}
POSITIVE_KEYS = PHASE_LOSSES | RIDGE_LOSSES | WEAVE_LOSSES | LOOM_LOSSES | {
    'learning_rate', 'flow_lr_multiplier', 'tissue_nmse', 'z_nmse'}
DEV = ('train', 'val')
SPLITS = (*DEV, 'test')


def _merge_recipe(cfg, changes, allowed, prefix=''):
    """Merge individual numeric leaves. Never replace an entire config section."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError(f'Expected a nonempty recipe mapping at {prefix or "root"}')
    for key, value in changes.items():
        path = prefix + str(key)
        if key not in allowed:
            raise ValueError(f'Forbidden recipe key: {path}')
        if isinstance(allowed, dict) and allowed[key] is not None:
            _merge_recipe(cfg.setdefault(key, {}), value, allowed[key], path + '.')
        elif key in {'detail_transport', 'pyramid_transport', 'phase_transport', 'ridge_transport',
                     'weave_transport'}:
            if value is not True:
                raise ValueError(f'{path} must be true')
            cfg[key] = True
        else:
            if (type(value) not in (float, int) or not math.isfinite(value) or value < 0
                    or key == 'edge_fraction' and value > 1
                    or key in {'epochs', 'schedule_epochs', 'flow_width', 'slabs_per_case'}
                    and (type(value) is not int or value < 1)
                    or key in POSITIVE_KEYS and value == 0
                    or key == 'ema_decay' and value >= 1):
                raise ValueError(f'Invalid recipe value for {path}')
            cfg[key] = value


def apply_recipe(cfg, changes, *, profile=None, arm=None):
    """Permit only overrides belonging to the most specific enabled profile."""
    if profile == 'loom':
        from vemgsbm.mri_v6 import LOOM_ARMS
        parent = cfg.get('model', {})
        if (arm not in LOOM_ARMS or 'loom_arm' in parent or not all(
                parent.get(k+'_transport') is True for k in ('detail','pyramid','phase','ridge','weave'))):
            raise ValueError('Loom requires an explicit arm and a completed Weave parent')
        candidate = copy.deepcopy(cfg)
        _merge_recipe(candidate, changes, LOOM_RECIPE_KEYS)
        if not LOOM_LOSSES <= changes.get('detail_loss', {}).keys():
            raise ValueError('Loom requires all innovation weights')
        candidate['model']['loom_arm'] = arm
        if arm in ('D', 'E'):
            candidate['flow_loss']['flow_matching'] = 0.
        cfg.update(candidate)
        return
    if arm is not None:
        raise ValueError('Only Loom supports ablation arms')
    model = changes.get('model') if isinstance(changes, dict) else None
    weave = isinstance(model, dict) and model.get('weave_transport') is True
    ridge = isinstance(model, dict) and model.get('ridge_transport') is True
    phase = isinstance(model, dict) and model.get('phase_transport') is True
    pyramid = isinstance(model, dict) and model.get('pyramid_transport') is True
    requested = next((name for name, enabled in (('weave', weave), ('ridge', ridge), ('phase', phase),
                                                 ('pyramid', pyramid)) if enabled), 'detail')
    inherited = cfg.get('model', {})
    if (profile is not None and profile != requested
            or inherited.get('weave_transport')
            or inherited.get('ridge_transport') and not (ridge or weave)
            or inherited.get('phase_transport') and not (phase or ridge or weave)
            or inherited.get('pyramid_transport') and requested == 'detail'):
        raise ValueError('Recipe does not match the requested public profile')
    phase_switches = ('detail_transport', 'pyramid_transport', 'phase_transport')
    if weave and not all(inherited.get(key) is True for key in (*phase_switches, 'ridge_transport')):
        raise ValueError('Expected a completed IXI ridge transport run as the comparison')
    if weave and not WEAVE_LOSSES <= changes.get('detail_loss', {}).keys():
        raise ValueError('Weave transport requires both regional losses')
    if ridge and (inherited.get('ridge_transport', False) is not False
                  or not all(inherited.get(key) is True for key in phase_switches)):
        raise ValueError('Expected a completed IXI phase transport run as the comparison')
    # A rejected override must not leave partially enabled transport heads.
    candidate = copy.deepcopy(cfg)
    _merge_recipe(candidate, changes, PROFILES[requested])
    if ridge and not RIDGE_LOSSES <= changes.get('detail_loss', {}).keys():
        raise ValueError('Ridge transport requires all three ridge loss weights')
    if phase and candidate['model'].get('pyramid_transport') is not True:
        raise ValueError('Phase transport requires pyramid transport')
    if phase and not PHASE_LOSSES <= changes.get('detail_loss', {}).keys():
        raise ValueError('Phase transport requires all four phase loss weights')
    if (pyramid or phase) and candidate['model'].get('detail_transport') is not True:
        raise ValueError('Pyramid transport requires detail transport')
    cfg.update(candidate)


def check_protocol(cfg, protocol, cohorts, compressed):
    """Verify the operator and subject assignment using metadata only."""
    data, model, train = cfg['data'], cfg['model'], cfg['train']
    benchmark = dict(name='ixi_t2', protocol_version=1, split_seed=train['seed'],
                     inventory_sha256=hashlib.sha256(compressed).hexdigest())
    if cfg['benchmark'] != benchmark or any(protocol.get(k) != v for k, v in benchmark.items()):
        raise ValueError('Benchmark, protocol or full inventory SHA-256 mismatch')
    if (protocol['observation'] != 'bicubic4' or protocol['hr_width'] != 256
            or protocol['lr_width'] != 64 or protocol['normalization'] != 'retained volume min-max'
            or protocol['preprocessing'] != ['N4ITK', 'SynthStrip v1', 'central 100 axial slices']
            or not all(re.fullmatch('[0-9a-f]{64}', protocol.get(key) or '')
                       for key in ('source_sha256', 'synthstrip_sha256'))
            or model['architecture'] != 'GeometricFlowSR25D' or model['observation_model'] != 'bicubic4'
            or model['observation_size'] != 256 or not train.get('require_full_plane')
            or cfg['evaluation']['patch_size'] != [5, 256, 256]
            or train['stage2']['patch_size'] != [5, 256, 256]):
        raise ValueError('Expected the full-plane IXI T2 x4 V6 protocol')
    full = json.loads(gzip.decompress(compressed))
    if (full['version'] != 1 or 'test' not in full['data']
            or data != {k: v for k, v in full['data'].items() if k != 'test'}
            or data['kind'] != 'paired_mri_png' or data['patch_size'] != [7, 256, 256]
            or data['normalization_scale'] != 65535 or data['normalization_offset'] != 0
            or data.get('debug_case_limit') is not None or data['augment'] is not True
            or any(set(groups) != set(SPLITS) for groups in (cohorts, full['splits'], protocol['splits']))):
        raise ValueError('Full inventory and development data contract differ')
    root = Path(os.environ['MRI_DATA_ROOT']).resolve(strict=True)
    seen = set()
    for split in SPLITS:
        if full['data'][split] != {f'root_{kind}': str(root/split/kind) for kind in ('lq', 'hq')}:
            raise ValueError(f'{split} roots differ from MRI_DATA_ROOT')
        rows, assignment = full['splits'][split], cohorts[split]
        ids = {row['id'] for row in rows}
        summary = protocol['splits'][split]
        if (not ids or seen & ids or len(ids) != len(rows) or len(ids) != len(assignment)
                or ids != {row['id'] for row in assignment}
                or any(row['id'] != row['subject_id'] or row['subject_source'] != 'ixi_id'
                       or row['shape'] != [100, 256, 256] for row in assignment)
                or any(row['bits'] != 16 or row['scale'] != 4 or row['lr_shape'] != [64, 64]
                       or len(row['lq']) != 100 or len(row['hq']) != 100 for row in rows)
                or summary['cases'] != len(ids) or summary['subjects_or_scan_groups'] != len(ids)
                or summary['slices'] != 100 * len(ids)):
            raise ValueError(f'Inconsistent or overlapping {split} cohort')
        seen.update(ids)
    return {key: full['splits'][key] for key in DEV}


def reuse(previous, run, scratch, recipe, profile=None, arm=None):
    previous, run, scratch = previous.resolve(strict=True), run.resolve(), scratch.resolve()
    geometry = scratch/'train_geometry.pt'
    if len({previous, run, scratch}) != 3:
        raise ValueError('Expected separate previous, run and scratch directories')
    names = ('full_inventory.json.gz', 'protocol.json', 'cohorts.json')
    for path in (geometry, scratch/'public.yaml', scratch/'dev.json.gz', run/'formal.yaml',
                 run/'last.pt', run/'best.pt', *(run/name for name in names)):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Refusing to overwrite or resume an existing run: {path}')

    formal = (previous/'formal.yaml').read_bytes()
    selected = previous/'selected.json'
    if (selected.exists()
            and json.loads(selected.read_bytes()).get('formal_sha256') != hashlib.sha256(formal).hexdigest()):
        raise ValueError('Previous formal.yaml SHA-256 mismatch')
    cfg = yaml.safe_load(formal)
    artifacts = {name: (previous/name).read_bytes() for name in names}
    splits = check_protocol(cfg, json.loads(artifacts['protocol.json']), json.loads(artifacts['cohorts.json']),
                            artifacts['full_inventory.json.gz'])

    train = cfg['train']
    for key in ('initial_ema', 'initial_sha256'):
        train.pop(key, None)
    train['geometry_cache'] = str(geometry)
    cfg['run_dir'] = str(run)
    model = cfg['model']
    previous_detail = model.get('detail_transport') is True
    previous_pyramid = model.get('pyramid_transport') is True and not model.get('phase_transport')
    apply_recipe(cfg, yaml.safe_load(recipe.read_bytes()), profile=profile, arm=arm)
    model, train = cfg['model'], cfg['train']
    if model.get('pyramid_transport'):
        if model.get('phase_transport') and not model.get('ridge_transport') and not previous_pyramid:
            raise ValueError('Expected a completed IXI pyramid transport run as the comparison')
        if not previous_detail:
            raise ValueError('Expected a completed IXI detail transport run as the comparison')
        # Confirm availability only. TEST values must never affect training.
        for name in ('history.json', 'test/test.json'):
            path = previous/name
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f'Missing previous report: {name}')
    validate_config(cfg)

    # Recheck PNG headers and file fingerprints on TRAIN/VAL only. Verify the
    # original packed layout and a deterministic sample without repacking.
    data = cfg['data']
    if os.environ.get('MRI_V3_PROJECT_ROOT'):
        owner = Path(os.environ['MRI_DATA_ROOT']).name
        expected = Path(os.environ['MRI_V3_PROJECT_ROOT'])/'tmp'/owner/'train_cache'
        if Path(data['memmap_dir']) != expected:
            raise ValueError('Original TRAIN cache path differs from project data owner')
    cases = index_mri_data(data)
    for key, rows in splits.items():
        if [(c.id, c.fingerprint) for c in cases[key]] != [(r['id'], r['fingerprint']) for r in rows]:
            raise ValueError(f'{key} PNG identity differs from the frozen inventory')
    receipt = verify_memmap(cases['train'], Path(data['memmap_dir']), sample_count=128)
    if receipt['manifest_sha256'] != train['memmap_manifest_sha256']:
        raise ValueError('TRAIN memmap manifest SHA-256 mismatch')

    run.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    # Copy the locked gzip bytes verbatim. Recompressing would change the digest.
    for name, blob in artifacts.items():
        with (run/name).open('xb') as stream:
            stream.write(blob)
    with gzip.open(scratch/'dev.json.gz', 'xt', encoding='utf-8', compresslevel=3) as stream:
        json.dump(dict(version=1, data=data, splits=splits), stream, allow_nan=False, separators=(',', ':'))
    with (scratch/'public.yaml').open('x', encoding='utf-8') as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False)
    print(json.dumps(dict(inventory_sha256=cfg['benchmark']['inventory_sha256'], train_cache=receipt)), flush=True)
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('previous', 'run', 'scratch', 'recipe'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--profile', choices=tuple(PROFILES))
    parser.add_argument('--arm', choices=tuple('ABCDE'))
    reuse(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
