"""Build separate full-field public x4 protocols inside a Slurm allocation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

from vemgsbm.datasets import index_mri_data
from vemgsbm.mri_inventory import _case_record
from vemgsbm.mri_v2 import validate_config
from vemgsbm.public_observation import PlaneObservation
from vemgsbm.public_volumes import discover_volumes, load_volume
from vemgsbm.runtime import fingerprint

if __package__:
    from .mri_pack_memmap import pack_train_memmap
else:
    from mri_pack_memmap import pack_train_memmap


PROTOCOLS = {'ixi_t2': ('bicubic4', 256, 32), 'fastmri_knee': ('fourier4', 320, 24)}


def experiment(name, base, pairs, scratch, run, workers):
    cfg = yaml.safe_load(base.read_text(encoding='utf-8'))
    op, size, batch = PROTOCOLS[name]
    # Fourier decimation samples at index zero. Flipping a decimated image
    # moves the sampling phase, so paired XY augmentation is disabled there.
    cfg['data'] = dict(kind='paired_mri_png', degradation='paired_xy', scale=4,
                       patch_size=[7, size, size], augment=name == 'ixi_t2',
                       memmap_dir=str(scratch/'train_cache'), channel_policy='identical_rgb_to_gray',
                       scan_workers=workers, normalization_scale=65535, normalization_offset=0)
    for split in ('train', 'val', 'test'):
        cfg['data'][split] = {f'root_{k}': str(pairs / split / k) for k in ('lq', 'hq')}
    cfg['model'].update(observation_model=op, observation_size=size)
    cfg['evaluation']['patch_size'] = [5, size, size]
    tr = cfg['train']
    for key in ('initial_ema', 'initial_sha256', 'memmap_manifest_sha256'):
        tr.pop(key, None)
    tr.update(baseline_psnr=0., learning_rate=1.5e-4, flow_lr_multiplier=1.,
              samples_per_epoch=73728, batch_size=batch, val_every_epochs=4,
              require_full_plane=True, report_every_updates=32)
    tr['stage2'].update(patch_size=[5, size, size], batch_size=batch,
                        learning_rate=3.e-5, gradient_checkpointing=3,
                        refinement_chunk=8, samples_per_epoch=36864)
    cfg['benchmark'] = dict(name=name, protocol_version=1, split_seed=tr['seed'])
    cfg['run_dir'] = str(run)
    return cfg


def paired_volumes(volume, observation):
    """Simulate from the quantized HR target, rounding LR only at the end."""
    high = np.rint(volume * 65535).astype(np.uint16)
    raw = observation.linear(torch.from_numpy(high.astype(np.float32)) / 65535.)
    clipped = int(((raw < 0) | (raw > 1)).sum())
    low = (raw.clamp(0, 1)*65535).round().numpy().astype(np.uint16)
    return high, low, clipped


def write_case(name, record, out, observation, preprocessor):
    volume = load_volume(name, record, preprocessor=preprocessor)
    high, low, clipped = paired_volumes(volume, observation)
    for kind, stack in (('hq', high), ('lq', low)):
        folder = out/kind/record['id']
        folder.mkdir(parents=True, exist_ok=False)
        for index, plane in enumerate(stack):
            Image.fromarray(plane).save(folder/f'{index:04d}.png', compress_level=1)
    return clipped, low.size, float(np.count_nonzero(high)/high.size)


def save_inventory(path, data, cases):
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=3) as f:
        json.dump(dict(version=1, data=data, splits={
            k: [_case_record(case) for case in group] for k, group in cases.items() if k in data
        }), f, allow_nan=False, separators=(',', ':'))


def prepare(name, raw, pairs, scratch, run, base, workers=8, sha256=None, strip_weights=None):
    if pairs.exists():
        raise FileExistsError(f'Refusing to mix prepared cohorts at {pairs}')
    torch.set_num_threads(1)
    preprocessor = None
    if name == 'ixi_t2':
        archive = raw/'IXI-T2.tar' if raw.is_dir() else raw
        if sha256 is not None and fingerprint(archive) != sha256:
            raise ValueError('Transferred IXI archive differs from local download')
        if strip_weights is None:
            raise ValueError('The IXI T2 protocol requires SynthStrip v1')
        from vemgsbm.public_strip import BrainPreprocessor
        devices = [f'cuda:{i}' for i in range(torch.cuda.device_count())] or ['cpu']
        preprocessor = BrainPreprocessor(strip_weights, devices)
    cfg = experiment(name, base, pairs, scratch, run, workers)
    bench = cfg['benchmark']
    exclusions = []
    splits = discover_volumes(name, raw, bench['split_seed'], exclusions=exclusions)
    if any(min(v['shape'][0] for v in group) < (7 if split == 'train' else 5)
           for split, group in splits.items()):
        raise ValueError('Public volumes must cover the full evaluation/training depth')
    if name == 'fastmri_knee' and any(v['key'] != 'reconstruction_esc'
                                      for g in splits.values() for v in g):
        raise ValueError('Use singlecoil_train and singlecoil_val for the knee benchmark')
    op, size, _ = PROTOCOLS[name]
    observation = PlaneObservation(op, size)
    summary = dict(name=name, protocol_version=1, split_seed=bench['split_seed'],
                   source_sha256=sha256, observation=op, hr_width=size, lr_width=size//4,
                   normalization='retained volume min-max', exclusions=exclusions, splits={})
    if name == 'ixi_t2':
        summary.update(preprocessing=['N4ITK', 'SynthStrip v1', 'central 100 axial slices'],
                       synthstrip_sha256=fingerprint(strip_weights))
    for split, group in splits.items():
        counts = summary['splits'][split] = dict(cases=len(group), slices=sum(r['shape'][0] for r in group),
            subjects_or_scan_groups=len({r['subject_id'] for r in group}),
            subject_sources=dict(Counter(r['subject_source'] for r in group)))
        print(json.dumps({split: counts}), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, group in splits.items():
            destination = pairs/split
            finished = pool.map(lambda r: write_case(name, r, destination, observation, preprocessor), group)
            clipped = pixels = 0
            fractions = []
            for n, (count, total, fraction) in enumerate(finished, 1):
                clipped += count
                pixels += total
                fractions.append(fraction)
                if n == 1 or n % 50 == 0 or n == len(group):
                    print(f'{split} prepared {n}/{len(group)}', flush=True)
            summary['splits'][split]['lr_clipped_fraction'] = clipped/pixels
            summary['splits'][split]['nonzero_fraction_min_median_max'] = [
                min(fractions), float(np.median(fractions)), max(fractions)]
    data = cfg['data']
    cases = index_mri_data(data)
    for split, values in cases.items():
        if {c.id: len(c.lq) for c in values} != {r['id']: r['shape'][0] for r in splits[split]}:
            raise ValueError('Published cases differ from the raw split')
    receipt = pack_train_memmap(cases['train'], data['memmap_dir'], workers=workers, verify_slices=128)
    cfg['train']['memmap_manifest_sha256'] = receipt['manifest_sha256']
    print(json.dumps(receipt), flush=True)
    full = run/'full_inventory.json.gz'
    save_inventory(full, data, cases)
    bench['inventory_sha256'] = fingerprint(full)
    del data['test']
    save_inventory(scratch/'dev.json.gz', data, cases)
    validate_config(cfg)
    summary['inventory_sha256'] = bench['inventory_sha256']
    (run/'protocol.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    # Preserve the split assignment without exporting raw paths or subject identifiers.
    assignment = {k: [{field: r[field] for field in ('id', 'subject_id', 'shape', 'subject_source')}
                      for r in group] for k, group in splits.items()}
    (run/'cohorts.json').write_text(json.dumps(assignment, indent=2), encoding='utf-8')
    (scratch/'public.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    return cfg


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', choices=PROTOCOLS, required=True)
    for key in ('raw', 'pairs', 'scratch', 'run', 'base'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--sha256')
    parser.add_argument('--strip-weights', type=Path)
    prepare(**vars(parser.parse_args()))
