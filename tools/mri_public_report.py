"""Compare two completed IXI T2 TEST reports without loading weights or images."""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


SEED = 42
COUNTS = ('slice_count', 'pixel_count', 'foreground_voxels', 'edge_voxels', 'haar_band_count')
COHORT_ONLY = ('fid', 'textured_region_ssim', 'local_variance_ratio')
MAXIMA = ('observation_max_abs_error', 'observation_max_excess')
# HaarXY uses a Kronecker product. Axis indices 0, 1 and 2–3 are DC, coarse and fine.
HAAR_GROUPS = dict(coarse=[1, 4, 5], fine=[2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                   diagonal=[10, 11, 14, 15])


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _load(root):
    protocol = _read(root/'protocol.json')
    history = _read(root/'history.json')
    test = _read(root/'test'/'test.json')
    metrics = test['metrics']
    if (protocol['name'] != 'ixi_t2' or test['benchmark'] != protocol['name']
            or not protocol['inventory_sha256'] or test['inventory_sha256'] != protocol['inventory_sha256']
            or test['observation_operator'] != protocol['observation'] or test['observation_size'] != protocol['hr_width']
            or test['split'] != 'test' or test['test_fraction'] != 1 or test['test_reselection'] is not False
            or test['weights'] != 'ema' or not test['checkpoint_sha256'] or not test['main_only']
            or test['online_atlas'] or test['tta_mode'] != 'none' or test['psnr_mse_floor'] != 1e-30
            or test['selection'] != 'ssim_soft_pareto' or history['selection'] != 'SSIM soft Pareto; VAL only'):
        raise ValueError(f'{root.name}: expected a locked full IXI T2 TEST of the VAL-selected EMA')

    # Match the already evaluated epoch even if training continued after it.
    epochs = history['history']
    val = test['validation']
    if ([e['epoch'] for e in epochs] != list(range(1, len(epochs) + 1))
            or not 1 <= test['epoch'] <= len(epochs) or val['slice_count'] != protocol['splits']['val']['slices']
            or not {'psnr', 'ssim', 'lpips', 'fid'} <= val.keys()
            or any(epochs[test['epoch']-1].get(k) != v for k, v in val.items())):
        raise ValueError(f'{root.name}: TEST checkpoint validation disagrees with history')

    split = protocol['splits']['test']
    rows = {r['case_id']: r for r in test['cases']}
    if (not rows or len(rows) != len(test['cases']) or sorted(rows) != sorted(test['case_ids'])
            or len(rows) != split['cases'] or len(rows) != split['subjects_or_scan_groups']
            or len(rows) != metrics['case_count'] or metrics['slice_count'] != split['slices']
            or sum(r['slice_count'] for r in rows.values()) != split['slices']
            or metrics['pixel_count'] != split['slices'] * protocol['hr_width']**2
            or metrics['observation_blocks'] * 16 != metrics['pixel_count']):
        raise ValueError(f'{root.name}: expected complete TEST coverage with one case per subject')
    for row in rows.values():
        n, pixels, fg, edge, blocks = (row[k] for k in COUNTS)
        bands = np.asarray(row['haar_band_sse'])
        sse = row['squared_error_sum']
        if (any(type(row[k]) is not int for k in COUNTS) or n <= 0
                or n != row['evaluated_slices'] or n != row['ssim_slice_count']
                or pixels != n * protocol['hr_width']**2 or pixels != blocks * 16
                or blocks != row['observation_blocks'] or not 0 <= edge <= fg <= pixels
                or not 0 <= row['edge_sse'] <= row['foreground_sse'] <= sse * (1 + 1e-12)
                or (not edge and row['edge_sse']) or (edge == fg and row['edge_sse'] != row['foreground_sse'])
                or not -1 <= row['mean_slice_ssim'] <= 1 or not math.isfinite(sse)
                or bands.shape != (16,) or (bands < 0).any() or not math.isclose(bands.sum(), sse, rel_tol=2e-6)
                or not 0 <= row['log_reference_energy'] < math.inf or not 0 <= row['log_error_energy'] < math.inf):
            raise ValueError(f'{root.name}: inconsistent slice, regional or Haar statistics')
    return protocol, test, rows, len(epochs)


def _psnr(mse):
    return -10 * np.log10(np.maximum(mse, 1e-30))


def _scores(rows, weights):
    """Pool additive statistics separately for the cohort, each subject and each bootstrap draw."""
    def values(name):
        return np.asarray([r[name] for r in rows], dtype=np.float64)

    def total(name):
        return weights @ values(name)

    n = values('slice_count')
    ssim = values('mean_slice_ssim')
    blocks = values('haar_band_count')
    subjects, slices, cells = weights.sum(axis=1), weights @ n, weights @ blocks
    band_mse = total('haar_band_sse') / cells[:, None]
    case_db = _psnr(values('squared_error_sum') / values('pixel_count'))
    result = dict(
        psnr=_psnr(total('squared_error_sum') / total('pixel_count')),
        case_macro_psnr=(weights @ case_db) / subjects,
        mean_slice_psnr=(weights @ (values('mean_slice_psnr') * n)) / slices,
        ssim=(weights @ (ssim * n)) / slices, case_macro_ssim=(weights @ ssim) / subjects,
        lpips=total('lpips_sum') / slices,
        observation_mean_abs_error=(weights @ (values('observation_mean_abs_error') * blocks)) / cells,
        haar_dc_mse=band_mse[:, 0], haar_high_frequency_mse=band_mse[:, 1:].mean(axis=1),
        haar_band_mse=band_mse)
    for group, indices in HAAR_GROUPS.items():
        result[f'haar_{group}_mse'] = band_mse[:, indices].mean(axis=1)
    ref = total('log_reference_energy')
    result['hfen'] = np.sqrt(total('log_error_energy') / np.where(ref > 0, ref, np.nan))
    # Subtract per case before pooling to retain small background errors.
    bg = values('pixel_count') - values('foreground_voxels')
    bg_sse = np.maximum(values('squared_error_sum') - values('foreground_sse'), 0.)
    bg_count = weights @ bg
    result['background_mse'] = (weights @ np.where(bg > 0, bg_sse, 0.)) / np.where(bg_count > 0, bg_count, np.nan)
    fg, edge = total('foreground_voxels'), total('edge_voxels')
    fg_sse, edge_sse = total('foreground_sse'), total('edge_sse')
    for name, sse, count in [('foreground', fg_sse, fg), ('edge', edge_sse, edge),
                             ('nonedge', fg_sse - edge_sse, fg - edge)]:
        mse = sse / np.where(count > 0, count, np.nan)
        result[name + '_mse'] = mse
        result[name + '_psnr'] = _psnr(mse)
    return result


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _model(item, ids, weights):
    _, test, by_id, epochs = item
    rows = [by_id[k] for k in ids]
    scores = _scores(rows, weights)
    metrics = dict(test['metrics'])
    if metrics['ssim'] != metrics['mean_slice_ssim']:
        raise ValueError('Inconsistent TEST slice SSIM')
    for key in MAXIMA:
        if metrics[key] != max(r[key] for r in rows):
            raise ValueError(f'Incorrect TEST maximum for {key}')
    for key, values in scores.items():
        if key in metrics and not math.isclose(metrics[key], values[0], abs_tol=1e-12):
            raise ValueError(f'TEST metrics disagree with case records for {key}')
        if key not in metrics:
            metrics[key] = values[0].tolist() if values.ndim == 2 else _finite(values[0])
    metadata = {k: test[k] for k in ('architecture', 'checkpoint_sha256', 'weights', 'epoch', 'validation')}
    return dict(**metadata, training_epochs=epochs, metrics=metrics), scores


def _paired(delta, n, higher):
    cases, draws = delta[1:n+1], delta[n+1:]
    gains = cases if higher else -cases
    return dict(difference=_finite(delta[0]),
                ci95=np.percentile(draws, [2.5, 97.5]).tolist() if np.isfinite(draws).all() else None,
                better_cases=int((gains > 0).sum()), worse_cases=int((gains < 0).sum()),
                tied_cases=int((gains == 0).sum()))


def compare(previous, current, resamples=10000):
    protocol, old, left, _ = previous
    other, new, right, _ = current
    if protocol != other or left.keys() != right.keys():
        raise ValueError('Different public protocol or TEST case IDs')
    for key in ('inventory_sha256', 'development_manifest_sha256', 'test_fingerprint',
                'validation_seed', 'evaluation_patch_zyx'):
        if old[key] != new[key] or old[key] in (None, ''):
            raise ValueError(f'Different or missing {key}')
    for key in ('steps', 'solver', 'sampler_type', 'readout', 'temperature', 'sigma', 'inference_sigma'):
        if old['sampling'].get(key) != new['sampling'].get(key):
            raise ValueError(f'Different sampling setting for {key}')
    ids = sorted(left)
    n = len(ids)
    for case in ids:
        if (any(left[case][k] != right[case][k] for k in COUNTS)
                or not math.isclose(left[case]['log_reference_energy'], right[case]['log_reference_energy'])):
            raise ValueError('Paired cases differ in coverage or HR reference energy')

    # Reuse the very same subject multiplicities across models and metrics.
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=resamples)
    weights = np.vstack((np.ones(n), np.eye(n), draws))
    baseline, a = _model(previous, ids, weights)
    candidate, b = _model(current, ids, weights)
    changes = {}
    for key in a:
        delta = b[key] - a[key]
        higher = key.endswith(('psnr', 'ssim'))
        changes[key] = (_paired(delta, n, higher) if delta.ndim == 1
                        else [_paired(band, n, higher) for band in delta.T])
    for key in (*COHORT_ONLY, *MAXIMA):
        changes[key] = dict(difference=candidate['metrics'][key] - baseline['metrics'][key], ci95=None)
    coverage = {k: sum(r[k] for r in left.values()) for k in COUNTS}
    coverage['nonedge_voxels'] = coverage['foreground_voxels'] - coverage['edge_voxels']
    coverage['background_voxels'] = coverage['pixel_count'] - coverage['foreground_voxels']
    return dict(
        benchmark=old['benchmark'], inventory_sha256=old['inventory_sha256'],
        development_manifest_sha256=old['development_manifest_sha256'], test_fingerprint=old['test_fingerprint'],
        coverage=dict(subjects=n, **coverage), previous=baseline, run=candidate, run_minus_previous=changes,
        method=dict(
            selection=old['selection'], test_reselection=False,
            psnr='dB from pooled voxel MSE with floor 1e-30. Case and slice means average dB.',
            ssim='SSIM and LPIPS are slice means. Case macro scores weight each subject equally.',
            regions='Voxel pooling. Foreground HR > 2/255. Edge is nonzero XY Sobel >= foreground p90 per slice. '
                    'Nonedge excludes these edges from foreground. Background is outside foreground.',
            hfen='Square root of summed LoG residual energy divided by summed LoG reference energy.',
            haar_band_mse='4x4 XY Haar residual SSE per block in native band order, DC then 15 detail bands.',
            haar_group_mse='Mean of pooled band MSEs at zero-based indices. Diagonal is a subset of fine.',
            haar_groups=HAAR_GROUPS,
            difference='Run minus previous. Higher PSNR and SSIM, lower errors, HFEN and LPIPS count as better.',
            ci95='Paired subject bootstrap with pooling per draw, marginal percentile intervals.',
            unavailable='No interval for cohort-only FID, texture and variance or LR maxima. Empty regions and '
                        'intervals with undefined draws are null. Counts omit undefined cases.',
            seed=SEED, resamples=resamples))


def run(previous, run_dir, *, resamples=10000):
    report = compare(_load(Path(previous)), _load(Path(run_dir)), resamples)
    path = Path(run_dir)/'test'/'comparison.json'
    encoded = json.dumps(report, indent=2, allow_nan=False)
    temporary = NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False)
    try:
        with temporary:
            temporary.write(encoded + '\n')
        Path(temporary.name).replace(path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run(args.previous, args.run)
    print(args.run/'test'/'comparison.json')
