"""Pair completed V5 and V4 whole-case VAL and locked TEST reports without inference."""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


TTA = 'offline_tta_x8'
ONLINE_TTA = 'online_atlas_tta_x8'
INTERVENTIONS = ('midpoint_zero', 'midpoint_cross_case')
TEST_MODES = {'offline', TTA}
VAL_MODES = TEST_MODES | {'one_step', 'online_atlas', ONLINE_TTA, *INTERVENTIONS}
PAIRS = [('offline', 'one_step'), ('midpoint_zero', 'offline'), ('midpoint_cross_case', 'offline'),
         ('online_atlas', 'offline'), (TTA, 'offline'), (ONLINE_TTA, 'online_atlas'), (ONLINE_TTA, TTA)]
COUNTS = ('evaluated_slices', 'pixel_count', 'haar_band_count', 'edge_voxels', 'foreground_voxels')
SEED = 42


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _load(root):
    val = _read(root/'multimode_val'/'comparison.json')
    test = _read(root/'test15'/'test.json')
    identity = val['identity']
    common = ('checkpoint_sha256', 'epoch', 'weights', 'validation_seed', 'sampling', 'evaluation_patch_zyx')
    if (not identity['checkpoint_sha256'] or identity['epoch'] < 1 or any(identity[k] != test[k] for k in common)
            or identity['weights'] != 'ema' or identity['test_used'] or identity['online_metrics_reselect_weights']
            or identity.get('online_eb_selected_from_val') or test['sampling'].get('sampler_type', 'ode') != 'ode'
            or test['split'] != 'test' or test['test_reselection'] or test['online_atlas']
            or test['sampling']['steps'] != 2 or not test['manifest_sha256']):
        raise ValueError(f'{root.name} requires a single frozen offline VAL checkpoint for VAL and TEST')
    if not VAL_MODES <= val['results'].keys() or not TEST_MODES <= test['results'].keys():
        raise ValueError(f'{root.name} is missing required evaluation modes')
    donors = identity['midpoint_donors']
    subset = test['subset']
    ids = subset['case_ids']
    if (not donors or set(donors) != set(donors.values()) or any(k == v for k, v in donors.items())
            or not ids or len(ids) != subset['selected_cases']
            or len({k.casefold() for k in [*donors, *ids]}) != len(donors) + len(ids)):
        raise ValueError(f'{root.name} has invalid or overlapping VAL and TEST cohorts')
    return {'val': val, 'test': test}


def _check_pair(v4, v5):
    # Inventory hashes include storage details. The locked TEST manifest, VAL
    # donor map and the per-case HR statistics below survive directory changes.
    for key in ('manifest_sha256', 'subset', 'evaluation_patch_zyx', 'validation_seed'):
        if v4['test'][key] != v5['test'][key]:
            raise ValueError(f'Different TEST or inference contract for {key}')
    left, right = (run['val']['identity'] for run in (v4, v5))
    if left['midpoint_donors'] != right['midpoint_donors']:
        raise ValueError('Different VAL cohorts or midpoint donors')
    for key in ('steps', 'solver', 'sampler_type', 'readout', 'temperature', 'sigma', 'inference_sigma'):
        if left['sampling'].get(key) != right['sampling'].get(key):
            raise ValueError(f'Different sampling setting for {key}')
    for name in ('online_atlas', ONLINE_TTA):
        if left['online_eb_by_mode'][name] != right['online_eb_by_mode'][name]:
            raise ValueError(f'Different online atlas settings for {name}')


def _records(root, summary, split, name, ids):
    if not name or name == '..' or Path(name).name != name:
        raise ValueError('Invalid evaluation mode name')
    folder = 'multimode_val' if split == 'val' else 'test15'
    report = _read(root/folder/name/f'{split}.json')
    identity = summary['identity'] if split == 'val' else summary
    if (report['checkpoint_sha256'] != identity['checkpoint_sha256']
            or report['evaluation_patch_zyx'] != identity['evaluation_patch_zyx']
            or report['metrics'] != summary['results'][name]):
        raise ValueError(f'{split}/{name} checkpoint or metrics differ from the completed report')
    if split == 'test':
        fields = ('manifest_sha256', 'subset', 'inventory_sha256', 'split', 'test_reselection', 'online_atlas',
                  'epoch', 'weights', 'sampling', 'validation_seed')
        if any(report[k] != identity[k] for k in fields):
            raise ValueError(f'TEST manifest or checkpoint mismatch in {name}')
    elif name in VAL_MODES:
        steps = 1 if name == 'one_step' else 2
        intervention = name if name in INTERVENTIONS else None
        if (report['sampling_steps'] != steps or identity['sampling_steps_by_mode'][name] != steps
                or report['online_atlas'] != name.startswith('online_atlas')
                or report['online_eb'] != identity['online_eb_by_mode'].get(name)
                or report['midpoint_intervention'] != intervention):
            raise ValueError(f'Incorrect VAL intervention or inference settings for {name}')
    if name in VAL_MODES and report['tta_mode'] != ('x8' if name.endswith('_tta_x8') else 'none'):
        raise ValueError(f'Incorrect TTA setting for {split}/{name}')
    rows = {row['case_id']: row for row in report['cases']}
    if len(rows) != len(report['cases']) or sorted(rows) != ids:
        raise ValueError(f'Incomplete or duplicate case coverage for {split}/{name}')
    return [rows[k] for k in ids]


def _totals(row, reference):
    counts = [row[k] for k in COUNTS]
    slices, pixels, blocks, edges, foreground = counts
    if (any(type(x) is not int for x in counts) or slices <= 0 or blocks <= 0 or pixels != 16*blocks
            or not 0 <= edges <= foreground <= pixels
            or slices != row['ssim_slice_count'] or slices != row['slice_count']):
        raise ValueError('Invalid slice, Haar or regional coverage')
    if (any(row[k] != reference[k] for k in COUNTS)
            or not math.isclose(row['log_reference_energy'], reference['log_reference_energy'], rel_tol=1e-9)):
        raise ValueError('Different paired case coverage or HR reference energy')
    bands = np.asarray(row['haar_band_sse'], dtype=np.float64)
    sse = row['squared_error_sum']
    # HaarXY builds its basis in float32 before promoting to float64.
    if (bands.shape != (16,) or not np.isfinite(bands).all() or (bands < 0).any()
            or not math.isclose(bands.sum(), sse, rel_tol=2e-6)
            or not 0 <= row['edge_sse'] <= row['foreground_sse'] <= sse*(1 + 1e-12)
            or (not edges and row['edge_sse']) or (not foreground and row['foreground_sse'])
            or not 0 <= row['log_reference_energy'] < math.inf or not -1 <= row['mean_slice_ssim'] <= 1):
        raise ValueError('Invalid Haar, regional or whole-case statistics')
    return [sse, pixels, row['mean_slice_ssim']*slices, slices, bands[0], bands[1:].sum(), blocks,
            row['edge_sse'], edges, row['foreground_sse'], foreground]


def _metrics(totals):
    sse, pixels, ssim, slices, dc, ac, blocks, edge, edges, fg, foreground = totals.T
    with np.errstate(invalid='ignore', divide='ignore'):
        return dict(psnr=-10*np.log10(np.maximum(sse/pixels, 1e-30)), ssim=ssim/slices,
                    haar_dc_mse=dc/blocks, haar_high_frequency_mse=ac/(15*blocks),
                    edge_mse=edge/edges, foreground_mse=fg/foreground)


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _paired(candidate, reference):
    pooled, cases, draws = candidate
    ref_pooled, ref_cases, ref_draws = reference
    result = {}
    for key in pooled:
        delta = draws[key] - ref_draws[key]
        change = cases[key] - ref_cases[key]
        gain = change if key in ('psnr', 'ssim') else -change
        result[key] = dict(difference=_finite(pooled[key] - ref_pooled[key]),
                           ci95=np.percentile(delta, [2.5, 97.5]).tolist() if np.isfinite(delta).all() else None,
                           better_cases=int((gain > 0).sum()), worse_cases=int((gain < 0).sum()),
                           tied_cases=int((gain == 0).sum()))
    return result


def _split(roots, runs, split, resamples):
    base = runs['v4'][split]
    ids = sorted(base['subset']['case_ids'] if split == 'test' else base['identity']['midpoint_donors'])
    reference = _records(roots['v4'], base, split, 'offline', ids)
    coverage = {k: sum(row[k] for row in reference) for k in COUNTS}
    output = {'coverage': dict(case_count=len(ids), **coverage)}
    # Identical whole-case multiplicities for every mode and both versions.
    n = len(ids)
    draws = np.random.default_rng(SEED).integers(n, size=(resamples, n))
    multiplicity = np.zeros((resamples, n), dtype=np.float64)
    np.add.at(multiplicity, (np.arange(resamples)[:, None], draws), 1)
    arms = {}
    for version, root in roots.items():
        summary = runs[version][split]
        modes = arms[version] = {}
        for name, metrics in summary['results'].items():
            rows = _records(root, summary, split, name, ids)
            table = np.array([_totals(row, ref) for row, ref in zip(rows, reference, strict=True)])
            pooled = _metrics(table.sum(axis=0))
            if (metrics['pixel_count'] != coverage['pixel_count']
                    or metrics['slice_count'] != coverage['evaluated_slices']
                    or any(not math.isclose(metrics[k], pooled[k], abs_tol=1e-10) for k in ('psnr', 'ssim'))):
                raise ValueError(f'Whole-cohort metrics disagree with cases for {version}/{split}/{name}')
            modes[name] = pooled, _metrics(table), _metrics(multiplicity @ table)
        output[version] = dict(
            results={name: {k: _finite(v) for k, v in arm[0].items()} for name, arm in modes.items()},
            paired_deltas={f'{a}_minus_{b}': _paired(modes[a], modes[b]) for a, b in PAIRS
                           if a in modes and b in modes})
    output['v5_minus_v4'] = {name: _paired(arms['v5'][name], arm)
                             for name, arm in arms['v4'].items() if name in arms['v5']}
    return output


def run(run_dir, baseline_dir, *, resamples=10000):
    roots = {'v4': Path(baseline_dir), 'v5': Path(run_dir)}
    runs = {version: _load(root) for version, root in roots.items()}
    _check_pair(runs['v4'], runs['v5'])
    report = dict(
        checkpoints={version: {k: item['test'][k] for k in ('checkpoint_sha256', 'epoch', 'weights')}
                     for version, item in runs.items()},
        manifest_sha256=runs['v5']['test']['manifest_sha256'],
        protocol=dict(
            pairing='Match case IDs, slice and pixel counts, region sizes and HR reference energy.',
            input_fingerprints_checked=False,
            psnr='-10 log10(max(total SSE / pixels, 1e-30)) in dB',
            ssim='Mean over all evaluated slices',
            haar_dc_mse='4x4 orthonormal XY Haar residual band 0 SSE / blocks',
            haar_high_frequency_mse='Haar residual bands 1-15 summed SSE / (15 * blocks)',
            regional_mse='Sum of regional SSE / sum of regional voxel counts',
            difference='Candidate minus reference. Lower MSE and higher PSNR or SSIM are better.',
            ci95='Percentile interval from paired whole-case bootstrap with pooling in each draw',
            undefined='Empty regions and intervals with undefined draws are null. Counts exclude unscored cases.',
            seed=SEED, resamples=resamples),
        val=_split(roots, runs, 'val', resamples), test=_split(roots, runs, 'test', resamples))
    path = roots['v5']/'high_frequency_report.json'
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
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    args = parser.parse_args()
    run(**vars(args))
    print(args.run_dir/'high_frequency_report.json')
