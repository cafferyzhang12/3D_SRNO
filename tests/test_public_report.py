"""Synthetic completed reports exercise the IXI comparison without model or data dependencies."""
import json
import math
from pathlib import Path
import runpy
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1]/'tools'/'mri_public_report.py'
run = runpy.run_path(str(SCRIPT))['run']


def _case(name, n, factor):
    mse = .01*n*factor
    sse = mse*16*n
    return dict(
        case_id=name, evaluated_slices=n, slice_count=n, ssim_slice_count=n, pixel_count=16*n,
        squared_error_sum=sse, mean_slice_ssim=.9-.02*n*factor, mean_slice_psnr=-10*math.log10(mse)+.2*(n-1),
        lpips_sum=n*mse, foreground_voxels=4*n, foreground_sse=.75*sse, edge_voxels=n, edge_sse=.25*sse,
        log_error_energy=n*n*factor, log_reference_energy=10*n, haar_band_count=n,
        haar_band_sse=[sse/4] + [sse/20]*15, observation_blocks=n, observation_mean_abs_error=.5*mse,
        observation_max_abs_error=3*mse, observation_max_excess=3*mse-1e-5)


def _write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def _study(root, current):
    (root/'test').mkdir(parents=True)
    protocol = dict(name='ixi_t2', inventory_sha256='inventory', observation='bicubic4', hr_width=4,
                    splits=dict(val=dict(slices=5), test=dict(cases=2, subjects_or_scan_groups=2, slices=4)))
    _write(root/'protocol.json', protocol)
    val = dict(psnr=31., ssim=.91, lpips=.11, fid=27., slice_count=5, pixel_count=80)
    history = [dict(epoch=1, **val), dict(epoch=2), dict(epoch=3, **dict(val, ssim=.90))]
    _write(root/'history.json', dict(selection='SSIM soft Pareto; VAL only', history=history))
    rows = ([_case('B', 3, 1.25), _case('A', 1, .5)] if current else [_case('A', 1, 1.), _case('B', 3, 1.)])

    def average(key):
        return sum(r[key]*r['slice_count'] for r in rows)/4

    metrics = dict(
        case_count=2, slice_count=4, pixel_count=64, observation_blocks=4,
        psnr=-10*math.log10(sum(r['squared_error_sum'] for r in rows)/64),
        case_macro_psnr=sum(-5*math.log10(r['squared_error_sum']/r['pixel_count']) for r in rows),
        mean_slice_psnr=average('mean_slice_psnr'), ssim=average('mean_slice_ssim'),
        mean_slice_ssim=average('mean_slice_ssim'),
        case_macro_ssim=sum(r['mean_slice_ssim'] for r in rows)/2, lpips=sum(r['lpips_sum'] for r in rows)/4,
        observation_mean_abs_error=average('observation_mean_abs_error'),
        observation_max_abs_error=max(r['observation_max_abs_error'] for r in rows),
        observation_max_excess=max(r['observation_max_excess'] for r in rows),
        fid=25. if current else 27., textured_region_ssim=.87, local_variance_ratio=.88)
    report = dict(
        benchmark='ixi_t2', architecture='GeometricFlowSR25D', weights='ema', main_only=True, online_atlas=False,
        checkpoint_sha256=root.name, development_manifest_sha256='dev', inventory_sha256='inventory',
        test_fingerprint='files', validation_seed=42, evaluation_patch_zyx=[5, 4, 4], psnr_mse_floor=1e-30,
        sampling=dict(steps=2, solver='euler', tile_batch=4 if current else 2), tta_mode='none',
        test_reselection=False, split='test', test_fraction=1., selection='ssim_soft_pareto',
        observation_operator='bicubic4', observation_size=4, epoch=1, validation=val,
        case_ids=['A', 'B'], cases=rows, metrics=metrics)
    _write(root/'test'/'test.json', report)


@pytest.fixture
def roots(tmp_path):
    old, new = tmp_path/'old', tmp_path/'new'
    _study(old, False)
    _study(new, True)
    return old, new


def test_cli_pools_before_pairing_and_resamples_whole_subjects(roots, monkeypatch):
    old, new = roots
    inputs = {p: p.read_bytes() for root in roots for p in root.rglob('*.json')}
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--previous', str(old), '--run', str(new)])
    runpy.run_path(str(SCRIPT), run_name='__main__')
    path = new/'test'/'comparison.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    assert run(old, new) == report
    assert all(p.read_bytes() == original for p, original in inputs.items())
    assert not (old/'test'/'comparison.json').exists()
    assert report['method']['resamples'] == 10000 and report['coverage']['subjects'] == 2
    assert report['run']['epoch'] == 1 and report['run']['training_epochs'] == 3
    scores = report['previous']['metrics']
    assert scores['psnr'] == pytest.approx(-10*math.log10(1.6/64))
    assert scores['case_macro_psnr'] == pytest.approx(10-5*math.log10(.03))
    assert scores['mean_slice_psnr'] == pytest.approx(5-7.5*math.log10(.03)+.3)
    assert scores['foreground_psnr'] == pytest.approx(-10*math.log10(1.2/16))
    assert scores['edge_psnr'] == pytest.approx(10.)
    assert scores['nonedge_mse'] == pytest.approx(.8/12)
    assert report['coverage']['background_voxels'] == 48
    assert scores['background_mse'] == pytest.approx(.4/48)
    assert scores['hfen'] == pytest.approx(.5)
    assert scores['haar_band_mse'] == pytest.approx([.1]+[.02]*15)
    assert scores['observation_mean_abs_error'] == pytest.approx(.0125)
    delta = report['run_minus_previous']
    assert delta['psnr']['difference'] == pytest.approx(10*math.log10(1.6/1.88))
    for key in ('psnr', 'foreground_psnr', 'edge_psnr', 'nonedge_psnr'):
        assert delta[key]['ci95'] == pytest.approx([-10*math.log10(1.25), 10*math.log10(2)])
    assert delta['ssim']['ci95'] == pytest.approx([-.015, .01])
    assert delta['lpips']['ci95'] == pytest.approx([-.005, .0075])
    assert delta['background_mse']['difference'] == pytest.approx(.07/48)
    assert delta['background_mse']['ci95'] == pytest.approx([-.02/12, .09/36])
    assert delta['lpips']['better_cases'] == delta['psnr']['worse_cases'] == 1
    assert delta['fid'] == {'difference': -2., 'ci95': None}
    assert delta['local_variance_ratio']['ci95'] is delta['textured_region_ssim']['ci95'] is None


def test_haar_groups_pool_blocks_and_pair_lower_errors_as_gains(roots):
    for root in roots:
        path = root/'test'/'test.json'
        report = json.loads(path.read_text(encoding='utf-8'))
        for row in report['cases']:
            # Distinct powers of two make each subset sum unique.
            row['haar_band_sse'] = [row['squared_error_sum'] * 2**i / 65535 for i in range(16)]
        _write(path, report)
    report = run(*roots, resamples=100)
    for group, indices in [('coarse', [1, 4, 5]), ('fine', [2, 3, *range(6, 16)]),
                           ('diagonal', [10, 11, 14, 15])]:
        scale = sum(2**i for i in indices) / (65535 * len(indices))
        key = f'haar_{group}_mse'
        assert report['previous']['metrics'][key] == pytest.approx(1.6 * scale / 4)
        delta = report['run_minus_previous'][key]
        assert delta['difference'] == pytest.approx(.28 * scale / 4)
        assert delta['ci95'] == pytest.approx([-.08 * scale, .36 * scale / 3])
        assert delta['better_cases'] == delta['worse_cases'] == 1


@pytest.mark.parametrize('filename,change,match', [
    ('test/test.json', lambda t: t.update(inventory_sha256='other'), 'locked'),
    ('test/test.json', lambda t: t.update(test_reselection=True), 'locked'),
    ('test/test.json', lambda t: t.update(test_fraction=.5), 'locked'),
    ('test/test.json', lambda t: t.update(test_fingerprint='other'), 'fingerprint'),
    ('test/test.json', lambda t: t.update(development_manifest_sha256='other'), 'manifest'),
    ('test/test.json', lambda t: t['cases'].append(t['cases'][0]), 'coverage'),
    ('test/test.json', lambda t: (t.update(case_ids=['A', 'C']), t['cases'][0].update(case_id='C')), 'case IDs'),
    ('test/test.json', lambda t: t['cases'][0].update(edge_voxels=4), 'coverage'),
    ('test/test.json', lambda t: t['cases'][0].update(log_reference_energy=1.), 'energy'),
    ('test/test.json', lambda t: t['cases'][0].update(haar_band_sse=[1.]*16), 'Haar'),
    ('test/test.json', lambda t: t['metrics'].update(psnr=99.), 'metrics'),
    ('test/test.json', lambda t: t['metrics'].update(mean_slice_ssim=.95), 'SSIM'),
    ('protocol.json', lambda p: p.update(split_seed=0), 'protocol'),
    ('protocol.json', lambda p: p['splits']['test'].update(subjects_or_scan_groups=1), 'subject'),
    ('history.json', lambda h: h['history'][0].update(ssim=.92), 'history'),
])
def test_rejects_unpaired_or_partial_inputs(roots, filename, change, match):
    path = roots[1]/filename
    data = json.loads(path.read_text(encoding='utf-8'))
    change(data)
    _write(path, data)
    with pytest.raises(ValueError, match=match):
        run(*roots, resamples=64)
    assert not (roots[1]/'test'/'comparison.json').exists()


def test_background_excludes_empty_cases_and_draws(roots):
    for root in roots:
        path = root/'test'/'test.json'
        report = json.loads(path.read_text(encoding='utf-8'))
        row = next(r for r in report['cases'] if r['case_id'] == 'B')
        row.update(foreground_voxels=row['pixel_count'], foreground_sse=row['squared_error_sum'])
        _write(path, report)
    report = run(*roots, resamples=100)
    assert report['run']['metrics']['background_mse'] == pytest.approx(.02/12)
    assert report['run_minus_previous']['background_mse'] == dict(
        difference=pytest.approx(-.02/12), ci95=None, better_cases=1, worse_cases=0, tied_cases=0)


def test_empty_regions_and_undefined_hfen_are_not_counted_as_ties(roots):
    for root in roots:
        path = root/'test'/'test.json'
        report = json.loads(path.read_text(encoding='utf-8'))
        for row in report['cases']:
            row.update(edge_voxels=0, edge_sse=0., log_reference_energy=0.,
                       foreground_voxels=row['pixel_count'], foreground_sse=row['squared_error_sum'])
        _write(path, report)
    report = run(*roots, resamples=100)
    for key in ('hfen', 'edge_mse', 'edge_psnr', 'background_mse'):
        assert report['run']['metrics'][key] is None
        assert report['run_minus_previous'][key] == dict(
            difference=None, ci95=None, better_cases=0, worse_cases=0, tied_cases=0)
