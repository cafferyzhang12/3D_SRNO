import json
import math
from pathlib import Path
import runpy
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1]/'tools'/'mri_v5_report.py'
run = runpy.run_path(str(SCRIPT))['run']


def _write(path, report):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report), encoding='utf-8')


def _case(case_id, n, factor):
    bands = [.04*n*factor] + [.001*n*n*factor]*15
    return dict(case_id=case_id, pixel_count=16*n, evaluated_slices=n, slice_count=n, ssim_slice_count=n,
                squared_error_sum=sum(bands), mean_slice_ssim=.8 + .04*n - .02*factor,
                haar_band_sse=bands, haar_band_count=n, edge_voxels=n, edge_sse=.001*n*n*factor,
                foreground_voxels=5*n, foreground_sse=.012*n*factor, log_reference_energy=2.*n)


def _reports(root, version):
    common = dict(checkpoint_sha256=str(version)*64, weights='ema', epoch=version, validation_seed=42,
                  evaluation_patch_zyx=[5, 512, 512], sampling=dict(steps=2, sampler_type='ode', solver='euler'))
    test = dict(common, manifest_sha256='a'*64, inventory_sha256=f'test-{version}', split='test',
                test_reselection=False, online_atlas=False, source_checkpoint=f'{root}/multimode_val/checkpoint.pt',
                subset=dict(case_ids=['test-A', 'test-B'], selected_cases=2, seed=20261110, fraction=.15))
    test_modes = {'offline': 1., 'offline_tta_x8': .8}
    val_modes = dict(test_modes, one_step=1.5, online_atlas=.9, online_atlas_tta_x8=.7,
                     midpoint_zero=1.25, midpoint_cross_case=1.1)
    if version == 5:
        val_modes['extra_probe'] = 1.4
    val = dict(common, inventory_sha256=f'val-{version}', test_used=False, online_metrics_reselect_weights=False,
               midpoint_donors={'val-A': 'val-B', 'val-B': 'val-A'}, source_checkpoint=f'{root}/best.pt',
               sampling_steps_by_mode={k: 1 if k == 'one_step' else 2 for k in val_modes},
               online_eb_by_mode={k: {'eb_tau': .3} for k in val_modes if k.startswith('online')})
    for split, modes, folder in [('test', test_modes, root/'test15'), ('val', val_modes, root/'multimode_val')]:
        results = {}
        for name, factor in modes.items():
            scale = factor if version == 4 else factor/2
            rows = [_case(f'{split}-A', 1, scale), _case(f'{split}-B', 3, scale)]
            if version == 5:
                rows.reverse()
            metrics = dict(pixel_count=64, slice_count=4,
                           psnr=-10*math.log10(sum(r['squared_error_sum'] for r in rows)/64),
                           ssim=sum(r['mean_slice_ssim']*r['slice_count'] for r in rows)/4)
            results[name] = metrics
            identity = test if split == 'test' else dict(
                checkpoint_sha256=common['checkpoint_sha256'], evaluation_patch_zyx=common['evaluation_patch_zyx'],
                online_atlas=name.startswith('online'), online_eb=val['online_eb_by_mode'].get(name),
                sampling_steps=val['sampling_steps_by_mode'][name],
                midpoint_intervention=name if name.startswith('midpoint_') else None)
            _write(folder/name/f'{split}.json', dict(identity, cases=rows, metrics=metrics,
                                                    tta_mode='x8' if name.endswith('_x8') else 'none'))
        if split == 'test':
            _write(folder/'test.json', dict(test, results=results))
        else:
            _write(folder/'comparison.json', dict(identity=val, results=results))


@pytest.fixture
def roots(tmp_path):
    for version in (4, 5):
        _reports(tmp_path/f'v{version}', version)
    return tmp_path/'v5', tmp_path/'v4'


def test_cli_matches_cases_and_pools_before_differences_and_bootstrap(roots, monkeypatch):
    current, baseline = roots
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--run-dir', str(current), '--baseline-dir', str(baseline)])
    runpy.run_path(str(SCRIPT), run_name='__main__')
    text = (current/'high_frequency_report.json').read_text(encoding='utf-8')
    assert 'test-A' not in text and 'val-A' not in text and 'case_id' not in text
    assert not (baseline/'high_frequency_report.json').exists()
    report = json.loads(text)
    assert report['protocol']['resamples'] == 10000
    assert report['checkpoints']['v5']['epoch'] == 5
    assert report['checkpoints']['v4']['epoch'] == 4
    for split in ('test', 'val'):
        group = report[split]
        assert group['coverage']['case_count'] == 2
        offline = group['v4']['results']['offline']
        assert offline == pytest.approx(dict(psnr=-10*math.log10(.31/64), ssim=.88,
                                             haar_high_frequency_mse=.0025, haar_dc_mse=.04,
                                             foreground_mse=.0024, edge_mse=.0025))
        delta = group['v5_minus_v4']['offline']
        assert delta['psnr']['ci95'] == pytest.approx([10*math.log10(2)]*2)
        assert delta['ssim']['difference'] == pytest.approx(.01)
        assert delta['haar_high_frequency_mse']['difference'] == pytest.approx(-.00125)
        assert delta['haar_high_frequency_mse']['ci95'] == pytest.approx([-.0015, -.0005])
        assert delta['edge_mse']['better_cases'] == delta['psnr']['better_cases'] == 2
        assert group['v5']['paired_deltas']['offline_tta_x8_minus_offline']['psnr']['difference'] > 0
    val = report['val']
    assert 'extra_probe' in val['v5']['results'] and 'extra_probe' not in val['v5_minus_v4']
    pairs = val['v5']['paired_deltas']
    assert len(pairs) == 7 and pairs['offline_minus_one_step']['edge_mse']['difference'] < 0
    assert pairs['midpoint_zero_minus_offline']['psnr']['difference'] < 0
    assert pairs['midpoint_cross_case_minus_offline']['ssim']['difference'] < 0
    assert pairs['online_atlas_tta_x8_minus_offline_tta_x8']['psnr']['difference'] > 0


@pytest.mark.parametrize('path,change,match', [
    ('test15/test.json', lambda r: r.update(manifest_sha256='b'*64), 'manifest'),
    ('test15/test.json', lambda r: r.update(checkpoint_sha256='b'*64), 'checkpoint'),
    ('test15/offline/test.json', lambda r: r.update(manifest_sha256='b'*64), 'manifest'),
    ('test15/offline/test.json', lambda r: r['cases'].append(r['cases'][0]), 'duplicate'),
    ('test15/offline/test.json', lambda r: r['cases'][0].update(edge_voxels=2), 'coverage'),
    ('test15/offline/test.json', lambda r: r['cases'][0].update(log_reference_energy=1.), 'energy'),
    ('test15/offline/test.json', lambda r: r['cases'][0].update(haar_band_sse=[.01]*15), 'Haar'),
    ('test15/offline/test.json', lambda r: r['cases'][0].update(mean_slice_ssim=.7), 'metrics'),
    ('multimode_val/comparison.json', lambda r: r['results'].pop('one_step'), 'missing'),
    ('multimode_val/one_step/val.json', lambda r: r.update(sampling_steps=2), 'settings'),
    ('multimode_val/offline/val.json', lambda r: r.update(checkpoint_sha256='a'*64), 'checkpoint'),
    ('multimode_val/online_atlas/val.json', lambda r: r['cases'].pop(), 'coverage'),
])
def test_rejects_unpaired_or_incomplete_reports(roots, path, change, match):
    current, baseline = roots
    file = current/path
    data = json.loads(file.read_text(encoding='utf-8'))
    change(data)
    _write(file, data)
    with pytest.raises(ValueError, match=match):
        run(current, baseline, resamples=32)
    assert not (current/'high_frequency_report.json').exists()


def test_no_edge_voxels_is_undefined(roots):
    for root in roots:
        for path in (root/'test15').glob('*/test.json'):
            record = json.loads(path.read_text(encoding='utf-8'))
            for row in record['cases']:
                row.update(edge_voxels=0, edge_sse=0.)
            _write(path, record)
    test = run(*roots, resamples=32)['test']
    assert test['v5']['results']['offline']['edge_mse'] is None
    assert test['v5_minus_v4']['offline']['edge_mse']['ci95'] is None
