"""Public V6 TEST protocol with tiny generated PNGs, CPU models and surrogate feature extractors."""
from datetime import timedelta
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
import torch.distributed as dist

from vemgsbm import mri_infer, mri_perceptual
from vemgsbm.mri_data import index_cases, read_plane
from vemgsbm.mri_inventory import _case_record
from vemgsbm.mri_v2 import make_model
from vemgsbm.public_observation import PlaneObservation
from vemgsbm.runtime import fingerprint, load_checkpoint


def _entry():
    path = Path(__file__).resolve().parents[1] / 'tools' / 'mri_public_test.py'
    spec = importlib.util.spec_from_file_location('public_eval', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def study(tmp_path, request):
    benchmark, operator = getattr(request, 'param', ('ixi_t2', 'bicubic4'))
    observation = PlaneObservation(operator, 16)
    rng = np.random.default_rng(19)
    data = dict(kind='paired_mri_png', degradation='paired_xy', scale=4, patch_size=[2, 16, 16])
    splits = {}
    for split, counts in [('train', [2]), ('val', [2]), ('test', [1, 3, 2, 4])]:
        low, high = [tmp_path / split / directory for directory in ('LR', 'HR')]
        data[split] = dict(root_lq=str(low), root_hq=str(high))
        for index, depth in enumerate(counts):
            name = f'{split}_{index}'
            for folder in low, high:
                (folder / name).mkdir(parents=True)
            for z in range(depth):
                hr = rng.integers(0, 60000 // (index + z + 1), (16, 16), dtype=np.uint16)
                lr = observation.downsample(torch.from_numpy(hr.astype(np.float32)) / 65535)
                lr = (lr.numpy() * 65535).round().astype(np.uint16)
                for root, image in ((low, lr), (high, hr)):
                    Image.fromarray(image).save(root / name / f'{z}.png')
        splits[split] = [_case_record(case) for case in index_cases(low, high)]
    inventory = tmp_path / 'full.json.gz'
    with gzip.open(inventory, 'wt', encoding='utf-8') as stream:
        json.dump(dict(version=1, data=data, splits=splits), stream)
    identity = [dict(split=split, id=row['id'], fingerprint=row['fingerprint'])
                for split in ('train', 'val') for row in splits[split]]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cfg = dict(mode='haar_bridge', data={k: v for k, v in data.items() if k != 'test'},
               benchmark=dict(name=benchmark, inventory_sha256=fingerprint(inventory)),
               model=dict(architecture='GeometricFlowSR25D', dim=8, heads=2, groups=1,
                          observation_model=operator, observation_size=16,
                          window_size=4, bridge_width=8, refine_width=4, flow_width=8),
               train=dict(main_only=True, seed=3, validation_seed=9, threads=1, baseline_psnr=0.),
               sampling=dict(steps=2, solver='euler', tile_batch=2), perceptual={'weights_dir': 'unused'})
    torch.manual_seed(5)
    model = make_model(cfg).eval()
    stats = dict(mean=torch.zeros(16), std=torch.ones(16), state_mean=torch.zeros(16), state_std=torch.ones(16),
                 frame=torch.eye(15), form=torch.zeros_like(model.chart.form), observation_tolerance=.5/65535,
                 identity=dict(split='train', manifest=digest, observation=operator, observation_size=16))
    model.set_band_statistics(stats)
    last = dict(epoch=2, psnr=30., ssim=.92, lpips=.14, fid=28., slice_count=2, pixel_count=512)
    ck = dict(config=cfg, format_version=6, data_identity=identity, manifest_sha256=digest, epoch=2,
              history=[dict(epoch=1), last], best=(True, .92, -.14, -28., 30.), evaluation_weights='ema',
              ema_model=model.state_dict(), band_statistics=stats)
    best = tmp_path / 'best.pt'
    torch.save(ck, best)
    return best, inventory


def _surrogates(entry, monkeypatch):
    def scalar_fid(predicted, reference):
        a, va = predicted.statistics()
        b, vb = reference.statistics()
        return float((a[0] - b[0])**2 + (np.sqrt(va[0, 0]) - np.sqrt(vb[0, 0]))**2)

    moments = mri_perceptual.FeatureMoments
    monkeypatch.setattr(mri_perceptual, 'FeatureMoments', lambda: moments(1))
    monkeypatch.setattr(mri_perceptual, 'frechet_distance', scalar_fid)
    monkeypatch.setattr(entry, 'load_extractors', lambda *args: (
        lambda x, y: (x-y).square().mean((1, 2, 3)), lambda x: (x.float().mean((1, 2, 3))[:, None],)))


@pytest.mark.parametrize('study', [('ixi_t2', 'bicubic4'), ('fastmri_knee', 'fourier4')], indirect=True)
def test_complete_test_single_pass_and_three_distinct_aggregations(study, tmp_path, monkeypatch):
    entry = _entry()
    _surrogates(entry, monkeypatch)
    scored, errors = [], []
    ck = load_checkpoint(study[0])
    a = ck['ema_model']['observation.analysis'].double().numpy()
    original = mri_infer.case_metrics

    def capture(prediction, case):
        native = np.stack([read_plane(path) for path in case.lq])
        observed = np.einsum('ij,zjk,lk->zil', a, prediction, a).clip(0, 1)
        errors.append(np.abs(observed - native))
        row = original(prediction, case)
        scored.append(row)
        return row

    monkeypatch.setattr(mri_infer, 'case_metrics', capture)
    output = tmp_path / 'run' / 'test'
    report = entry.run(*study, output, 'cpu')
    assert json.loads((output / 'test.json').read_text()) == report
    assert report['checkpoint_sha256'] == fingerprint(study[0])
    assert report['observation_operator'] == ck['config']['model']['observation_model']
    assert report['inventory_sha256'] == fingerprint(study[1])
    assert report['weights'] == 'ema' and report['main_only'] and not report['test_reselection']
    assert report['tta_mode'] == 'none' and report['test_fraction'] == 1.
    assert sorted(r['case_id'] for r in scored) == report['case_ids'] == [f'test_{i}' for i in range(4)]
    assert [r['case_id'] for r in report['cases']] == report['case_ids']
    scores = report['metrics']
    assert (scores['case_count'], scores['slice_count'], scores['pixel_count']) == (4, 10, 2560)
    assert scores['observation_blocks'] == 160
    assert scores['observation_max_abs_error'] == pytest.approx(float(np.concatenate(errors).max()))
    assert scores['observation_mean_abs_error'] == pytest.approx(float(np.concatenate(errors).mean()))
    slices = [s for row in scored for s in row['slices']]
    assert scores['psnr'] == pytest.approx(-10*np.log10(np.mean([s['mse'] for s in slices])))
    assert scores['mean_slice_psnr'] == pytest.approx(np.mean([s['psnr_db'] for s in slices]))
    assert scores['mean_slice_ssim'] == scores['ssim'] == pytest.approx(np.mean([s['ssim'] for s in slices]))
    assert scores['case_macro_psnr'] == pytest.approx(np.mean([r['all_psnr_db'] for r in scored]))
    assert scores['case_macro_ssim'] == pytest.approx(np.mean([r['mean_slice_ssim'] for r in scored]))
    assert list(output.iterdir()) == [output / 'test.json']
    with pytest.raises(FileExistsError):
        entry.run(*study, output, 'cpu')
    assert len(scored) == 4


def test_rejects_changed_files_wrong_identity_and_unselected_checkpoint(study):
    entry = _entry()
    best, inventory = study
    ck = load_checkpoint(best)
    cfg = ck['config']
    cases = entry.locked_cases(inventory, ck)
    for changed, message in [
        (dict(config={**cfg, 'tta_mode': 'x8'}), 'main-only'),
        (dict(config={**cfg, 'evaluation': {'patch_size': [2, 8, 8]}}), 'full-plane'),
        (dict(config={**cfg, 'data': dict(cfg['data'], test={})}), 'TRAIN/VAL'),
        (dict(evaluation_weights='model'), 'EMA'),
        (dict(manifest_sha256='wrong'), 'inventory differs'),
        (dict(band_statistics=dict(identity={'split': 'test'})), 'matching TRAIN'),
        (dict(history=[dict(ck['history'][-1], slice_count=1)]), 'whole-VAL'),
        (dict(best=(True, .95, -.14, -28., 30.)), 'best VAL'),
        (dict(config={**cfg, 'benchmark': dict(cfg['benchmark'], inventory_sha256='wrong')}), 'locked'),
    ]:
        with pytest.raises(ValueError, match=message):
            entry.locked_cases(inventory, {**ck, **changed})
    changed = cases[-1].lq[-1]
    Image.fromarray(np.zeros((4, 4), dtype=np.uint16)).save(changed)
    with pytest.raises(ValueError, match='fingerprints changed'):
        entry.locked_cases(inventory, ck)


def test_rejects_leakage_and_partial_inventory_even_with_matching_digest(study):
    best, inventory = study
    entry, ck = _entry(), load_checkpoint(best)
    with gzip.open(inventory, 'rt', encoding='utf-8') as stream:
        payload = json.load(stream)

    def check_invalid(message):
        with gzip.open(inventory, 'wt', encoding='utf-8') as stream:
            json.dump(payload, stream)
        ck['config']['benchmark']['inventory_sha256'] = fingerprint(inventory)
        with pytest.raises(ValueError, match=message):
            entry.locked_cases(inventory, ck)

    test = payload['splits']['test']
    test.pop()
    check_invalid('case IDs')
    test[0]['id'] = payload['splits']['train'][0]['id'].upper()
    check_invalid('leakage')


def _rank(rank, rendezvous, study, output):
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=3, timeout=timedelta(seconds=90))
    try:
        entry = _entry()
        with pytest.MonkeyPatch.context() as patch:
            _surrogates(entry, patch)
            report = entry.run(*study, output, 'cpu')
            assert report['world_size'] == 3
            assert [r['case_id'] for r in report['cases']] == [f'test_{i}' for i in range(4)]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='CPU Gloo unavailable')
@pytest.mark.parametrize('transport', [False, True])
def test_three_rank_uneven_shards_match_serial(study, tmp_path, monkeypatch, transport):
    entry = _entry()
    _surrogates(entry, monkeypatch)
    if transport:
        ck = load_checkpoint(study[0])
        ck['config']['model']['detail_transport'] = True
        model = make_model(ck['config'])
        model.set_band_statistics(ck['band_statistics'])
        ck['ema_model'] = model.state_dict()
        torch.save(ck, study[0])
    serial = entry.run(*study, tmp_path / 'serial', 'cpu')
    output = tmp_path / 'three'
    torch.multiprocessing.spawn(_rank, args=((tmp_path / 'rendezvous').as_uri(), study, output), nprocs=3)
    distributed = json.loads((output / 'test.json').read_text())
    assert distributed['metrics'] == pytest.approx(serial['metrics'])
    assert distributed['cases'] == serial['cases']
    if transport:
        assert distributed['detail_transport']
        assert len(list((output/'central_slices').glob('*.npz'))) == 4
        for row in distributed['cases']:
            path = Path('central_slices')/(row['case_id']+'.npz')
            with np.load(output/path) as a, np.load(tmp_path/'serial'/path) as b:
                assert a['z'] == row['slice_count']//2
                np.testing.assert_array_equal(a['error'], a['sr']-a['hr'])
                for k in ('sr', 'hr', 'lr'):
                    np.testing.assert_array_equal(a[k], b[k])
