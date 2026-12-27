"""Synthetic V6 full-case checks, independent of trained weights and MRI data."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from vemgsbm import mri_infer, mri_perceptual
from vemgsbm.mri_data import index_cases
from vemgsbm.mri_inventory import _case_record
from vemgsbm.mri_v2 import make_model
from vemgsbm.observation_v6 import ObservationV6


def _test_entry():
    path = Path(__file__).resolve().parents[1] / 'tools' / 'mri_v4_test.py'
    spec = importlib.util.spec_from_file_location('v6_confirm', path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    return entry


@pytest.fixture
def study(tmp_path):
    cfg = dict(mode='haar_bridge', model=dict(architecture='GeometricFlowSR25D'),
               data=dict(scale=4, patch_size=[3, 24, 32]),
               sampling=dict(steps=2, solver='euler', tile_batch=3, sigma=0.),
               train=dict(main_only=True, seed=7, validation_seed=8, threads=1),
               perceptual=dict(weights_dir='unused'))
    roots = [tmp_path / field for field in ('lr', 'hr')]
    for root in roots:
        (root / 'case1').mkdir(parents=True)
    rng = np.random.default_rng(5)
    native = []
    for index in (0, 1, 2, 3, 6, 7, 8, 9, 14):
        low = rng.integers(48, 208, size=(5, 7), dtype=np.uint8)
        low[0, 0], low[-1, -1] = 0, 255
        native.append(low.astype(np.float32) / 255)
        high = low.repeat(4, 0).repeat(4, 1)
        for root, plane in zip(roots, (low, high)):
            Image.fromarray(plane).save(root / 'case1' / f'{index}.png')
    case, = index_cases(*roots, 4)
    model = SimpleNamespace(observation=ObservationV6(), observation_tolerance=torch.tensor(0.))
    return case, cfg, model, np.stack(native)


def _lift(low, generator):
    return low.repeat_interleave(4, -2).repeat_interleave(4, -1)


def _infer(study, folder, predictor):
    case, cfg, model, _ = study
    _, row = mri_infer._infer_case(case, folder, model, None, cfg, 'cpu', 7, 2, 1,
                                   volume_predictor=predictor)
    mean = np.load(folder / 'mean.npy')
    return mean, row


def test_audit_full_plane_reuses_decoded_lr_and_covers_runs_and_borders(study, tmp_path, monkeypatch):
    case, cfg, model, native = study
    assert case.runs == ((0, 4), (4, 8), (8, 9))
    calls = []
    read = mri_infer._read_lq

    def capture(case, index):
        calls.append(index)
        return read(case, index)

    monkeypatch.setattr(mri_infer, '_read_lq', capture)
    model.observation_tolerance.fill_(.015)
    mean, row = _infer(study, tmp_path / 'out', lambda x, g: (_lift(x, g) + .01).clamp_max(1))
    assert calls == list(range(len(native)))
    error = np.abs(mean.reshape(9, 5, 4, 7, 4).mean((2, 4), dtype=np.float64) - native)
    assert row['observation_blocks'] == native.size
    assert row['observation_max_abs_error'] == error.max()
    assert row['observation_mean_abs_error'] == pytest.approx(error.mean())
    assert row['observation_max_excess'] == row['observation_reprojected_slices'] == 0


def test_audit_rejects_corruption_at_last_cell_after_gap(study, tmp_path):
    def corrupt(low, generator):
        prediction = _lift(low, generator)
        # The final single-slice run is padded to depth three. Corrupt the
        # bottom-right corner of the true field, away from the XY padding.
        if torch.equal(low[-1, :, 0], low[-1, :, 1]):
            prediction[-1, 0, 0, 19, 27] = 0.
        return prediction

    with pytest.raises(RuntimeError, match=r'case1/14 LR\(4,6\)'):
        _infer(study, tmp_path / 'out', corrupt)


def test_xy_hann_overlap_reprojects_before_reporting_and_scoring(study, tmp_path):
    case, cfg, model, native = study
    cfg['data']['patch_size'] = [3, 16, 16]

    def varying_detail(low, generator):
        # Every input tile has the right means, but adjacent tiles give a
        # shared block different zero-mean details and different Hann weights.
        high = _lift(low, generator)
        phase = torch.tensor([-1., -1., 1., 1.]).repeat(4)
        detail = phase * torch.arange(4).repeat_interleave(4) * .04
        return high + detail * ((high > 0) & (high < 1))

    mean, row = _infer(study, tmp_path / 'out', varying_detail)
    assert row['observation_reprojected_slices'] == len(native)
    assert row['observation_max_excess'] <= row['observation_roundoff']
    assert row['observation_blocks'] == native.size
    np.testing.assert_allclose(mean.reshape(9, 5, 4, 7, 4).mean((2, 4)), native, rtol=0, atol=1.e-6)
    assert row['squared_error_sum'] == mri_infer.case_metrics(mean, case)['squared_error_sum']


def test_summary_pools_by_lr_cell_and_checks_coverage(study, tmp_path):
    _, row = _infer(study, tmp_path / 'out', _lift)
    other = dict(row, observation_blocks=2, pixel_count=32, observation_mean_abs_error=2.e-7,
                 observation_max_excess=4.e-7, observation_max_abs_error=4.e-7)
    summary = mri_infer.observation_summary([row, other])
    assert summary['observation_max_excess'] == 4.e-7
    total = row['observation_blocks'] * row['observation_mean_abs_error'] + 4.e-7
    assert summary['observation_mean_abs_error'] == pytest.approx(total / (row['observation_blocks'] + 2))
    with pytest.raises(RuntimeError, match='coverage'):
        mri_infer.observation_summary([row, dict(other, observation_blocks=1)])


def _inventory(root, cfg, case):
    splits, identity = {}, []
    for split in ('train', 'val'):
        paths = [root / split / field for field in ('lr', 'hr')]
        cfg['data'][split] = dict(root_lq=str(paths[0]), root_hq=str(paths[1]))
        for folder, scale in zip(paths, (1, 4)):
            (folder / split).mkdir(parents=True)
            Image.fromarray(np.full((5*scale, 7*scale), 64, dtype=np.uint8)).save(folder / split / '0.png')
        indexed, = index_cases(*paths, 4)
        splits[split] = [_case_record(indexed)]
        identity.append(dict(id=indexed.id, split=split, fingerprint=indexed.fingerprint))
    splits['test'] = [_case_record(case)]
    roots = dict(root_lq=str(root / 'lr'), root_hq=str(root / 'hr'))
    inventory, manifest = root / 'inventory.json.gz', root / 'subset.json'
    with gzip.open(inventory, 'wt', encoding='utf-8') as stream:
        json.dump(dict(version=1, data=dict(cfg['data'], test=roots), splits=splits), stream)
    manifest.write_text(json.dumps(mri_infer.checked_test_subset([case])[1]))
    return inventory, manifest, identity


def test_v6_test_requires_main_only_and_reports_final_consistency(study, tmp_path, monkeypatch):
    case, cfg, _, native = study
    entry = _test_entry()
    with pytest.raises(ValueError, match='main-only'):
        entry.locked_cases(None, None, dict(config={**cfg, 'train': dict(main_only=False)}))

    torch.manual_seed(5)
    cfg['model'].update(dim=8, groups=1, heads=2, window_size=4, bridge_width=8, refine_width=4, flow_width=8)
    model = make_model(cfg).eval()
    stats = dict(mean=torch.zeros(16), std=torch.ones(16), state_mean=torch.zeros(16), state_std=torch.ones(16),
                 frame=torch.eye(15), form=torch.zeros_like(model.chart.form), observation_tolerance=1/255)
    model.set_band_statistics(stats)
    best = tmp_path / 'best.pt'
    inventory, manifest, identity = _inventory(tmp_path, cfg, case)
    torch.save(dict(config=cfg, format_version=6, evaluation_weights='ema', band_statistics=stats,
                    data_identity=identity, ema_model=model.state_dict(), epoch=2,
                    manifest_sha256=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                    history=[dict(epoch=2, psnr=32., ssim=.9, slice_count=1, pixel_count=560)]), best)
    with pytest.raises(ValueError, match='--main-only'):
        entry.run(best, inventory, manifest, tmp_path / 'invalid', 'cpu')

    monkeypatch.setattr(entry, 'TEST_EXTENT', (1, len(native), native.size * 16))
    monkeypatch.setattr(entry, 'load_extractors', lambda *args: (
        lambda x, y: (x-y).square().mean((1, 2, 3)), lambda x: (x.float().mean((1, 2, 3))[:, None],)))
    moments = mri_perceptual.FeatureMoments
    monkeypatch.setattr(mri_perceptual, 'FeatureMoments', lambda: moments(1))
    monkeypatch.setattr(mri_perceptual, 'frechet_distance', lambda *args: 0.)
    output = tmp_path / 'test15'
    report = entry.run(best, inventory, manifest, output, 'cpu', main_only=True)
    assert list(report['results']) == ['offline']
    assert report['main_only'] and not report['test_reselection']
    record = json.loads((output / 'offline' / 'test.json').read_text())
    assert record['tta_mode'] == 'none'
    metrics = report['results']['offline']
    assert metrics == record['metrics']
    assert metrics['observation_tolerance'] == pytest.approx(1/255)
    assert metrics['observation_blocks'] == native.size
    assert metrics['observation_max_excess'] == record['cases'][0]['observation_max_excess']
    assert metrics['observation_max_excess'] <= metrics['observation_roundoff']
