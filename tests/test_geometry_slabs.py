"""Depth-stratified TRAIN calibration through the paired uint16 loader."""
import json

import numpy as np
import pytest
import torch

from tools.mri_v3_preflight import flow_bank_diagnostics
from vemgsbm.mri_data import MRICase, PairedMRIPatchDataset, _train_memmap_manifest
from vemgsbm.mri_v2 import make_model
from vemgsbm.mri_v2_train import (_stratified_geometry_slabs, geometry_contract,
                                    prepare_train_geometry)


def _dataset(root, length=100):
    cases = []
    for name in ('beta', 'alpha'):
        indices = tuple(z + (name == 'beta' and z >= 13) for z in range(length))
        stems = tuple(map(str, indices))
        paths = tuple(root/name/stem for stem in stems)
        cases.append(MRICase(name, stems, paths, paths, indices, (4, 4), 16, 65535, 0,
                             'identical_rgb_to_gray', 4, fingerprint=name))
    manifest = _train_memmap_manifest(cases)
    (root/'manifest.json').write_text(json.dumps(manifest))
    rng = np.random.default_rng(93)
    for key, side in [('lr', 4), ('hr', 16)]:
        data = rng.integers(0, 65536, (2, length, side, side), dtype='<u2')
        data[:, :, 0, 0] = np.arange(length)
        data.tofile(root/manifest['files'][key])
    return PairedMRIPatchDataset(root, root, 'train', cases=cases, memmap_dir=root, augment=True,
                                 samples_per_epoch=123, patch_size=(7, 16, 16),
                                 return_base=False, require_full_plane=True)


def _config():
    return dict(base_interpolation='bicubic', data=dict(patch_size=[7, 16, 16]),
                sampling=dict(steps=2, solver='euler'), train=dict(seed=42, workers=0),
                model=dict(architecture='GeometricFlowSR25D', dim=8, heads=2, groups=1,
                           window_size=4, bridge_width=8, refine_width=4, tangent_dim=6,
                           flow_width=12, observation_model='bicubic4', observation_size=16,
                           detail_transport=True, pyramid_transport=True),
                geometry=dict(sites_per_case=64, edge_fraction=.5, slabs_per_case=3))


def test_case_local_depth_strata_preserve_real_contiguous_planes(tmp_path):
    ds = _dataset(tmp_path)
    ds.set_epoch(5)
    view = _stratified_geometry_slabs(ds, 3, 42)
    assert len(view) == 6 and not view.augment
    assert len(ds) == 123 and ds.epoch == 5 and ds.augment and ds._memmaps is None
    for i, case in enumerate(view.cases):
        z, = view._windows[i]
        k = i % 3
        assert k*100//3 <= z and z+7 <= (k+1)*100//3
        assert case.indices[z+6] == case.indices[z]+6
        item = view[i]
        for key in ('lr', 'hr'):
            torch.testing.assert_close(item[key][0, :, 0, 0]*65535, torch.arange(z, z+7).float())
    assert view._windows[:3] != view._windows[3:]
    assert _stratified_geometry_slabs(ds, 3, 43)._windows != view._windows
    # The same case keeps its placement even if another subject is omitted.
    ds.cases, ds._windows = ds.cases[:1], ds._windows[:1]
    assert _stratified_geometry_slabs(ds, 3, 42)._windows == view._windows[3:]


def test_train_calibration_counts_and_shared_whitening(tmp_path):
    ds, cfg = _dataset(tmp_path), _config()
    model = make_model(cfg)
    bank = prepare_train_geometry(model, ds, cfg, 'cpu', 'cohort')
    stats = bank['statistics']
    summary = flow_bank_diagnostics(bank, len(ds.cases))
    assert summary['sampled_slab_count'] == stats['sampled_slab_count'] == 6
    assert summary['sites'] == summary['regression_sites'] == 6*64
    assert stats['coefficient_count'] == 6*7*4*4
    assert stats['identity']['split'] == 'train'
    view = _stratified_geometry_slabs(ds, 3, 42)
    batch = next(iter(torch.utils.data.DataLoader(view, batch_size=6)))
    residual = (batch['hr'] - model.prepare_base(batch['lr'])).double()
    torch.testing.assert_close(stats['state_std'], residual.std(unbiased=False).float().expand(16))
    torch.testing.assert_close(stats['state_mean'], residual.mean().float().expand(16))
    assert ds.augment and len(ds) == 123 and len(ds.cases) == 2

    cfg['geometry']['slabs_per_case'] = 2
    assert geometry_contract(cfg, 'cohort') != bank['contract']
    del cfg['model']['pyramid_transport'], cfg['geometry']['slabs_per_case']
    legacy = prepare_train_geometry(make_model(cfg), ds, cfg, 'cpu', 'cohort')
    assert 'slab_sampling' not in legacy['contract']
    assert 'sampled_slab_count' not in legacy['statistics']
    assert legacy['statistics']['coefficient_count'] == 2*7*4*4
    assert flow_bank_diagnostics(legacy, 2)['sites'] == 2*64


def test_regression_subsampling_is_reproducible_across_workers(tmp_path):
    ds, cfg = _dataset(tmp_path), _config()
    # Exceed the regression cap with a small fixture by sampling with replacement.
    cfg['geometry']['sites_per_case'] = 9000
    serial = prepare_train_geometry(make_model(cfg), ds, cfg, 'cpu', 'cohort')
    cfg['train']['workers'] = 1
    parallel = prepare_train_geometry(make_model(cfg), ds, cfg, 'cpu', 'cohort')
    assert serial['contract'] == parallel['contract']
    for bank in (serial, parallel):
        assert bank['diagnostics']['sites'] == 54000
        assert bank['diagnostics']['regression_sites'] == 49152
    for key in ('mean', 'std', 'frame', 'form'):
        torch.testing.assert_close(serial['statistics'][key], parallel['statistics'][key])


def test_calibration_rejects_short_strata_and_non_train_data(tmp_path):
    ds, cfg = _dataset(tmp_path, length=19), _config()
    with pytest.raises(ValueError, match='contiguous TRAIN slab'):
        prepare_train_geometry(make_model(cfg), ds, cfg, 'cpu', 'cohort')
    ds.split = 'val'
    with pytest.raises(ValueError, match='Only TRAIN'):
        prepare_train_geometry(None, ds, cfg, 'cpu', 'cohort')
