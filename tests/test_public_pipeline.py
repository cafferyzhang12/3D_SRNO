"""Integration checks for the public x4 data and conditional flow."""
import gzip
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from tools.mri_public_prepare import prepare
from tools.mri_v3_preflight import prepare_config
from vemgsbm.datasets import training_data
from vemgsbm.mri_v2 import make_model, V2Objective
from vemgsbm.mri_v2_train import prepare_train_geometry, training_stage_config
from vemgsbm.public_observation import PlaneObservation
from vemgsbm.runtime import fingerprint

BASE = Path(__file__).resolve().parents[1]/'configs/mri_v6_geometric_flow.yaml'


@pytest.mark.parametrize('kind,n', [('bicubic4', 256), ('fourier4', 320)])
def test_observation_and_projection(kind, n):
    from scipy.signal import resample
    op = PlaneObservation(kind, n)
    torch.manual_seed(13)
    x = torch.rand(2, 3, n, n)
    x[:, :, :n//4] = 0.
    x[:, :, -n//4:] = 1.
    if kind == 'bicubic4':
        y = F.interpolate(x, scale_factor=.25, mode='bicubic', align_corners=False, antialias=True)
    else:
        y = torch.from_numpy(resample(resample(x.numpy(), n//4, axis=-1), n//4, axis=-2))
    torch.testing.assert_close(op.linear(x), y, atol=2.e-6, rtol=0)
    lr = y.clamp(0., 1.)
    torch.testing.assert_close(op.project(x, lr), x, atol=3.e-6, rtol=0)
    proposal = torch.rand_like(x).requires_grad_(True)
    result = op.project(proposal, lr)
    torch.testing.assert_close(op.downsample(result), lr, atol=3.e-6, rtol=0)
    result.square().mean().backward()
    assert torch.isfinite(proposal.grad).all() and proposal.grad.norm() > 0
    bounded = op.project_bounded(result, lr)
    assert bounded.min() >= 0 and bounded.max() <= 1
    assert (op.downsample(bounded)-lr).abs().mean() < (op.downsample(result.clamp(0, 1))-lr).abs().mean()
    with pytest.raises(ValueError, match='full XY'):
        op.linear(x[:, :, :n//2])


def test_fastmri_full_preparation_and_training_step(tmp_path, monkeypatch):
    raw, run, scratch, pairs = [tmp_path/key for key in ('raw', 'run', 'scratch', 'pairs')]
    run.mkdir()
    scratch.mkdir()
    rng = np.random.default_rng(10)
    for i in range(4):
        folder = raw/('singlecoil_train' if i < 3 else 'singlecoil_val')
        folder.mkdir(parents=True, exist_ok=True)
        with h5py.File(folder/f'scan{i}.h5', 'w') as f:
            f.attrs.update(acquisition='CORPD', patient_id=f'p{i}')
            f['reconstruction_esc'] = rng.random((7, 320, 320), dtype=np.float32)
    cfg = prepare('fastmri_knee', raw, pairs, scratch, run, BASE, workers=2)
    assert not cfg['data']['augment'] and 'test' not in cfg['data']
    assert 'initial_ema' not in cfg['train'] and cfg['train']['baseline_psnr'] == 0.
    assert cfg['benchmark']['inventory_sha256'] == fingerprint(run/'full_inventory.json.gz')
    monkeypatch.setenv('MRI_DATA_ROOT', str(pairs))
    cfg = prepare_config(scratch/'public.yaml', scratch/'dev.json.gz', scratch, run, run,
                         scratch/'train_geometry.pt')
    dev = scratch/'trainval_inventory.json.gz'
    with gzip.open(dev, 'rt') as f:
        assert set(json.load(f)['splits']) == {'train', 'val'}
    train, _, digest, identity = training_data(cfg, dev, return_base=False)
    assert {r['split'] for r in identity} == {'train', 'val'}
    assert len(train.cases) == 2 and train.cases[0].bits == 16
    second = training_stage_config(cfg, 2)
    assert second['train']['patch_size'] == [5, 320, 320]
    assert training_data(second, dev, return_base=False)[0][0]['hr'].shape == (1, 5, 320, 320)
    cfg['model'].update(dim=8, heads=2, groups=1, window_sizes=[4], use_overlap=[False],
                        window_size=4, bridge_width=8, refine_width=4, flow_width=8, gradient_checkpointing=False)
    cfg['train']['workers'] = 0
    model = make_model(cfg)
    bank = prepare_train_geometry(model, train, cfg, 'cpu', digest)
    model.set_band_statistics(bank['statistics'])
    assert bank['diagnostics']['observation']['operator'] == 'fourier4'
    batch = train[0]
    lr, hr = (batch[k].unsqueeze(0) for k in ('lr', 'hr'))
    assert (model.observation.downsample(hr) - lr).abs().max() < 1.e-5
    losses = V2Objective(model.train(), cfg)(lr, hr)
    assert losses['dc_violation'] < 2.e-5
    losses['loss'].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)
