"""A fresh public run may change the objective, but must keep the same cohort."""
from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import yaml

from tools.mri_pack_memmap import pack_train_memmap
from tools.mri_public_prepare import experiment, save_inventory
from tools.mri_public_reuse import apply_recipe, main, reuse
from tools.mri_v3_preflight import prepare_config
from vemgsbm.datasets import index_mri_data, training_data
from vemgsbm.runtime import fingerprint


BASE = Path(__file__).resolve().parents[1]/'configs/mri_v6_geometric_flow.yaml'


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    previous, pairs, run, scratch = (tmp_path/k for k in ('previous', 'pairs', 'run', 'scratch'))
    previous.mkdir()
    monkeypatch.setenv('MRI_DATA_ROOT', str(pairs))
    cfg = experiment('ixi_t2', BASE, pairs, previous, previous, workers=2)
    data = cfg['data']
    held_out = data.pop('test')
    # No TEST files or old checkpoints are required to prepare TRAIN/VAL.
    for split in ('train', 'val'):
        for kind, side in (('lq', 64), ('hq', 256)):
            directory = pairs/split/kind/(split + '_subject')
            directory.mkdir(parents=True)
            for i in range(100):
                Image.fromarray(np.full((side, side), i, dtype=np.uint16)).save(directory/f'{i:04d}.png')
    cases = index_mri_data(data)
    receipt = pack_train_memmap(cases['train'], data['memmap_dir'], workers=1, verify_slices=2)
    cfg['train'].update(memmap_manifest_sha256=receipt['manifest_sha256'],
                        initial_ema='never-read.pt', initial_sha256='f'*64,
                        geometry_cache=str(previous/'train_geometry.pt'))
    cases['test'] = [replace(cases['val'][0], id='test_subject')]
    full = previous/'full_inventory.json.gz'
    save_inventory(full, dict(data, test=held_out), cases)
    cfg['benchmark']['inventory_sha256'] = fingerprint(full)
    protocol = dict(**cfg['benchmark'], observation='bicubic4', hr_width=256, lr_width=64,
                    source_sha256='a'*64, synthstrip_sha256='b'*64, normalization='retained volume min-max',
                    preprocessing=['N4ITK', 'SynthStrip v1', 'central 100 axial slices'],
                    splits={k: dict(cases=1, slices=100, subjects_or_scan_groups=1) for k in cases})
    cohorts = {k: [dict(id=c.id, subject_id=c.id, shape=[100, 256, 256], subject_source='ixi_id')
                   for c in group] for k, group in cases.items()}
    (previous/'cohorts.json').write_text(json.dumps(cohorts))
    (previous/'protocol.json').write_text(json.dumps(protocol))
    (previous/'formal.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    (previous/'train_geometry.pt').write_bytes(b'old geometry')
    recipe = BASE.with_name('mri_ixi_detail_transport.yaml')
    return dict(previous=previous, run=run, scratch=scratch, recipe=recipe)


def test_reuse_frozen_inventory_and_prepare_fresh_geometry(frozen):
    previous, run, scratch = (frozen[k] for k in ('previous', 'run', 'scratch'))
    original = yaml.safe_load((previous/'formal.yaml').read_bytes())
    changes = yaml.safe_load(frozen['recipe'].read_bytes())
    main([part for key, path in frozen.items() for part in ('--' + key, str(path))])
    for name in ('full_inventory.json.gz', 'protocol.json', 'cohorts.json'):
        assert (run/name).read_bytes() == (previous/name).read_bytes()
    cfg = prepare_config(scratch/'public.yaml', scratch/'dev.json.gz', scratch, run, run,
                         scratch/'train_geometry.pt')
    dev = scratch/'trainval_inventory.json.gz'
    with gzip.open(dev) as stream:
        inventory = json.load(stream)
    assert set(inventory['splits']) == {'train', 'val'} and 'test' not in inventory['data']
    assert original['data'] == cfg['data'] and original['benchmark'] == cfg['benchmark']
    assert cfg['run_dir'] == str(run) and cfg['train']['geometry_cache'] == str(scratch/'train_geometry.pt')
    assert not (scratch/'train_geometry.pt').exists() and not {'initial_ema', 'initial_sha256'} & cfg['train'].keys()
    assert cfg['model']['detail_transport'] is True
    assert cfg['detail_loss'] == changes['detail_loss']
    for key in ('model', 'geometry', 'flow_loss', 'loss'):
        assert cfg[key] == {**original[key], **changes[key]}
    stage2 = original['train']['stage2']
    assert cfg['train']['stage2'] == dict(stage2, loss={**stage2['loss'], **changes['train']['stage2']['loss']})
    train, _, _, identity = training_data(cfg, dev, return_base=False)
    assert {row['split'] for row in identity} == {'train', 'val'}
    assert train[0]['hr'].shape == (1, 7, 256, 256)


@pytest.mark.parametrize('changes', [
    {'data': {'test': {}}}, {'benchmark': {'name': 'other'}}, {'model': {'architecture': 'other'}},
    {'model': {'observation_size': 128}}, {'sampling': {'steps': 3}}, {'evaluation': {'patch_size': [1]}},
    {'train': {'initial_ema': 'old.pt'}}, {'train': {'selection_metric': 'psnr'}},
    {'train': {'stage2': {'epochs': 20}}}, {'train': {'stage2': {'loss': None}}},
    {'train.stage2.loss': {'grad_l1': 1}}, {'flow_loss': {'hf_nmse': float('nan')}},
    {'model': {'detail_transport': 1}}, {'geometry': {'edge_fraction': 2}},
    {'detail_loss': {'correction': False}}, {'loss': {'texture_contrast': -1}},
])
def test_recipe_cannot_change_protocol_or_pass_invalid_values(changes):
    with pytest.raises(ValueError):
        apply_recipe({}, changes)


def test_reuse_rejects_stale_artifacts_and_changed_inputs(frozen):
    previous, scratch = frozen['previous'], frozen['scratch']
    scratch.mkdir()
    geometry = scratch/'train_geometry.pt'
    geometry.write_bytes(b'stale geometry')
    with pytest.raises(FileExistsError, match='train_geometry'):
        reuse(**frozen)
    geometry.unlink()
    selected = previous/'selected.json'
    selected.write_text(json.dumps(dict(formal_sha256='0'*64)))
    with pytest.raises(ValueError, match='formal.yaml SHA'):
        reuse(**frozen)
    selected.write_text(json.dumps(dict(formal_sha256=fingerprint(previous/'formal.yaml'))))
    inventory = previous/'full_inventory.json.gz'
    compressed = inventory.read_bytes()
    inventory.write_bytes(gzip.compress(gzip.decompress(compressed), mtime=1))
    with pytest.raises(ValueError, match='inventory SHA'):
        reuse(**frozen)
    inventory.write_bytes(compressed)
    cohorts = previous/'cohorts.json'
    original = cohorts.read_bytes()
    cohorts.write_bytes(original.replace(b'val_subject', b'train_subject'))
    with pytest.raises(ValueError, match='cohort'):
        reuse(**frozen)
    cohorts.write_bytes(original)
    cache = previous/'train_cache'/'train_hr.uint16.bin'
    with cache.open('r+b') as stream:
        stream.write(b'xx')
    with pytest.raises(ValueError, match='memmap differs'):
        reuse(**frozen)
    frame = previous.parent/'pairs'/'val'/'hq'/'val_subject'/'0000.png'
    with frame.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='val PNG identity'):
        reuse(**frozen)
    assert not (scratch/'public.yaml').exists() and not frozen['run'].exists()
