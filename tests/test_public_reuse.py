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
PYRAMID = BASE.with_name('mri_ixi_pyramid.yaml')
PHASE = BASE.with_name('mri_ixi_phase.yaml')
RIDGE = BASE.with_name('mri_ixi_ridge.yaml')
WEAVE = BASE.with_name('mri_ixi_weave.yaml')
PHASE_WEIGHTS = ('fine_nmse', 'phase_gradient', 'texture_energy', 'dc_excess')
RIDGE_WEIGHTS = ('ridge_vector', 'ridge_alignment', 'ridge_detail')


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


def test_pyramid_reuses_original_cache_but_compares_with_detail(frozen):
    with pytest.raises(ValueError, match='detail transport run'):
        reuse(**dict(frozen, recipe=PYRAMID), profile='pyramid')
    detail_run = frozen['run']
    detail = reuse(**frozen)
    (detail_run/'formal.yaml').write_text(yaml.safe_dump(detail))
    (detail_run/'history.json').write_text('{}')
    run, scratch = detail_run.parent/'pyramid', detail_run.parent/'pyramid_scratch'
    args = dict(previous=detail_run, run=run, scratch=scratch, recipe=PYRAMID)
    with pytest.raises(ValueError, match='Missing previous report'):
        reuse(**args, profile='pyramid')
    (detail_run/'test').mkdir()
    (detail_run/'test/test.json').write_text('{}')
    main(['--profile', 'pyramid'] + [part for k, path in args.items() for part in ('--' + k, str(path))])
    cfg = prepare_config(scratch/'public.yaml', scratch/'dev.json.gz', scratch, run, run,
                         scratch/'train_geometry.pt')
    changes = yaml.safe_load(PYRAMID.read_bytes())
    assert cfg['data'] == detail['data']
    assert Path(cfg['data']['memmap_dir']) == frozen['previous']/'train_cache'
    assert cfg['benchmark'] == detail['benchmark']
    assert cfg['train']['geometry_cache'] == str(scratch/'train_geometry.pt')
    assert not {'initial_ema', 'initial_sha256'} & cfg['train'].keys()
    assert cfg['train']['epochs'] == cfg['train']['schedule_epochs'] == changes['train']['epochs']
    assert cfg['train']['stage2']['epochs'] == changes['train']['stage2']['epochs']
    assert cfg['train']['ema_decay'] == changes['train']['ema_decay']
    assert cfg['train']['stage2']['learning_rate'] == changes['train']['stage2']['learning_rate']
    assert cfg['model']['detail_transport'] is cfg['model']['pyramid_transport'] is True
    assert cfg['geometry']['slabs_per_case'] == changes['geometry']['slabs_per_case']
    assert cfg['detail_loss'] == {**detail['detail_loss'], **changes['detail_loss']}
    assert (run/'full_inventory.json.gz').read_bytes() == (frozen['previous']/'full_inventory.json.gz').read_bytes()
    with gzip.open(scratch/'trainval_inventory.json.gz') as stream:
        assert set(json.load(stream)['splits']) == {'train', 'val'}


def test_phase_requires_pyramid_and_reuses_only_frozen_data(frozen):
    original = frozen['previous']
    detail = frozen['run']
    pyramid, run, scratch = (original.parent/name for name in ('pyramid', 'phase', 'phase_scratch'))
    detail_cfg = reuse(**frozen)
    (detail/'formal.yaml').write_text(yaml.safe_dump(detail_cfg))
    (detail/'history.json').write_text('{}')
    (detail/'test').mkdir()
    (detail/'test/test.json').write_text('{}')
    args = dict(previous=pyramid, run=run, scratch=scratch, recipe=PHASE)
    with pytest.raises(ValueError, match='pyramid transport'):
        reuse(**dict(args, previous=detail), profile='phase')
    prior = reuse(detail, pyramid, original.parent/'pyramid_scratch', PYRAMID, profile='pyramid')
    (pyramid/'formal.yaml').write_text(yaml.safe_dump(prior))
    # Only the comparison step may consume the scores. No prior weights are present.
    (pyramid/'history.json').write_text('do not read')
    with pytest.raises(ValueError, match='Missing previous report'):
        reuse(**args, profile='phase')
    (pyramid/'test').mkdir()
    (pyramid/'test/test.json').write_text('do not read')
    main(['--profile', 'phase'] + [part for k, path in args.items() for part in ('--' + k, str(path))])
    cfg = prepare_config(scratch/'public.yaml', scratch/'dev.json.gz', scratch, run, run,
                         scratch/'train_geometry.pt')
    for name in ('full_inventory.json.gz', 'protocol.json', 'cohorts.json'):
        assert (run/name).read_bytes() == (original/name).read_bytes()
    assert cfg['data'] == prior['data'] and Path(cfg['data']['memmap_dir']) == original/'train_cache'
    assert cfg['benchmark'] == prior['benchmark'] and 'test' not in cfg['data']
    assert cfg['run_dir'] == str(run) and cfg['train']['geometry_cache'] == str(scratch/'train_geometry.pt')
    assert not {'initial_ema', 'initial_sha256'} & cfg['train'].keys()
    assert all(cfg['model'][key] is True for key in ('detail_transport', 'pyramid_transport', 'phase_transport'))
    changes = yaml.safe_load(PHASE.read_bytes())
    assert cfg['train'] == {**prior['train'], **changes['train'], 'geometry_cache': str(scratch/'train_geometry.pt')}
    assert cfg['detail_loss'] == {**prior['detail_loss'], **changes['detail_loss']}
    assert all(cfg['detail_loss'][key] > 0 for key in PHASE_WEIGHTS)
    (run/'formal.yaml').write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match='pyramid transport run'):
        reuse(run, original.parent/'another', original.parent/'another_scratch', PHASE, profile='phase')


@pytest.mark.parametrize('key', PHASE_WEIGHTS)
def test_phase_requires_every_positive_weight(key):
    changes = dict(model=dict(phase_transport=True), detail_loss=dict.fromkeys(PHASE_WEIGHTS, 1.0))
    for invalid in (0, -1, True, float('nan'), float('inf'), '1', None):
        changes['detail_loss'][key] = invalid
        with pytest.raises(ValueError, match=key):
            apply_recipe(yaml.safe_load(PYRAMID.read_bytes()), changes, profile='phase')
    del changes['detail_loss'][key]
    with pytest.raises(ValueError, match='phase loss weights'):
        apply_recipe(yaml.safe_load(PYRAMID.read_bytes()), changes, profile='phase')


def test_phase_opt_in_and_inheritance():
    changes = dict(model=dict(phase_transport=True), detail_loss=dict.fromkeys(PHASE_WEIGHTS, 1.0))
    cfg = yaml.safe_load(PYRAMID.read_bytes())
    with pytest.raises(ValueError, match='requires pyramid'):
        apply_recipe({}, changes, profile='phase')
    with pytest.raises(ValueError, match='profile'):
        apply_recipe(cfg, changes, profile='pyramid')
    with pytest.raises(ValueError, match='profile'):
        apply_recipe(cfg, yaml.safe_load(PYRAMID.read_bytes()), profile='phase')
    with pytest.raises(ValueError, match='Forbidden recipe key'):
        apply_recipe(cfg, dict(sampling=dict(steps=4), **changes), profile='phase')
    apply_recipe(cfg, changes, profile='phase')
    assert cfg['model']['phase_transport'] is True
    with pytest.raises(ValueError, match='profile'):
        apply_recipe(cfg, yaml.safe_load(PYRAMID.read_bytes()), profile='pyramid')


@pytest.mark.parametrize('profile,recipe_path,parent', [
    ('ridge', RIDGE, PHASE), ('weave', WEAVE, RIDGE),
])
def test_new_readout_requires_completed_parent_and_keeps_frozen_data(frozen, profile, recipe_path, parent):
    previous, run, scratch = (frozen[k] for k in ('previous', 'run', 'scratch'))
    formal = previous/'formal.yaml'
    prior = yaml.safe_load(formal.read_bytes())
    for recipe in (frozen['recipe'], PYRAMID):
        apply_recipe(prior, yaml.safe_load(recipe.read_bytes()))
    if profile == 'weave':
        apply_recipe(prior, yaml.safe_load(PHASE.read_bytes()))
    formal.write_text(yaml.safe_dump(prior))
    args = dict(frozen, recipe=recipe_path, profile=profile)
    with pytest.raises(ValueError, match='(phase|ridge) transport run'):
        reuse(**args)
    apply_recipe(prior, yaml.safe_load(parent.read_bytes()))
    formal.write_text(yaml.safe_dump(prior))
    (previous/'history.json').write_text('do not read')
    with pytest.raises(ValueError, match='Missing previous report'):
        reuse(**args)
    (previous/'test').mkdir()
    (previous/'test/test.json').write_text('do not read')
    cfg = reuse(**args)
    changes = yaml.safe_load(recipe_path.read_bytes())
    assert cfg['data'] == prior['data'] and 'test' not in cfg['data']
    assert cfg['benchmark'] == prior['benchmark']
    assert (run/'full_inventory.json.gz').read_bytes() == (previous/'full_inventory.json.gz').read_bytes()
    assert cfg['train']['geometry_cache'] == str(scratch/'train_geometry.pt')
    assert not {'initial_ema', 'initial_sha256'} & cfg['train'].keys()
    assert cfg['train']['epochs'] == cfg['train']['schedule_epochs'] == 16
    assert cfg['train']['stage2']['epochs'] == 8 and cfg['train']['main_only'] is True
    assert cfg['model'] == {**prior['model'], profile+'_transport': True}
    assert cfg['detail_loss'] == {**prior['detail_loss'], **changes['detail_loss']}
    assert all(cfg['detail_loss'][key] > 0 for key in RIDGE_WEIGHTS + PHASE_WEIGHTS)


@pytest.mark.parametrize('arm', list('ABCDE'))
def test_loom_keeps_weave_protocol_and_budget(frozen, arm):
    previous = frozen['previous']
    formal = previous/'formal.yaml'
    prior = yaml.safe_load(formal.read_bytes())
    for recipe in (frozen['recipe'], PYRAMID, PHASE, RIDGE, WEAVE):
        apply_recipe(prior, yaml.safe_load(recipe.read_bytes()))
    formal.write_text(yaml.safe_dump(prior))
    (previous/'history.json').write_text('do not read')
    (previous/'test').mkdir()
    (previous/'test/test.json').write_text('do not read')
    cfg = reuse(**dict(frozen, recipe=BASE.with_name('mri_ixi_loom.yaml'), profile='loom', arm=arm))
    assert cfg['data'] == prior['data'] and cfg['benchmark'] == prior['benchmark']
    assert cfg['model'] == dict(prior['model'], loom_arm=arm)
    assert (cfg['flow_loss']['flow_matching'] == 0) == (arm in 'DE')
    assert cfg['train']['epochs'] == 16 and cfg['train']['stage2']['epochs'] == 8
    assert 'initial_ema' not in cfg['train']


@pytest.mark.parametrize('key', RIDGE_WEIGHTS)
def test_ridge_requires_every_positive_weight(key):
    changes = dict(model=dict(ridge_transport=True), detail_loss=dict.fromkeys(RIDGE_WEIGHTS, 1.0))
    model = dict(detail_transport=True, pyramid_transport=True, phase_transport=True)
    for invalid in (0, -1, True, float('nan'), float('inf'), '1', None):
        changes['detail_loss'][key] = invalid
        with pytest.raises(ValueError, match=key):
            apply_recipe(dict(model=model.copy()), changes, profile='ridge')
    del changes['detail_loss'][key]
    with pytest.raises(ValueError, match='ridge loss weights'):
        apply_recipe(dict(model=model), changes, profile='ridge')


def test_ridge_prohibits_mixed_or_downgraded_profiles():
    model = dict(detail_transport=True, pyramid_transport=True, phase_transport=True)
    changes = dict(model=dict(ridge_transport=True), detail_loss=dict.fromkeys(RIDGE_WEIGHTS, 1.0),
                   train=dict(flow_lr_multiplier=1.2))
    changes['detail_loss']['texture_energy'] = 0.01
    for flag in (False, 1, 'true', None):
        with pytest.raises(ValueError, match='profile'):
            apply_recipe(dict(model=model), dict(changes, model=dict(ridge_transport=flag)), profile='ridge')
    for key in model:
        with pytest.raises(ValueError, match='phase transport run'):
            apply_recipe(dict(model={**model, key: False}), changes, profile='ridge')
        with pytest.raises(ValueError, match='Forbidden recipe key'):
            apply_recipe(dict(model=model.copy()), dict(changes, model={key: True, 'ridge_transport': True}))
    with pytest.raises(ValueError, match='profile'):
        apply_recipe(dict(model=model), changes, profile='phase')
    with pytest.raises(ValueError, match='profile'):
        apply_recipe(dict(model=model), yaml.safe_load(PHASE.read_bytes()), profile='ridge')
    with pytest.raises(ValueError, match='Forbidden recipe key'):
        apply_recipe(dict(model=model.copy()), dict(changes, train=dict(initial_ema='old.pt')), profile='ridge')
    cfg = dict(model=model)
    apply_recipe(cfg, changes, profile='ridge')
    assert cfg['train']['flow_lr_multiplier'] == 1.2
    assert cfg['detail_loss']['texture_energy'] == 0.01
    with pytest.raises(ValueError, match='profile'):
        apply_recipe(cfg, yaml.safe_load(PHASE.read_bytes()), profile='phase')
    with pytest.raises(ValueError, match='phase transport run'):
        apply_recipe(cfg, changes, profile='ridge')


@pytest.mark.parametrize('field,value', [
    ('model.pyramid_transport', 1), ('model.flow_width', 1.5), ('geometry.slabs_per_case', 0),
    ('train.epochs', True), ('train.schedule_epochs', 0), ('train.stage2.epochs', 1.5),
    ('train.learning_rate', 0.), ('train.ema_decay', 1.), ('train.flow_lr_multiplier', -1.),
    ('train.initial_ema', 'old.pt'), ('train.selection_metric', 'psnr'), ('data.scale', 2),
    ('detail_loss.tissue_nmse', 0.), ('detail_loss.z_nmse', float('inf')),
])
def test_pyramid_recipe_checks_schedule_and_preserves_protocol(field, value):
    changes = yaml.safe_load(PYRAMID.read_bytes())
    keys = field.split('.')
    target = changes
    for key in keys[:-1]:
        target = target.setdefault(key, {})
    target[keys[-1]] = value
    with pytest.raises(ValueError):
        apply_recipe({}, changes, profile='pyramid')


def test_pyramid_profile_requires_explicit_opt_in():
    changes = yaml.safe_load(PYRAMID.read_bytes())
    with pytest.raises(ValueError, match='profile'):
        apply_recipe({}, changes, profile='detail')
    with pytest.raises(ValueError, match='profile'):
        apply_recipe({}, {'model': {'detail_transport': True}}, profile='pyramid')
    with pytest.raises(ValueError, match='profile'):
        apply_recipe(changes, {'model': {'detail_transport': True}}, profile='detail')
    del changes['model']['detail_transport']
    with pytest.raises(ValueError, match='requires detail'):
        apply_recipe({}, changes)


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
