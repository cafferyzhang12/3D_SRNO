"""Exercise the three-rank geometric flow gate without a GPU or a live scheduler."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess

import pytest
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
PROBE = runpy.run_path(str(ROOT / 'tools/mri_v3_preflight.py'))
DEVICES = ('0', '1', '2')


def config():
    return yaml.safe_load((ROOT / 'configs/mri_v6_geometric_flow.yaml').read_text(encoding='utf-8'))


def test_trainval_inventory_matches_configured_mri_data_root(tmp_path, monkeypatch):
    cfg = config()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('MRI_DATA_ROOT', str(tmp_path / 'data/MRI_SR'))
    cache = Path(cfg['data']['memmap_dir'])
    cache.mkdir(parents=True)
    manifest = dict(manifest_sha256=cfg['train']['memmap_manifest_sha256'], pair_count=2, sizes={})
    (cache / 'manifest.json').write_text(json.dumps(manifest))
    data = cfg['data']
    splits = {'train': [dict(id='a')], 'val': [dict(id='b')]}
    for split in splits:
        for key, path in data[split].items():
            Path(path).mkdir(parents=True)
            data[split][key] = str(Path(path).resolve())
    inventory = tmp_path / 'inventory.gz'
    with gzip.open(inventory, 'wt') as stream:
        json.dump(dict(version=1, data=data, splits=splits), stream)
    args = (ROOT / 'configs/mri_v6_geometric_flow.yaml', inventory, tmp_path,
            tmp_path/'run', tmp_path/'weights', tmp_path/'train_geometry.pt')
    assert PROBE['prepare_config'](*args)['data']['train'] == data['train']
    monkeypatch.setenv('MRI_DATA_ROOT', str(tmp_path))
    with pytest.raises(ValueError, match='MRI_DATA_ROOT'):
        PROBE['prepare_config'](*args)


@pytest.mark.parametrize('failures', [0, 1, 2])
def test_first_safe_three_rank_batch_and_whole_val(tmp_path, monkeypatch, failures):
    cfg = config()
    monkeypatch.setenv('SLURM_JOB_ID', '1234')
    calls = []
    sizes = ((32, 24, 16), (8, 6, 4))

    def trial(batch, mode, tag, device=None, *, stage, measure_val):
        assert device is None and measure_val == (stage == 1)
        calls.append((stage, batch))
        if sizes[stage-1].index(batch) < failures:
            if stage == 2:
                return None  # OOM
            reserved = 69
        else:
            reserved = 68
        return cfg, dict(batch_size=batch, checkpointing=mode, wall_ms=1000,
                         patches_per_second=batch*3, peak_reserved=reserved*2**30,
                         peak_allocated=55*2**30,
                         validation_smoke=dict(seconds=11., slice_count=595)
                         if measure_val and reserved <= 68 else None)

    PROBE['progressive_preflight'](cfg, tmp_path, DEVICES, trial)
    profile = json.loads((tmp_path / 'selected.json').read_text())
    formal = (tmp_path / 'formal.yaml').read_bytes()
    train = yaml.safe_load(formal)['train']
    assert profile['formal_sha256'] == hashlib.sha256(formal).hexdigest()
    assert profile['architecture'] == 'GeometricFlowSR25D'
    assert profile['world_size'] == 3 and profile['main_only']
    assert profile['validation_smoke']['slice_count'] == 595 and profile['validation_count'] == 11
    assert calls == [(stage, batch) for stage, sequence in enumerate(sizes, 1)
                     for batch in sequence[:failures+1]]
    for i, plan in enumerate((train, train['stage2'])):
        assert plan['batch_size'] == sizes[i][failures]
        assert plan['samples_per_epoch'] == (147456, 36864)[i]
        assert plan['epochs'] == (12, 6)[i]
        assert plan['samples_per_epoch'] % (3*plan['batch_size']) == 0
        assert profile['stages'][i]['training_steps'] == plan['epochs']*(1536, 2048, 3072)[failures]


def test_gate_does_not_publish_on_failure(tmp_path):
    cfg = config()
    gate = PROBE['progressive_preflight']

    def oom(*args, **kwargs):
        return None

    with pytest.raises(ValueError, match='device count'):
        gate(cfg, tmp_path, DEVICES[:2], oom)
    with pytest.raises(RuntimeError, match='68 GiB'):
        gate(cfg, tmp_path, DEVICES, oom)
    with pytest.raises(RuntimeError, match='whole-VAL'):
        gate(cfg, tmp_path, DEVICES, lambda *a, **kw: (cfg, dict(peak_reserved=0, validation_smoke=None)))
    cfg['train']['main_only'] = False
    with pytest.raises(ValueError, match='main-only'):
        gate(cfg, tmp_path, DEVICES, oom)
    assert not (tmp_path / 'formal.yaml').exists() and not (tmp_path / 'selected.json').exists()


def pyramid_config():
    cfg = config()
    cfg['benchmark'] = dict(name='ixi_t2')
    cfg['model'].update(detail_transport=True, pyramid_transport=True, flow_width=64)
    cfg['train'].update(epochs=16, schedule_epochs=16, samples_per_epoch=73728, val_every_epochs=4)
    cfg['train']['stage2'].update(epochs=8, patch_size=[5, 256, 256], batch_size=32,
                                  gradient_checkpointing=3, refinement_chunk=8)
    return cfg


def ridge_config():
    cfg = pyramid_config()
    cfg['model'].update(phase_transport=True, ridge_transport=True,
                        observation_model='bicubic4', observation_size=256)
    cfg['train']['require_full_plane'] = True
    cfg['evaluation']['patch_size'] = [5, 256, 256]
    return cfg


@pytest.mark.parametrize('phase,first,second,expected', [
    (False, [(2, 68)], [(1, 59)], (2, 1)),  # near target, no extra compile
    (False, [(2, 66)], [(1, 58), ('refinement_only', 68)], (2, 'refinement_only')),
    (False, [(2, 66)], [(1, 55), ('refinement_only', 69)], (2, 1)),
    (False, [(2, 65)], [(1, 54), ('refinement_only', None)], (2, 1)),
    (False, [(2, 65)], [(1, 54), ('refinement_only', 64)], (2, 1)),  # slower despite fitting
    (False, [(2, 69), (3, 56)], [(1, None), (2, 57)], (3, 2)),
    (False, [(2, None), (3, 60)], [(1, 69), (2, None), (3, 44)], (3, 3)),
    (False, [(2, None), (3, 69), (4, 62)], [(1, 69), (2, None), (3, 70), (4, 52)], (4, 4)),
    (True, [(2, 68)], [(1, 60)], (2, 1)),
    (True, [(2, 69), (3, 61)], [(1, 59), ('refinement_only', 67)], (3, 'refinement_only')),
    (True, [(2, None), (3, 63)], [(1, 59), ('refinement_only', None)], (3, 1)),
    (True, [(2, 69), (3, None), (4, 59)], [(1, 59), ('refinement_only', 69)], (4, 1)),
    (True, [(2, 70), (3, 63)], [(1, 58), ('refinement_only', 64)], (3, 1)),
    (True, [(2, None), (3, 69), (4, None), (5, 61)],
     [(1, 69), (2, None), (3, None), (4, 69), (5, None), (True, 49)], (5, True)),
])
def test_pyramid_checkpoint_search_keeps_batch_and_selected_val(tmp_path, monkeypatch, phase, first, second, expected):
    monkeypatch.setenv('SLURM_JOB_ID', '1234')
    cfg = pyramid_config()
    if phase:
        cfg['model']['phase_transport'] = True
    calls = []
    probes = [(stage, mode, reserved) for stage, sequence in enumerate((first, second), 1)
              for mode, reserved in sequence]

    def trial(batch, mode, tag, device=None, *, stage, measure_val):
        assert device is None and batch == 32 and measure_val == (stage == 1)
        expected_stage, expected_mode, reserved = probes[len(calls)]
        assert (stage, mode) == (expected_stage, expected_mode)
        assert type(mode) is type(expected_mode)
        assert tag not in calls
        calls.append(tag)
        if reserved is None:
            return None
        ms = 1000
        if mode == 'refinement_only':
            ms = 1100 if reserved == 64 else 900
        # Deliberately provide VAL even if its peak disqualifies a trial.
        smoke = dict(seconds=400+mode, slice_count=11500) if measure_val else None
        return cfg, dict(batch_size=batch, checkpointing=mode, wall_ms=ms, patches_per_second=96000/ms,
                         peak_reserved=reserved*2**30, peak_allocated=(reserved-4)*2**30,
                         validation_smoke=smoke)

    PROBE['progressive_preflight'](cfg, tmp_path, DEVICES, trial)
    assert len(calls) == len(probes)
    profile = json.loads((tmp_path/'selected.json').read_bytes())
    formal = (tmp_path/'formal.yaml').read_bytes()
    selected = yaml.safe_load(formal)
    train = selected['train']
    assert selected['model'].get('phase_transport', False) is phase
    assert train['epochs'] + train['stage2']['epochs'] == 24
    assert profile['formal_sha256'] == hashlib.sha256(formal).hexdigest()
    assert (selected['model']['gradient_checkpointing'], train['stage2']['gradient_checkpointing']) == expected
    assert train['batch_size'] == train['stage2']['batch_size'] == 32
    assert [stage['training_steps'] for stage in profile['stages']] == [12288, 3072]
    assert profile['validation_count'] == 13 and profile['validation_seconds'] == 400+expected[0]
    assert profile['validation_smoke'] == profile['stages'][0]['validation_smoke']
    assert tuple(stage['checkpointing'] for stage in profile['stages']) == expected
    for stage in profile['stages']:
        assert all(c['peak_reserved'] <= 68*2**30 for c in stage['candidates'])
        assert stage['patches_per_second'] == max(c['patches_per_second'] for c in stage['candidates'])


def test_pyramid_gate_refuses_smaller_batches_or_accumulation(tmp_path):
    cfg = pyramid_config()
    attempts = []

    def oom(batch, mode, tag, **kwargs):
        attempts.append((batch, mode))
        return None

    with pytest.raises(RuntimeError, match='68 GiB'):
        PROBE['progressive_preflight'](cfg, tmp_path, DEVICES, oom)
    assert attempts == [(32, 2), (32, 3), (32, 4)]
    cfg['train']['stage2']['accumulation_steps'] = 2
    with pytest.raises(ValueError, match='optimizer update'):
        PROBE['progressive_preflight'](cfg, tmp_path, DEVICES, oom)
    assert not (tmp_path/'formal.yaml').exists() and not (tmp_path/'selected.json').exists()


def test_phase_gate_rejects_invalid_profile_and_propagates_non_memory_errors(tmp_path):
    cfg = config()
    cfg['model']['phase_transport'] = True
    with pytest.raises(ValueError, match='pyramid_transport'):
        PROBE['required_gpus'](cfg)
    cfg = pyramid_config()
    cfg['model']['phase_transport'] = True
    attempts = []

    def trial(batch, mode, tag, **kwargs):
        attempts.append((batch, mode))
        if mode == 3:
            raise RuntimeError('Missing phase supervision')
        return None

    with pytest.raises(RuntimeError, match='phase supervision'):
        PROBE['progressive_preflight'](cfg, tmp_path, DEVICES, trial)
    assert attempts == [(32, 2), (32, 3)]
    assert not (tmp_path/'formal.yaml').exists() and not (tmp_path/'selected.json').exists()


@pytest.mark.parametrize('section,key,value', [
    ('model', 'ridge_transport', 1), ('model', 'phase_transport', False),
    ('model', 'pyramid_transport', False), ('model', 'detail_transport', False),
    ('model', 'observation_model', 'fourier4'), ('model', 'observation_size', 320),
    ('train', 'require_full_plane', False), ('benchmark', 'name', 'fastmri_knee'),
    ('data', 'scale', 2), ('data', 'patch_size', [7, 128, 128]),
    ('stage2', 'patch_size', [5, 128, 128]), ('evaluation', 'patch_size', [5, 128, 128]),
])
def test_ridge_requires_ixi_and_all_parent_transports(section, key, value):
    cfg = ridge_config()
    assert PROBE['required_gpus'](cfg) == 3
    (cfg['train'] if section == 'stage2' else cfg)[section][key] = value
    with pytest.raises(ValueError, match='transport'):
        PROBE['required_gpus'](cfg)


@pytest.mark.parametrize('weave', [False, True])
@pytest.mark.parametrize('first_peak,extra_peak,extra_rate,expected', [
    (53.86, 61.58, 100., 'refinement_only'),
    (59, 68, 99., 'refinement_only'),  # saved activations win a 1% throughput tie
    (59, 68, 98.9, 1),
    (59, 68.01, 110., 1),
    (59, None, None, 1),  # OOM on the optional probe
    (59.01, None, None, 1),  # insufficient headroom to try
])
def test_ridge_checkpoint_search_keeps_full_planes_and_batch(tmp_path, monkeypatch, first_peak,
                                                            extra_peak, extra_rate, expected, weave):
    monkeypatch.setenv('SLURM_JOB_ID', '1234')
    cfg = ridge_config()
    if weave:
        cfg['model']['weave_transport'] = True
        if expected == 'refinement_only' and extra_rate <= 100.:
            expected = 1  # Only retain more activations for a measured speedup.
    probes = [(1, 2, 68.01, 100.), (1, 3, None, None), (1, 4, 62., 100.), (2, 1, first_peak, 100.)]
    if first_peak <= 59:
        probes.append((2, 'refinement_only', extra_peak, extra_rate))

    def trial(batch, mode, tag, *, stage, measure_val):
        s, m, peak, rate = probes.pop(0)
        assert (stage, mode, batch, measure_val) == (s, m, 32, s == 1)
        assert type(mode) is type(m)
        if peak is None:
            return None
        return cfg, dict(batch_size=batch, checkpointing=mode, wall_ms=96000/rate, patches_per_second=rate,
                         peak_reserved=int(peak*2**30), peak_allocated=int((peak-4)*2**30),
                         validation_smoke=dict(seconds=400+mode, slice_count=11500) if measure_val else None)

    PROBE['progressive_preflight'](cfg, tmp_path, DEVICES, trial)
    assert not probes
    profile = json.loads((tmp_path/'selected.json').read_bytes())
    selected = yaml.safe_load((tmp_path/'formal.yaml').read_bytes())
    assert selected['model']['ridge_transport'] and selected['model']['gradient_checkpointing'] == 4
    assert selected['train']['stage2']['gradient_checkpointing'] == expected
    assert selected['data']['patch_size'] == [7, 256, 256]
    assert selected['train']['stage2']['patch_size'] == [5, 256, 256]
    assert profile['validation_seconds'] == 404
    assert [s['checkpointing'] for s in profile['stages']] == [4, expected]
    for stage in profile['stages']:
        assert stage['batch_size'] * profile['world_size'] == 96
        assert all(c['peak_reserved'] <= 68*2**30 for c in stage['candidates'])
        assert stage['patches_per_second'] >= .99 * max(c['patches_per_second'] for c in stage['candidates'])


def test_flow_statistics_exclude_old_atlas_and_match_train_coverage():
    verify = PROBE['flow_bank_diagnostics']
    summary = dict(train_case_count=10, observation=dict(tolerance=0.))
    bank = dict(jetatlas=None, diagnostics=summary)
    assert verify(bank, 10) == summary
    with pytest.raises(ValueError):
        verify(bank, 9)
    with pytest.raises(ValueError):
        verify(dict(bank, jetatlas={}), 10)
    summary['observation']['tolerance'] = float('nan')
    with pytest.raises(ValueError):
        verify(bank, 10)


def test_flow_gate_checks_dc_motion_and_every_parameter():
    verify = PROBE['flow_measurements']
    terms = {name: torch.tensor(1.) for name in PROBE['FLOW_TERMS']}
    terms['dc_violation'] = torch.tensor(1.e-6)
    assert verify(terms, final=True)['flow_matching'] == 1.
    for key, value in [('dc_violation', 3.e-5), ('velocity_rms', 0.), ('curvature_rms', 0.),
                       ('uncertainty_loss', float('nan'))]:
        with pytest.raises(RuntimeError, match='supervision'):
            verify({**terms, key: torch.tensor(value)}, final=True)

    norms = PROBE['gradient_norms']
    groups = {name: [torch.nn.Parameter(torch.ones(2))] for name in
              ('chart', 'flow', 'refinement', 'lr_encoder', 'bridge_head')}
    sum(p.square().sum() for ps in groups.values() for p in ps).backward()
    assert all(value > 0 for value in norms(groups, flow=True, final=True).values())
    for name in ('chart', 'flow', 'refinement'):
        groups[name][0].grad.zero_()
        with pytest.raises(RuntimeError, match='gradients'):
            norms(groups, flow=True, final=True)
        groups[name][0].grad.fill_(1.)
    groups['bridge_head'].append(torch.nn.Parameter(torch.ones(2)))
    with pytest.raises(RuntimeError, match='Missing'):
        norms(groups, flow=True, final=True)


def test_pyramid_requires_distinct_active_gradients_and_records_signed_gain():
    verify = PROBE['flow_measurements']
    terms = {name: torch.tensor(1.) for name in PROBE['FLOW_TERMS']}
    terms.update(dc_violation=torch.tensor(0.), tissue_nmse=torch.tensor(.5), z_nmse=torch.tensor(.25),
                 pyramid_gain=torch.tensor(-.125))
    values = verify(terms, final=True, pyramid=True)
    assert (values['tissue_nmse'], values['z_nmse'], values['pyramid_gain']) == (.5, .25, -.125)
    for key in ('tissue_nmse', 'z_nmse', 'pyramid_gain'):
        with pytest.raises(RuntimeError, match='supervision'):
            verify({k:v for k,v in terms.items() if k != key}, final=True, pyramid=True)
        with pytest.raises(RuntimeError, match='supervision'):
            verify({**terms, key: torch.tensor(float('nan'))}, final=True, pyramid=True)
    norms = PROBE['gradient_norms']
    groups = {k: [torch.nn.Parameter(torch.ones(1))] for k in
              ('chart', 'flow', 'refinement', 'corrector', 'pyramid')}
    sum(params[0].square().sum() for params in groups.values()).backward()
    assert norms(groups, flow=True, final=True)['pyramid'] == 2.
    for key in ('pyramid', 'corrector', 'flow'):
        groups[key][0].grad.zero_()
        with pytest.raises(RuntimeError, match='gradients'):
            norms(groups, flow=True, final=True)
        groups[key][0].grad.fill_(1.)


def test_phase_measurements_require_finite_supervision_and_keep_pyramid_terms():
    verify = PROBE['flow_measurements']
    required = ('fine_nmse', 'phase_gradient', 'texture_energy', 'dc_excess')
    terms = {key: torch.tensor(1.) for key in (*PROBE['FLOW_TERMS'], *PROBE['PYRAMID_TERMS'], *required)}
    terms.update(dc_violation=torch.tensor(0.), phase_gradient=torch.tensor(0.),
                 texture_energy=torch.tensor(0.), dc_excess=torch.tensor(0.))
    assert verify(terms, final=True, pyramid=True, phase=True) == {k: float(v) for k, v in terms.items()}
    for key in (*required, 'pyramid_gain'):
        with pytest.raises(RuntimeError, match='supervision'):
            verify({k:v for k,v in terms.items() if k != key}, final=False, phase=True)
        with pytest.raises(RuntimeError, match='supervision'):
            verify({**terms, key: torch.tensor(float('inf'))}, final=True, phase=True)
    for key in required:
        with pytest.raises(RuntimeError, match='supervision'):
            verify({**terms, key: torch.tensor(0. if key == 'fine_nmse' else -1.)}, final=True, phase=True)


def test_ridge_measurements_require_nonnegative_losses_and_prior_with_signed_gain():
    verify = PROBE['flow_measurements']
    losses = ('ridge_vector', 'ridge_alignment', 'ridge_detail', 'ridge_prior_mse')
    terms = {key: torch.tensor(1.) for key in (*PROBE['FLOW_TERMS'], *PROBE['PYRAMID_TERMS'], *PROBE['PHASE_TERMS'])}
    terms.update({key: torch.tensor(0.) for key in losses})
    terms.update(dc_violation=torch.tensor(0.), ridge_mse_gain=torch.tensor(-.25))
    assert verify(terms, final=True, ridge=True) == {k: float(v) for k, v in terms.items()}
    for key in (*losses, 'ridge_mse_gain', 'fine_nmse', 'pyramid_gain'):
        with pytest.raises(RuntimeError, match='supervision'):
            verify({k:v for k,v in terms.items() if k != key}, final=False, ridge=True)
        with pytest.raises(RuntimeError, match='supervision'):
            verify({**terms, key: torch.tensor(float('nan'))}, final=True, ridge=True)
    for key in losses:
        with pytest.raises(RuntimeError, match='supervision'):
            verify({**terms, key: torch.tensor(-.1)}, final=False, ridge=True)


def test_weave_requires_both_losses_and_signed_probes():
    terms = {k: torch.tensor(1.) for group in ('FLOW_TERMS', 'PYRAMID_TERMS', 'PHASE_TERMS',
                                              'RIDGE_TERMS', 'WEAVE_TERMS') for k in PROBE[group]}
    terms.update(dc_violation=torch.tensor(0.), interior_mse_gain=torch.tensor(-.1))
    verify = PROBE['flow_measurements']
    assert verify(terms, final=True, weave=True)['interior_mse_gain'] < 0
    for key in PROBE['WEAVE_TERMS']:
        with pytest.raises(RuntimeError, match='supervision'):
            verify({k:v for k,v in terms.items() if k != key}, final=True, weave=True)
    for key in PROBE['WEAVE_LOSSES']:
        with pytest.raises(RuntimeError, match='supervision'):
            verify({**terms, key: torch.tensor(-1.)}, final=True, weave=True)


@pytest.mark.parametrize('ridge,weave', [(False, False), (True, False), (True, True)])
def test_transport_gradients_cannot_mask_a_dead_parent_or_sibling(ridge, weave):
    model = torch.nn.Module()
    model.detail_transport = True
    model.flow = torch.nn.Linear(1, 1, bias=False)
    model.flow.corrector = torch.nn.Linear(1, 1, bias=False)
    model.flow.pyramid = torch.nn.Linear(1, 1, bias=False)
    model.flow.pyramid.phase = torch.nn.Linear(1, 1, bias=False)
    if ridge:
        model.flow.pyramid.ridge = torch.nn.Linear(1, 1, bias=False)
    if weave:
        model.weave_transport = True
        model.flow.pyramid.tissue = torch.nn.Linear(1, 1, bias=False)
    groups = PROBE['flow_parameter_groups'](model, pyramid=True, phase=True, ridge=ridge)
    heads = ('phase', 'ridge') if ridge else ('phase',)
    if weave:
        heads += ('tissue',)
    assert groups.keys() == {'flow', 'corrector', 'pyramid', *heads}
    assert sum(map(len, groups.values())) == len(set(model.parameters())) == 3 + len(heads)
    assert groups['pyramid'][0] is model.flow.pyramid.weight
    for head in heads:
        assert groups[head][0] is getattr(model.flow.pyramid, head).weight
    model.chart = torch.nn.Linear(1, 1, bias=False)
    model.refinement = torch.nn.Linear(1, 1, bias=False)
    groups.update(chart=[model.chart.weight], refinement=[model.refinement.weight])
    sum(p.sum() for p in model.parameters()).backward()
    verify = PROBE['gradient_norms']
    assert verify(groups, flow=True, final=True) == dict.fromkeys(groups, 1.)
    for key in ('flow', 'pyramid', *heads):
        grad = groups[key][0].grad
        grad.zero_()
        assert verify(groups, flow=True, final=False)[key] == 0.
        with pytest.raises(RuntimeError, match='gradients'):
            verify(groups, flow=True, final=True)
        grad.fill_(1.)
    head = heads[-1]
    groups[head][0].grad.fill_(float('nan'))
    with pytest.raises(RuntimeError, match='gradients'):
        verify(groups, flow=True, final=False)
    groups[head][0].grad = None
    with pytest.raises(RuntimeError, match=f'Missing.*{head}'):
        verify(groups, flow=True, final=True)


@pytest.mark.parametrize('training_failed', [False, True])
def test_single_allocation_runs_only_the_locked_test_after_training(tmp_path, training_failed):
    bash = shutil.which('bash') or 'C:/Program Files/Git/bin/bash.exe'
    if not Path(bash).is_file() or shutil.which('jq') is None:
        pytest.skip('Bash and jq required for the Slurm simulator')
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    for script in ('submit_mri_v6.sh', 'mri_v6.sbatch', 'mri_slurm_dependencies.sh',
                   'mri_v3_cluster.sh', 'mri_common.sh'):
        shutil.copyfile(ROOT / 'scripts' / script, scripts / script)
    for path in ('.cluster/inputs/trainval.json.gz', '.cluster/inputs/test_isohat.json.gz',
                 'manifest.json', 'weights.json', 'configs/mri_v6_geometric_flow.yaml'):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(b'fixture')
    rank = dict(compiled_graphs=1, gradients=[dict(chart=1., flow=1., refinement=1.)])
    stage = dict(ranks=[rank]*3, peak_reserved=68*2**30, patches_per_second=1.)
    report = dict(main_only=True, world_size=3, architecture='GeometricFlowSR25D',
                  stages=[stage]*2, validation_smoke=dict(slice_count=595),
                  formal_sha256=hashlib.sha256(b'fixture').hexdigest())
    (tmp_path / 'profile.json').write_text(json.dumps(report))

    # The shell functions are local to this simulator. No real Slurm command runs.
    (tmp_path / '.cluster/env.sh').write_text(r'''
export GSBM_PROJECT_ROOT="$PWD" GSBM_PYTHON="$PWD/mock_python"
export MRI_DATA_ROOT="$PWD"
export MRI_TEST_MANIFEST="$PWD/manifest.json" MRI_PERCEPTUAL_WEIGHTS="$PWD"
git() { echo commit; }
export -f git
sbatch() {
    echo "$*" >> submitted
    SLURM_JOB_ID=1234 bash scripts/mri_v6.sbatch >&2 || return 1
    echo 1234
}
''', newline='\n')
    mock = tmp_path / 'mock_python'
    mock.write_text(r'''#!/bin/bash
set -eu
[[ -z "${MRI_TEST_INVENTORY-}${MRI_TEST_MANIFEST-}" ]]
[[ "$MRI_GPUS" == 3 && "$TMPDIR" == "$PWD/tmp/j1234" ]]
if [[ "$1" == - ]]; then exit 0; fi
echo "$*" >> commands
if [[ "$1" == tools/mri_v3_preflight.py ]]; then
    cp profile.json "$MRI_V3_SCRATCH/selected.json"
    cp "$MRI_V3_CONFIG" "$MRI_V3_SCRATCH/formal.yaml"
    cp "$MRI_CASE_INVENTORY" "$MRI_V3_SCRATCH/trainval_inventory.json.gz"
elif [[ "$*" == *"vemgsbm.mri_v2_train"* ]]; then
    echo best > "$MRI_V3_RUN_DIR/best.pt"
    [[ "$TRAINING_FAILED" == 0 ]] || exit 1
else
    mkdir "$MRI_V3_RUN_DIR/test15"
    echo '{"world_size":3,"weights":"ema","online_atlas":false,"results":{"offline":{"slice_count":14991}}}' > "$MRI_V3_RUN_DIR/test15/test.json"
fi
''', newline='\n')
    mock.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k.upper() in {
        'PATH', 'PATHEXT', 'SYSTEMROOT', 'WINDIR', 'SYSTEMDRIVE', 'COMSPEC',
        'HOME', 'USERPROFILE', 'TEMP', 'TMP', 'TMPDIR', 'LANG', 'LC_ALL'}}
    env['TRAINING_FAILED'] = str(int(training_failed))
    result = subprocess.run([bash, 'scripts/submit_mri_v6.sh', 'example'], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=30)
    commands = (tmp_path / 'commands').read_text().splitlines()
    if training_failed:
        assert result.returncode != 0 and len(commands) == 2
        assert 'mri_v2_train' in commands[-1]
        return
    assert result.returncode == 0, result.stderr
    job, = (tmp_path / 'submitted').read_text().splitlines()
    assert '--qos=normal' in job and job.endswith('scripts/mri_v6.sbatch')
    probe, train, test = commands
    assert 'mri_v3_preflight.py' in probe and '--nproc-per-node=3' in train and 'mri_v2_train' in train
    assert 'test_isohat' not in probe+train and '--nproc-per-node=3' in test
    assert 'tools/mri_v4_test.py' in test and '--main-only' in test and 'example/best.pt' in test
    assert 'test_isohat.json.gz' in test
