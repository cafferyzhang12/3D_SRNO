import hashlib
import json
import runpy
from pathlib import Path

import pytest
import yaml


def test_progressive_preflight_keeps_stage_contracts_and_records_cutoff(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / 'tools/mri_v3_preflight.py'
    probe = runpy.run_path(str(script))
    config = dict(model={'gradient_checkpointing': 2}, train={
        'epochs': 22, 'batch_size': 48, 'samples_per_epoch': 196608,
        'val_every_epochs': 2, 'val_first_epoch': True, 'val_first_epoch_compare_steps': True,
        'stage2': {'epochs': 8, 'batch_size': 8, 'samples_per_epoch': 49152,
                   'patch_size': [5, 512, 512]}})
    monkeypatch.setenv('SLURM_JOB_ID', '101')
    val_runs = []

    def trial(batch, mode, label, device=None, *, stage, measure_val=False):
        if measure_val:
            val_runs.append((stage, label))
        reserved = 71 if stage == 2 and batch == 12 else 64
        return config, dict(batch_size=batch, checkpointing=mode, wall_ms=1000,
                            patches_per_second=batch*4, peak_reserved=reserved*2**30,
                            peak_allocated=55*2**30,
                            validation_smoke={'seconds': 60.} if measure_val else None)

    probe['progressive_preflight'](config,tmp_path,('0','1','2','3'),trial)
    formal = (tmp_path/'formal.yaml').read_bytes()
    selected = yaml.safe_load(formal)
    report = json.loads((tmp_path/'selected.json').read_text())
    assert val_runs == [(1,'s1_ddp_0')]
    assert selected['train']['batch_size'] == 48
    assert selected['train']['stage2']['batch_size'] == 8
    assert selected['train']['stage2']['patch_size'] == [5,512,512]
    assert 'gradient_checkpointing' not in config['train']['stage2']
    assert report['formal_sha256'] == hashlib.sha256(formal).hexdigest()
    assert report['gate_job_id'] == '101'
    assert report['validation_count'] == 21
    assert report['projected_hours'] == pytest.approx((22528 + 12288 + 21*60)/3600)
