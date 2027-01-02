from pathlib import Path
import os
import shutil
import subprocess

import pytest
import torch
import yaml

from test_weave_transport import weave
from tools.mri_public_reuse import apply_recipe
from tools.mri_loom_study import paired
from tools.mri_v3_preflight import flow_measurements, flow_parameter_groups
from vemgsbm.loom_transport import adjacent, FineInnovation, FINE, innovation_terms
from vemgsbm.momentum.model import HaarXY
from vemgsbm.mri_v2 import make_model, validate_config, V2Objective
from vemgsbm.mri_v6 import VAL_PROBES
from vemgsbm.runtime import build_models


ROOT = Path(__file__).resolve().parents[1]
RECIPE = yaml.safe_load((ROOT/'configs/mri_ixi_loom.yaml').read_bytes())


def loom(arm):
    cfg, _, stats, hr, lr = weave()
    apply_recipe(cfg, RECIPE, profile='loom', arm=arm)
    validate_config(cfg)
    model = make_model(cfg)
    model.set_band_statistics(stats)
    return cfg, model, stats, hr, lr


def test_fine_residual_orthogonal_and_empty_at_low_frequency():
    head = FineInnovation()
    x = torch.randn(2, 1, 3, 32, 24)
    coeff = head.encode(x)
    y = head.decode(coeff, x)
    torch.testing.assert_close(head.encode(y), coeff)
    bands = HaarXY().encode(y)
    torch.testing.assert_close(bands[:, [0, 1, 4, 5]], torch.zeros_like(bands[:, :4]))
    torch.testing.assert_close(bands[:, FINE], HaarXY().encode(x)[:, FINE])
    assert not head.encode(torch.zeros_like(x)).count_nonzero()


def test_pair_evidence_is_reversal_invariant_and_cannot_wrap():
    x = torch.randn(2, 32, 5, 8, 8)
    lr = torch.rand(2, 1, 5, 8, 8)
    scale = torch.tensor(.03)
    a, b = adjacent(x, lr, scale)
    rev = adjacent(x.flip(2), lr.flip(2), scale)
    torch.testing.assert_close((a, b), tuple(v.flip(2) for v in rev))
    x[0, :, -1] += 10.
    other = adjacent(x, lr, scale)
    torch.testing.assert_close(other[0][0, :, 0], a[0, :, 0])
    torch.testing.assert_close(other[1][1], b[1])
    assert all(not y.count_nonzero() for y in adjacent(x[:, :, :1], lr[:, :, :1], scale))


def test_texture_audit_uses_the_final_image_and_is_zero_for_an_exact_match(tmp_path):
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace
    from vemgsbm.loom_transport import texture_stats
    hr = np.random.default_rng(44).integers(0, 65536, (32, 32), dtype=np.uint16)
    h, l = tmp_path/'h.png', tmp_path/'l.png'
    Image.fromarray(hr).save(h)
    Image.fromarray(hr[::4, ::4]).save(l)
    case = SimpleNamespace(hq=[h], lq=[l], normalization_scale=65535., normalization_offset=0.,
                           channel_policy='identical_rgb_to_gray', bits=16)
    stats = texture_stats(case, hr[None].astype('float32')/65535, torch.tensor(.033))
    assert stats['interior'][0] > 0 and stats['interior'][1] > 0
    assert all(v[4] < 1.e-9 for v in stats.values())


def test_sign_objective_rewards_correct_polarity_and_not_added_energy():
    head = FineInnovation()
    hr = torch.randn(1, 1, 2, 12, 12)*.01
    bands = torch.zeros(1, 15, 2, 3, 3)
    scale = torch.tensor(.03)
    ideal = (head.encode(hr)/scale).clamp(-2, 2)
    def costs(y):
        return innovation_terms(head, 0*hr, y.sign(), y.abs(), hr, scale, bands, bands, bands)
    assert all(v == 0 for v in costs(ideal).values())
    assert costs(-ideal)['polarity'] > costs(0*ideal)['polarity'] > 0
    assert costs(2*ideal)['magnitude'] > 0


@pytest.mark.parametrize('arm', list('ABCDE'))
def test_arms_trainable_and_loadable(arm):
    cfg, m, stats, hr, lr = loom(arm)
    m.set_gradient_checkpointing(True)
    assert (cfg['flow_loss']['flow_matching'] == 0) == (arm in 'DE')
    assert m.chart.mode == ('fixed' if arm == 'C' else 'affine' if arm in 'BE' else 'quadratic')
    with torch.autocast('cpu', dtype=torch.bfloat16):
        terms = V2Objective(m, cfg)(lr, hr)
    flow_measurements(terms, final=True, arm=arm)
    terms['loss'].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters() if p.requires_grad)
    groups = flow_parameter_groups(m, pyramid=True, phase=True, ridge=True)
    assert all(sum(v.grad.norm() for v in group) > 0 for group in groups.values())
    assert all(v.norm() > 0 for v in m.flow.pyramid.loom.head.weight.grad.chunk(2))
    assert m.chart.form_delta.requires_grad == (arm in 'AD')
    m.eval()
    with torch.no_grad():
        src = m.source(lr, m.prepare_base(lr), m.lr_encoder(lr))
        value = torch.randn_like(src.center)
        detail, bend = m.chart.decode(value, src.geo)
        torch.testing.assert_close(m.chart.inverse(detail, src.geo), value)
        if arm in 'BCE':
            assert not bend.count_nonzero()
        if arm == 'C':
            assert not src.geo.origin.count_nonzero()
            assert all(not s.count_nonzero() for c, s in src.geo.rotations)
    loaded, _ = build_models(dict(config=cfg, format_version=6, band_statistics=stats,
                                  evaluation_weights='ema', ema_model=m.state_dict()), 'cpu')
    torch.testing.assert_close(m.restore(lr), loaded.restore(lr))
    cfg['flow_loss']['flow_matching'] = 1. if arm in 'DE' else 0.
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_probes_are_isolated_and_do_not_change_weights():
    cfg, m, _, hr, lr = loom('A')
    with pytest.raises(ValueError):
        m.restore(lr, probe='no_ridge')
    m.eval()
    normal = m.restore(lr)
    for probe in VAL_PROBES:
        x = m.restore(lr, probe=probe)
        assert x.shape == hr.shape and x.isfinite().all() and x.min() >= 0 and x.max() <= 1
        if not probe.startswith('dc'):
            assert (x-normal).abs().max() > 0, probe
    torch.testing.assert_close(m.restore(lr), normal, rtol=0, atol=0)
    with pytest.raises(ValueError):
        m.restore(lr, probe='unknown')


def test_statistics_pair_the_same_subjects_and_enforce_masks():
    def case(i, sse):
        return dict(case_id=i, slice_count=1, pixel_count=16, squared_error_sum=sse,
                    foreground_voxels=10, foreground_sse=.8*sse, edge_voxels=2, edge_sse=.3*sse,
                    mean_slice_psnr=20., mean_slice_ssim=.9, haar_band_sse=[sse/16]*16,
                    haar_band_count=1, log_reference_energy=.5, log_error_energy=.05, lpips_sum=.1,
                    observation_mean_abs_error=1.e-7,
                    texture_stats={k:[3, 1, 2, 1, 1, 0] for k in ('interior','strong','weak')})
    reports = {k: dict(cases=[case('x', v), case('y', v)]) for k,v in zip('ABCDE', (1,2,3,2,4))}
    reports['B']['cases'].reverse()
    result = paired(reports, 2, 100)
    assert result['full_minus_variant']['B']['psnr']['delta'] == pytest.approx(3.0103, abs=.0001)
    assert abs(result['interaction_A_minus_B_minus_D_plus_E']['psnr']['delta']) < 1.e-6
    reports['E']['cases'][0]['texture_stats']['weak'][0] = 4
    with pytest.raises(ValueError):
        paired(reports, 2, 100)


def test_followup_uses_one_afterok_and_cannot_duplicate(tmp_path):
    bash = shutil.which('bash') or 'C:/Program Files/Git/bin/bash.exe'
    if not Path(bash).is_file():
        pytest.skip('Git Bash unavailable')
    def write(name, data='ok'):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding='utf8', newline='\n')
    write('scripts/mri_slurm_dependencies.sh', '''git() { echo revision; }
mri_slurm_submit() {
    [[ "$*" == *'--dependency=afterok:123 '* && "$*" == *'--deadline='* ]] || return 1
    echo 456
}
''')
    path = 'runs/mri/v6/main'
    write(path+'/source_commit','revision')
    write('tmp/empty')
    script = ROOT/'scripts/mri_loom_followup.sh'
    def run(arm):
        return subprocess.run([bash, str(script)], cwd=tmp_path, capture_output=True,
                              env=dict(os.environ, GSBM_PROJECT_ROOT='.', SLURM_JOB_ID='123',
                                       MRI_LOOM_ROOT='main', MRI_LOOM_STUDY='1', MRI_PUBLIC_PROFILE='loom',
                                       MRI_LOOM_ARM=arm, MRI_V3_RUN_DIR=path+('' if arm=='A' else '_'+arm)))
    assert run('A').returncode
    write(path+'/test/comparison.json')
    for arm, child in zip(('A','VAL','B','C','D'), ('VAL','B','C','D','E')):
        if arm == 'VAL':
            write(path+'_VAL/probes/paired.json')
        elif arm != 'A':
            write(path+'_'+arm+'/test/comparison.json')
        result = run(arm)
        assert result.returncode == 0, result.stderr
        assert (tmp_path/(path+'_'+child)/'jobs.tsv').read_text().strip() == child+'\t456'
        assert run(arm).returncode
    assert run('E').returncode
