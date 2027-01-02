"""Exercise chained IXI submission locally, without calling a scheduler."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml


@pytest.mark.parametrize('profile,previous', [
    ('pyramid', 'detail'), ('phase', 'pyramid'), ('ridge', 'ixi_phase_34dd83a'),
    ('weave', 'ixi_ridge_25ccd5b'),
    ('loom', 'ixi_weave_d08f1b1'),
])
def test_submission_keeps_comparison_separate_from_data(tmp_path, profile, previous):
    bash = shutil.which('bash') or 'C:/Program Files/Git/bin/bash.exe'
    if not Path(bash).is_file():
        pytest.skip('Bash unavailable')
    root = Path(__file__).resolve().parents[1]
    owner = 'ixi_t2_x4_a101e81' if profile in ('ridge', 'weave') else 'original'

    def write(path, text='{}'):
        target = tmp_path/path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8', newline='\n')
        return target

    for name in ('submit_mri_public.sh', 'mri_public.sbatch'):
        subprocess.run([bash, '-n', str(root/'scripts'/name)], check=True)
    launch = write('scripts/submit_mri_public.sh', (root/'scripts/submit_mri_public.sh').read_text())
    write('.cluster/env.sh', '''
export HOME="$PWD/home" MRI_PERCEPTUAL_WEIGHTS="$PWD/weights"
git() { echo mock-commit; }
''')
    write('scripts/mri_slurm_dependencies.sh', f'''
mri_slurm_submit() {{
    [[ "$MRI_PREVIOUS_RUN" == "$PWD/runs/mri/v6/{previous}" &&
       "$MRI_DATA_ROOT" == "$HOME/data/IXI_T2/xy4/{owner}" &&
       "$MRI_PUBLIC_PROFILE" == {profile} &&
       "$MRI_GPUS" == 3 && "$SBATCH_QOS" == normal &&
       "$TMPDIR" == "$PWD/tmp/$RUN_ID" && "$TMP" == "$TMPDIR" && "$TEMP" == "$TMPDIR" &&
       "$MRI_DETAIL_RECIPE" == "$PWD/configs/mri_ixi_{profile}.yaml" ]] || return 1
    echo 1234
}}
''')
    interpreter = write('home/.conda/envs/fundiff/bin/python', '#!/bin/bash\nexit 99\n')
    interpreter.chmod(0o755)
    write('weights/weights.json')
    write(f'configs/mri_ixi_{profile}.yaml')
    write(f'home/data/IXI_T2/xy4/{owner}/frozen')
    cache = write(f'tmp/{owner}/train_cache/manifest.json').parent
    prior = Path('runs/mri/v6')/previous
    write(prior/'formal.yaml', yaml.safe_dump(dict(data=dict(memmap_dir=str(cache)))))
    for name in ('protocol.json', 'full_inventory.json.gz', 'cohorts.json', 'history.json', 'test/test.json'):
        write(prior/name)

    def submit(*args):
        return subprocess.run([bash, launch.relative_to(tmp_path).as_posix(), *args],
                              cwd=tmp_path, capture_output=True, text=True, timeout=20)

    assert submit('fastmri_knee', 'wrong', previous, profile).returncode
    assert submit('ixi_t2', 'wrong', previous, 'bad-profile').returncode
    assert submit('ixi_t2', 'wrong', previous, profile, previous).returncode
    assert not (tmp_path/prior.parent/'wrong').exists()
    for run, extra in [('new', ()), ('explicit', (owner,))]:
        result = submit('ixi_t2', run, previous, profile, *extra)
        assert result.returncode == 0, result.stderr
        assert (tmp_path/prior.parent/run/'jobs.tsv').read_text().strip() == 'train-test\t1234'
        assert submit('ixi_t2', run, previous, profile, *extra).returncode


@pytest.mark.parametrize('profile', ['pyramid', 'phase', 'ridge', 'weave', 'loom'])
def test_preflight_checks_each_stage_and_rank(profile):
    jq = shutil.which('jq')
    if not jq:
        pytest.skip('jq unavailable')
    script = (Path(__file__).resolve().parents[1]/'scripts/mri_public.sbatch').read_text()
    check = script.split('jq -e --arg profile "$profile" ', 1)[1].split("'")[1]
    report = {'stages': [{'ranks': [
        dict(gradients=[dict(pyramid=1)], losses=[dict(tissue_nmse=1, z_nmse=1)])
        for _ in range(3)]} for _ in range(2)]}

    def accepted():
        return subprocess.run([jq, '-e', '--arg', 'profile', profile, check], input=json.dumps(report),
                              text=True, capture_output=True).returncode == 0

    checks = [(0, 2, 'gradients', 'pyramid', 0), (1, 0, 'losses', 'tissue_nmse', 0),
              (1, 1, 'losses', 'z_nmse', 0)]
    if profile in ('phase', 'ridge', 'weave', 'loom'):
        assert not accepted()
        for stage in report['stages']:
            for rank in stage['ranks']:
                rank['gradients'][-1].update(phase=1)
                rank['losses'][-1].update(fine_nmse=1, phase_gradient=0, texture_energy=0, dc_excess=0)
        checks += [(1, 2, 'gradients', 'phase', 0), (0, 0, 'losses', 'fine_nmse', 0),
                   (0, 1, 'losses', 'phase_gradient', -1), (1, 1, 'losses', 'texture_energy', -1),
                   (1, 0, 'losses', 'dc_excess', -1)]
    if profile in ('ridge', 'weave', 'loom'):
        assert not accepted()
        for stage in report['stages']:
            for rank in stage['ranks']:
                rank['gradients'][-1].update(ridge=1)
                rank['losses'][-1].update(ridge_vector=0, ridge_alignment=0, ridge_detail=0)
        checks += [(1, 2, 'gradients', 'ridge', 0), (0, 0, 'losses', 'ridge_vector', -1),
                   (0, 1, 'losses', 'ridge_alignment', -1), (1, 1, 'losses', 'ridge_detail', -1)]
    if profile in ('weave', 'loom'):
        assert not accepted()
        for stage in report['stages']:
            for rank in stage['ranks']:
                rank['gradients'][-1].update(tissue=1)
                rank['losses'][-1].update(interior_detail=0, region_balance=0, interior_mse_gain=-.1)
        checks += [(1, 2, 'gradients', 'tissue', 0), (0, 0, 'losses', 'interior_detail', -1),
                   (0, 1, 'losses', 'region_balance', -1)]
    if profile == 'loom':
        assert not accepted()
        for stage in report['stages']:
            for rank in stage['ranks']:
                rank['gradients'][-1].update(innovation=.001)
                rank['losses'][-1].update(polarity=0, magnitude=0, pyramid_excess=0,
                                          innovation_mse_gain=-.01)
        checks += [(1, 2, 'gradients', 'innovation', 0), (0, 0, 'losses', 'magnitude', -1),
                   (1, 0, 'losses', 'polarity', -1), (0, 1, 'losses', 'pyramid_excess', -1)]
    assert accepted()
    for stage, rank, group, field, invalid in checks:
        values = report['stages'][stage]['ranks'][rank][group][-1]
        original = values[field]
        for value in (invalid, None, '1', float('inf'), float('nan')):
            values[field] = value
            assert not accepted(), (field, value)
        values[field] = original
