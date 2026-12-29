"""Exercise chained IXI submission locally, without calling a scheduler."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml


def test_pyramid_submission_keeps_comparison_separate_from_data(tmp_path):
    bash = shutil.which('bash') or 'C:/Program Files/Git/bin/bash.exe'
    if not Path(bash).is_file():
        pytest.skip('Bash unavailable')
    root = Path(__file__).resolve().parents[1]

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
    write('scripts/mri_slurm_dependencies.sh', '''
mri_slurm_submit() {
    [[ "$MRI_PREVIOUS_RUN" == "$PWD/runs/mri/v6/detail" &&
       "$MRI_DATA_ROOT" == "$HOME/data/IXI_T2/xy4/original" &&
       "$MRI_PUBLIC_PROFILE" == pyramid &&
       "$MRI_DETAIL_RECIPE" == "$PWD/configs/mri_ixi_pyramid.yaml" ]] || return 1
    echo 1234
}
''')
    interpreter = write('home/.conda/envs/fundiff/bin/python',
                        f'#!/bin/bash\nexec "{Path(sys.executable).as_posix()}" "$@"\n')
    interpreter.chmod(0o755)
    write('weights/weights.json')
    write('configs/mri_ixi_pyramid.yaml')
    write('home/data/IXI_T2/xy4/original/frozen')
    cache = write('tmp/original/train_cache/manifest.json').parent
    detail = Path('runs/mri/v6/detail')
    write(detail/'formal.yaml', yaml.safe_dump(dict(data=dict(memmap_dir=str(cache)))))
    for name in ('protocol.json', 'full_inventory.json.gz', 'cohorts.json', 'history.json', 'test/test.json'):
        write(detail/name)

    def submit(*args):
        return subprocess.run([bash, launch.relative_to(tmp_path).as_posix(), *args],
                              cwd=tmp_path, capture_output=True, text=True, timeout=20)

    assert submit('fastmri_knee', 'wrong', 'detail', 'pyramid').returncode
    assert submit('ixi_t2', 'wrong', 'detail', 'bad-profile').returncode
    assert submit('ixi_t2', 'wrong', 'detail', 'pyramid', 'detail').returncode
    assert not (tmp_path/detail.parent/'wrong').exists()
    for run, extra in [('new', ()), ('explicit', ('original',))]:
        result = submit('ixi_t2', run, 'detail', 'pyramid', *extra)
        assert result.returncode == 0, result.stderr
        assert (tmp_path/detail.parent/run/'jobs.tsv').read_text().strip() == 'train-test\t1234'


def test_pyramid_checks_each_stage_and_rank():
    jq = shutil.which('jq')
    if not jq:
        pytest.skip('jq unavailable')
    script = (Path(__file__).resolve().parents[1]/'scripts/mri_public.sbatch').read_text()
    check = script.split("jq -e 'def positive:", 1)[1].split("'", 1)[0]
    report = {'stages': [{'ranks': [
        dict(gradients=[dict(pyramid=1)], losses=[dict(tissue_nmse=1, z_nmse=1)])
        for _ in range(3)]} for _ in range(2)]}

    def accepted():
        return subprocess.run([jq, '-e', 'def positive:' + check], input=json.dumps(report),
                              text=True, capture_output=True).returncode == 0

    assert accepted()
    for stage, rank, group, field in [(0, 2, 'gradients', 'pyramid'), (1, 0, 'losses', 'tissue_nmse'),
                                     (1, 1, 'losses', 'z_nmse')]:
        values = report['stages'][stage]['ranks'][rank][group][-1]
        values[field] = 0
        assert not accepted()
        values[field] = 1
