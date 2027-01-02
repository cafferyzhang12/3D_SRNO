"""Frozen VAL interventions and paired subject statistics for the IXI Loom series."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from vemgsbm.distributed import initialize_distributed
from vemgsbm.loom_transport import texture_stats
from vemgsbm.mri_inventory import load_inventory
from vemgsbm.mri_perceptual import load_extractors
from vemgsbm.mri_v2_compare import verify_identity
from vemgsbm.mri_v2_train import validate
from vemgsbm.mri_v6 import LOOM_ARMS, VAL_PROBES
from vemgsbm.runtime import atomic_save, build_models, fingerprint, load_checkpoint, setup
if __package__:
    from .mri_public_report import _scores, _load, COUNTS, compare
    from .mri_public_test import _check_best
else:
    from mri_public_report import _scores, _load, COUNTS, compare
    from mri_public_test import _check_best


def paired(reports, subjects, draws=10000):
    """Recompute each pooled statistic using identical subject multiplicities."""
    rng = np.random.default_rng(42)
    weights = np.vstack((np.ones(subjects), np.eye(subjects),
                         rng.multinomial(subjects, np.full(subjects, 1/subjects), size=draws)))
    scores, reference = {}, None
    for label, report in reports.items():
        rows = sorted(report['cases'], key=lambda r: r['case_id'])
        identity = [(r['case_id'], *(r[k] for k in COUNTS),
                     *(r['texture_stats'][region][0] for region in ('weak', 'strong', 'interior')))
                    for r in rows]
        if (len(rows) != subjects or len({r['case_id'] for r in rows}) != subjects
                or reference is not None and reference != identity):
            raise ValueError('Unpaired subjects or differing evaluation masks')
        reference = identity
        values = _scores(rows, weights)
        values.pop('haar_band_mse')
        for region in ('weak', 'strong', 'interior'):
            n, x, y, xy, err, wrong = (weights @ np.array(
                [r['texture_stats'][region] for r in rows], dtype=float)).T
            values[region+'_hp_mse'] = err/np.maximum(n, 1)
            values[region+'_hp_ratio'] = np.sqrt(x/np.maximum(y, 1.e-30))
            values[region+'_hp_cosine'] = xy/np.sqrt(np.maximum(x*y, 1.e-30))
            values[region+'_wrong_sign_sse_fraction'] = wrong/np.maximum(err, 1.e-30)
        scores[label] = values
    full = scores['A']
    def summary(delta):
        cases = delta[1:subjects+1]
        return dict(delta=float(delta[0]), ci95=np.percentile(delta[subjects+1:], [2.5, 97.5]).tolist(),
                    positive=int((cases > 0).sum()), negative=int((cases < 0).sum()))
    result = dict(subjects=subjects, draws=draws, seed=42,
                  pooled={arm: {k: float(v[0]) for k, v in scores[arm].items()} for arm in scores},
                  full_minus_variant={arm: {k: summary(full[k]-v) for k, v in data.items()}
                                      for arm, data in scores.items() if arm != 'A'})
    if set(scores) == set(LOOM_ARMS):
        result['affine_minus_fixed'] = {k: summary(scores['B'][k]-scores['C'][k]) for k in full}
        result['interaction_A_minus_B_minus_D_plus_E'] = {
            k: summary(full[k]-scores['B'][k]-scores['D'][k]+scores['E'][k]) for k in full}
    return result


def probes(root, output):
    """Only read the TRAIN/VAL inventory. No checkpoint selection in this job."""
    ctx = initialize_distributed('cuda')
    try:
        source = root/'best.pt'
        digest = fingerprint(source)
        ck = load_checkpoint(source)
        cfg = ck['config']
        if (cfg['model'].get('loom_arm') != 'A' or ck['evaluation_weights'] != 'ema'
                or cfg['benchmark']['name'] != 'ixi_t2' or ctx.world_size != 3):
            raise ValueError('Expected three ranks and the selected IXI A EMA')
        cases, identity = load_inventory(root/'trainval_inventory.json.gz', cfg['data'], ('val',))
        verify_identity(ck, identity)
        val = cases['val']
        _check_best(ck, val)
        if len(val) != 115 or any(len(c.stems) != 100 for c in val):
            raise ValueError('Incomplete IXI validation cohort')
        setup(cfg['train']['seed'], str(ctx.device), cfg['train']['threads'])
        model, _ = build_models(ck, ctx.device)
        extractors = load_extractors(cfg['perceptual']['weights_dir'], ctx.device)
        ctx.main_call(lambda: output.mkdir(parents=True, exist_ok=False))
        reports = {}
        for name in ('A', *VAL_PROBES):
            def factory(case, default):
                if name == 'A':
                    return default
                return lambda lr, generator: model.restore(lr, generator=generator, probe=name)
            ctx.barrier()
            start = time.monotonic()
            metrics, records = validate(model, val, cfg, ctx, output, extractors=extractors,
                                        predictor_factory=factory, slice_psnr=True,
                                        on_scored_case=lambda case, sr: texture_stats(case, sr, model.scale))
            elapsed = time.monotonic()-start
            if metrics['slice_count'] != 11500 or fingerprint(source) != digest:
                raise RuntimeError('Incomplete coverage or changed EMA')
            report = dict(split='val', probe=name, checkpoint_sha256=digest, epoch=ck['epoch'],
                          validation_seconds=elapsed, metrics=metrics, cases=records)
            reports[name] = report
            ctx.main_call(lambda: atomic_save(report, output/(name+'.json'), json_file=True))
            if ctx.is_main:
                print(json.dumps(dict(probe=name, seconds=elapsed, **metrics)), flush=True)
        ctx.main_call(lambda: atomic_save(paired(reports, 115), output/'paired.json', json_file=True))
    finally:
        ctx.cleanup()


def summarize(root):
    """Prespecified contrasts on the five locked, independently trained arms."""
    runs, reports = {}, {}
    for arm in LOOM_ARMS:
        path = root if arm == 'A' else root.with_name(root.name+'_'+arm)
        runs[arm] = _load(path)
        report = runs[arm][1]
        if report['loom_arm'] != arm or report['world_size'] != 3:
            raise ValueError('Wrong model arm or allocation')
        if arm != 'A':
            compare(runs['A'], runs[arm], resamples=100)
        reports[arm] = report
    result = paired(reports, 58)
    result['split'] = 'test'
    result['arms'] = {k: {f: r[f] for f in ('epoch', 'fm_weight', 'chart_mode',
                                             'checkpoint_sha256', 'metrics')} for k, r in reports.items()}
    atomic_save(result, root/'ablation.json', json_file=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--probes', type=Path)
    args = parser.parse_args()
    if args.probes:
        probes(args.root, args.probes)
    else:
        summarize(args.root)
