import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from vemgsbm import mri_perceptual, mri_v2_compare as compare
from vemgsbm.distributed import DistributedContext
from vemgsbm.mri_data import index_cases
from vemgsbm.mri_infer import checked_test_subset
from vemgsbm.mri_inventory import _case_record
from vemgsbm.mri_v2 import make_model


def _test_entry():
    path = Path(__file__).resolve().parents[1] / 'tools' / 'mri_v4_test.py'
    spec = importlib.util.spec_from_file_location('v4_confirm',path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    return entry


@pytest.fixture(params=[False,True], ids=['v4','v5'])
def study(tmp_path, monkeypatch, request):
    # Real PNG decoding, model, tiling, metrics and cohort selection. Lightweight
    # perceptual features keep this independent of external pretrained weights.
    torch.manual_seed(7)
    data = dict(scale=4,patch_size=[2,16,16],degradation='paired_xy',kind='paired_mri_png')
    splits = {}
    for split, names in [('train',['a']),('val',['b','c']),('test',['d'])]:
        roots = [tmp_path / split / field for field in ('lr','hr')]
        data[split] = dict(root_lq=str(roots[0]),root_hq=str(roots[1]))
        for name in names:
            for folder in roots:
                (folder/name).mkdir(parents=True)
            for z in (0,1,3):
                high = (np.arange(256).reshape(16,16) + ord(name)*43 + z*10).astype('uint8')
                for path, plane in zip(roots,(high[::4,::4],high)):
                    Image.fromarray(plane).save(path/name/f'{z}.png')
        splits[split] = index_cases(*roots,4)
    identity = [dict(split=split,id=case.id,fingerprint=case.fingerprint)
                for split in ('train','val') for case in splits[split]]
    cfg = dict(mode='haar_bridge',model=dict(architecture='IsoHATBridge25D',residual_correction=True,
                detail_bridge=request.param,
                dim=8,groups=1,heads=2,window_size=4,bridge_width=8,refine_width=4),
               data={**{k:v for k,v in data.items() if k!='test'},'augment':True,'memmap_dir':'cache'},
               train=dict(validation_seed=7,seed=7,threads=1), evaluation={'patch_size':[2,16,16]},
               sampling=dict(steps=2,solver='euler',tile_batch=1),
               perceptual={'weights_dir':'unused'},frequency_split=True,atlas_weight=.02,online_atlas=False)
    model = make_model(cfg).eval()
    stats = dict(mean=torch.zeros(16),std=torch.ones(16),state_mean=torch.zeros(16),state_std=torch.ones(16))
    model.set_band_statistics(stats)
    ck = dict(format_version=6,config=cfg,epoch=5,evaluation_weights='ema',ema_model=model.state_dict(),
              data_identity=identity,band_statistics=stats,jetatlas={},jetatlas_state={},
              history=[dict(epoch=5,slice_count=6,pixel_count=1536,psnr=32.,ssim=.9)],
              manifest_sha256=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest())
    torch.save(ck,tmp_path/'best.pt')
    for label,keys,settings in [('full',('train','val','test'),data),('dev',('train','val'),cfg['data'])]:
        with gzip.open(tmp_path/f'{label}.json.gz','wt',encoding='utf-8') as stream:
            json.dump(dict(version=1,data=settings,splits={k:[_case_record(c) for c in splits[k]]
                                                          for k in keys}),stream)
    _, subset = checked_test_subset(splits['test'])
    (tmp_path/'subset.json').write_text(json.dumps(subset))
    moments = mri_perceptual.FeatureMoments
    monkeypatch.setattr(mri_perceptual,'FeatureMoments',lambda: moments(1))
    # One-dimensional surrogate feature distance avoids loading LAPACK on this fixture.
    def feature_distance(a,b):
        ma,va = a.statistics()
        mb,vb = b.statistics()
        return float((ma[0]-mb[0])**2 + (np.sqrt(max(0.,va[0,0]))-np.sqrt(max(0.,vb[0,0])))**2)
    monkeypatch.setattr(mri_perceptual,'frechet_distance',feature_distance)
    return ck, model, splits['val']


def _extractors(*args):
    return (lambda x,y: (x-y).square().mean((1,2,3)),lambda x: (x.float().mean((1,2,3))[:,None],))


def test_donor_disjoint_batch_one_and_keeps_recipient_skip(study,monkeypatch):
    _, model, cases = study
    donors = compare._donor_map(cases,7)
    assert donors == compare._donor_map(list(reversed(cases)),7)
    with pytest.raises(ValueError,match='two distinct'):
        compare._donor_map(cases[:1],7)
    first, other = cases
    assert donors[first.id] is other
    anchor, donor = [next(compare._donor_tiles(case,[2,16,16])) for case in cases]
    calls = []
    original = model.correct_endpoint

    def capture(skip,midpoint,condition):
        calls.append((skip.clone(),midpoint.clone()))
        return original(skip,midpoint,condition)

    monkeypatch.setattr(model,'correct_endpoint',capture)
    model.restore(donor)
    context = DistributedContext(torch.device('cpu'))
    probe = compare.MidpointProbe(model,'midpoint_cross_case',donors,[2,16,16],'cpu')
    probe(first,lambda x,g:model.restore(x))(anchor,None)
    (_,donor_input),(skip,changed),(normal_skip,normal_input) = calls
    torch.testing.assert_close(skip,normal_skip)
    torch.testing.assert_close(changed,donor_input)
    assert not torch.equal(changed,normal_input)
    assert probe.summarize(context)['midpoint_change_rms'] > 0


def test_v4_multimode_real_midpoint_interventions(study,monkeypatch,tmp_path):
    class IdentityAtlas(torch.nn.Module):
        def inference_refine(self,x,lr,**options):
            return x

    monkeypatch.setattr(compare.JetAtlasRegularizer,'from_payload',lambda payload: IdentityAtlas())
    monkeypatch.setattr(compare,'load_extractors',_extractors)
    report = compare.run(tmp_path/'best.pt',tmp_path/'dev.json.gz',tmp_path/'eval',
                         'cpu',tta_mode='x8',step_ablation=True)
    assert len(report['results']) == 7 and not report['identity']['test_used']
    assert all(m['slice_count']==6 and m['pixel_count']==1536 for m in report['results'].values())
    assert set(report['midpoint_dependence']) == set(compare.MIDPOINT_INTERVENTIONS)
    for name, result in report['midpoint_dependence'].items():
        assert result['midpoint_change_rms'] > 0 and result['unblended_sr_change_rms'] > 0
        paired = result['paired_case_bootstrap']
        assert paired['number_of_cases']==2 and paired['input_fingerprints_checked']
        expected = report['results'][name]['psnr']-report['results']['offline']['psnr']
        assert paired['pooled_psnr_db']['difference'] == pytest.approx(expected)


def test_frozen_test_covers_offline_and_x8_without_reselection(study,monkeypatch,tmp_path):
    entry = _test_entry()
    monkeypatch.setattr(entry,'load_extractors',_extractors)
    monkeypatch.setattr(entry,'TEST_EXTENT',(1,3,768))
    report = entry.run(tmp_path/'best.pt',tmp_path/'full.json.gz',tmp_path/'subset.json',
                       tmp_path/'frozen','cpu')
    assert not report['test_reselection'] and report['weights']=='ema'
    assert list(report['results']) == ['offline','offline_tta_x8']
    for name in report['results']:
        record = json.loads((tmp_path/'frozen'/name/'test.json').read_text())
        assert record['checkpoint_sha256']==report['checkpoint_sha256']
        assert [c['case_id'] for c in record['cases']] == ['d']
        assert record['metrics']['slice_count']==3


def test_main_only_uses_training_best_once_without_tta(study, monkeypatch, tmp_path):
    entry = _test_entry()
    monkeypatch.setattr(entry, 'load_extractors', _extractors)
    monkeypatch.setattr(entry, 'TEST_EXTENT', (1, 3, 768))
    calls = []
    validate = entry.validate

    def capture(model, cases, cfg, *args, **kwargs):
        calls.append((cfg['sampling']['steps'], cfg['online_atlas'], cfg['tta_mode']))
        return validate(model, cases, cfg, *args, **kwargs)

    monkeypatch.setattr(entry, 'validate', capture)
    output = tmp_path/'test15'
    best = tmp_path/'best.pt'
    report = entry.run(best, tmp_path/'full.json.gz', tmp_path/'subset.json', output, 'cpu', main_only=True)
    assert calls == [(2, False, 'none')]
    assert list(report['results']) == ['offline']
    assert report['weights'] == 'ema' and not report['test_reselection']
    assert report['checkpoint_sha256'] == hashlib.sha256(best.read_bytes()).hexdigest()
    assert (output/'offline'/'test.json').is_file() and not (output/'offline_tta_x8').exists()
    assert json.loads((output/'test.json').read_text()) == report


def test_three_rank_test_sharding_covers_all_84_cases_once():
    entry = _test_entry()
    cases = [SimpleNamespace(id=i, runs=((0, 140+i),)) for i in range(84)]
    balanced, loads = entry._balance_cases(cases, 5, 3)
    assert len(loads) == 3
    assert sorted(case.id for case in balanced) == list(range(84))
    for rank in range(3):
        shard = balanced[rank::3]
        assert len(shard) == 28
        assert loads[rank] == sum(len(entry.tile_starts(140+case.id, 5, 2)) for case in shard)


@pytest.mark.parametrize('n',[4,5])
def test_test_sharding_preserves_distinct_cases_and_balances_z_tiles(n):
    cases = [SimpleNamespace(id=i,runs=((0,d),)) for i,d in enumerate([22,5,20,3,1][:n])]
    balanced, loads = _test_entry()._balance_cases(cases,2,2)
    assert sorted(c.id for c in balanced) == list(range(n))
    assert max(loads)-min(loads) <= 1
    for rank in (0,1):
        assert loads[rank] == sum(max(1,c.runs[0][1]-1) for c in balanced[rank::2])


def test_test_entry_rejects_wrong_identity_incomplete_val_and_wrong_manifest(study,tmp_path):
    ck, _, _ = study
    entry = _test_entry()
    inventory, manifest = tmp_path/'full.json.gz', tmp_path/'subset.json'
    with pytest.raises(ValueError,match='inventory differs'):
        entry.locked_cases(inventory,manifest,{**ck,'manifest_sha256':'other'})
    with pytest.raises(ValueError,match='whole-VAL'):
        entry.locked_cases(inventory,manifest,{**ck,'history':[{**ck['history'][0],'slice_count':5}]})
    with pytest.raises(ValueError,match='extent'):
        entry.locked_cases(inventory,manifest,ck)
    manifest.write_text('{}')
    with pytest.raises(ValueError,match='locked comparison manifest'):
        entry.locked_cases(inventory,manifest,ck)
