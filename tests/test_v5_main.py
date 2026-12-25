"""Three-rank schedule, main path and algebraic equivalence of sparse kernels."""
import json
from pathlib import Path
import runpy

import pytest
import torch
from torch.nn import functional as F
import yaml

from vemgsbm.hybrid import OverlappingCrossAttention25D, WindowAttention25D
from vemgsbm.jetatlas import JetAtlasRegularizer, _site_rows
from vemgsbm.mri_v2 import make_model, validate_config, V2Objective
from vemgsbm.runtime import read_config

ROOT = Path(__file__).resolve().parents[1]


def config():
    return read_config(ROOT/'configs/mri_v5_detail_jetbridge.yaml')


@pytest.mark.parametrize('fallback',[False, True])
def test_three_gpu_main_preflight_selects_first_safe_full_batch(tmp_path,monkeypatch,fallback):
    script = runpy.run_path(str(ROOT/'tools/mri_v3_preflight.py'))
    cfg = config()
    assert cfg['train']['main_only'] and not cfg['train']['val_first_epoch_compare_steps']
    monkeypatch.setenv('SLURM_JOB_ID','1234')
    calls = []
    def trial(batch, mode, tag, device=None, *, stage, measure_val=False):
        assert device is None
        calls.append((stage,batch,measure_val))
        if fallback and batch in (48,12):
            return None
        return cfg,dict(peak_reserved=62*2**30,peak_allocated=50*2**30,
                        batch_size=batch,checkpointing=mode,patches_per_second=3*batch,
                        wall_ms=1000,validation_smoke=dict(seconds=10.,slice_count=595) if measure_val else None)
    script['progressive_preflight'](cfg,tmp_path,['0','1','2'],trial)
    output = json.loads((tmp_path/'selected.json').read_text())
    selected = yaml.safe_load((tmp_path/'formal.yaml').read_text())
    assert output['world_size']==3 and output['main_only'] and output['validation_count']==11
    assert len(calls) == (4 if fallback else 2)
    assert sum(stage['training_steps'] for stage in output['stages']) == (27648 if fallback else 18432)
    for index, settings in enumerate([selected['train'],selected['train']['stage2']]):
        for batch, _ in script['DETAIL_CANDIDATES'][index]:
            assert settings['samples_per_epoch'] % (3*batch) == 0
    cfg['train']['val_first_epoch_compare_steps'] = True
    with pytest.raises(ValueError,match='Main-only'):
        validate_config(cfg)


def test_sparse_haar_gather_matches_dense_boundary_values_and_gradients():
    cfg = config()
    cfg['model'].update(dim=8,groups=2,heads=2,window_sizes=[4,8],use_overlap=[False,True],
                        bridge_width=8,refine_width=4,gradient_checkpointing=1)
    model = make_model(cfg)
    model.set_band_statistics(dict(mean=torch.linspace(-.02,.02,16), std=torch.linspace(.03,.1,16),
                                   state_mean=torch.full((16,),.002),state_std=torch.full((16,),.04)))
    x = torch.randn(2,16,3,7,9,requires_grad=True)
    sites = torch.tensor([[0,0,19,188],[25,63,62,188]])
    dense = _site_rows(model.to_atlas_coefficients(x)[:,1:],sites,1)
    sparse = model.sparse_detail_rows(_site_rows(x,sites,1))
    probe = torch.randn_like(dense)
    torch.testing.assert_close(dense,sparse)
    torch.testing.assert_close(torch.autograd.grad(dense,x,probe)[0],torch.autograd.grad(sparse,x,probe)[0])
    # Condition projection is shared across both readouts and the pinned sub-batch.
    cfg['jetatlas'].update(centers=4,dim=3,pca_dim=12,normal_rank=4,neighbors=32,loss_sites_per_patch=10)
    ids = [str(i) for i in range(5)]
    atlas = JetAtlasRegularizer.fit_from_bank(torch.randn(240,135),[s for s in ids for _ in range(48)],
                                              cfg['jetatlas'],lr_features=torch.randn(240,9))
    obj = V2Objective(model,cfg,atlas)
    obj.set_epoch(3)
    calls = []
    handle = model.condition.register_forward_hook(lambda _,args,out: calls.append(len(out)))
    terms = obj(torch.rand(3,1,2,8,8),torch.rand(3,1,2,32,32),ids[:3])
    handle.remove()
    assert calls == [3] and terms['jet_secant'] > 0 and terms['pinned_drift'] > 0
    terms['loss'].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in obj.parameters() if p.requires_grad)


def test_p90_matches_sorted_masked_quantile_with_zeros_and_ties():
    for n in (1,10,17,101,81920):
        x = torch.randint(0,30,(5,n)).float()
        counts = torch.tensor([0,1,n//2,n-1,n])[:,None]
        mask = torch.arange(n)[None,:] < counts
        expected = torch.stack([torch.quantile(row[active],.9) if active.any() else x.new_zeros(())
                                for row,active in zip(x,mask)])
        torch.testing.assert_close(JetAtlasRegularizer._quantiles(x,mask,[.9]).flatten(),expected)


@pytest.mark.parametrize('overlap',[False,True])
def test_tokenwise_projections_equivalent_on_odd_shapes(overlap):
    x = torch.randn(1,8,2,7,11,dtype=torch.float64,requires_grad=True)
    layer = (OverlappingCrossAttention25D(8,2,4) if overlap else WindowAttention25D(8,2,4,True)).double()
    result = layer(x)
    p = x.transpose(1,2).reshape(2,8,7,11)
    start = 0 if overlap else 2
    padded = F.pad(p,(start,(-11-start)%4,start,(-7-start)%4),mode='replicate')
    h,w = padded.shape[-2:]
    tokens = padded.unfold(2,4,4).unfold(3,4,4).permute(0,2,3,4,5,1).reshape(-1,16,8)
    if overlap:
        pooled = F.pad(F.avg_pool2d(padded,2), (1,1,1,1), mode='replicate')
        context = pooled.unfold(2,4,2).unfold(3,4,2).permute(0,2,3,4,5,1).reshape(-1,16,8)
        q = layer.query(layer.query_norm(tokens)).view(-1,16,2,4).transpose(1,2)
        k,v = layer.key_value(layer.context_norm(context)).view(-1,16,2,2,4).permute(2,0,3,1,4)
    else:
        q,k,v = layer.qkv(layer.norm(tokens)).view(-1,16,3,2,4).permute(2,0,3,1,4)
    old = layer.projection(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape_as(tokens))
    old = old.view(2,h//4,w//4,4,4,8).permute(0,5,1,3,2,4).reshape(2,8,h,w)
    expected = x+layer.scale*old[...,start:start+7,start:start+11].transpose(0,1)[None]
    torch.testing.assert_close(result,expected)
    params = [x,*layer.parameters()]
    v = torch.randn_like(result)
    for a,b in zip(torch.autograd.grad(result,params,v), torch.autograd.grad(expected,params,v)):
        torch.testing.assert_close(a,b)
