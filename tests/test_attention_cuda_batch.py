"""Regression for the A800 SDPA batch-grid failure; CUDA checks run under sbatch."""
import sys

import pytest
import torch
from torch.nn import functional as F

from vemgsbm.hybrid import batched_attention, CrossSliceAttention, WindowAttention25D


def test_sequence_chunking_matches_outputs_and_gradients():
    torch.manual_seed(14)
    raw=[torch.randn(19,2,n,4,dtype=torch.float64,requires_grad=True) for n in (7,5,5)]
    chunked=[x.detach().clone().requires_grad_() for x in raw]
    expected=F.scaled_dot_product_attention(*raw)
    actual=batched_attention(*chunked,max_batch=4)
    torch.testing.assert_close(actual,expected,atol=1.e-12,rtol=1.e-12)
    weight=torch.randn_like(actual)
    (actual*weight).sum().backward();(expected*weight).sum().backward()
    for a,b in zip(raw,chunked):
        torch.testing.assert_close(a.grad,b.grad,atol=1.e-12,rtol=1.e-12)


def test_attention_limits_every_launch_and_keeps_tail(monkeypatch):
    launches=[]
    def identity(q,k,v):
        launches.append(q.shape[0]);return v
    monkeypatch.setattr(F,'scaled_dot_product_attention',identity)
    # Same batch expansion as the previously failing B32*64*64 cross-Z layer.
    q=torch.arange(131072,dtype=torch.float32).reshape(-1,1,1,1)
    out=batched_attention(q,q,q)
    torch.testing.assert_close(out,q,rtol=0,atol=0)
    assert launches==[16384]*8
    launches.clear();batched_attention(q[:32769],q[:32769],q[:32769])
    assert launches==[16384,16384,1]


def test_window_attention_uses_bounded_backend(monkeypatch):
    import vemgsbm.hybrid as hybrid
    layer=WindowAttention25D(4,2,4,True)
    original=hybrid.batched_attention
    launches=[]
    def bounded(q,k,v,**kwargs):
        launches.append(len(q));return original(q,k,v,max_batch=3,**kwargs)
    monkeypatch.setattr(hybrid,'batched_attention',bounded)
    x=torch.randn(2,4,3,9,11,requires_grad=True)
    layer(x).square().mean().backward()
    assert launches and torch.isfinite(x.grad).all()


def test_explicit_relative_attention_matches_masked_sdpa_outputs_and_gradients():
    torch.manual_seed(23)
    layer = CrossSliceAttention(12, 3).double()
    raw = [torch.randn(5, 3, 7, 4, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    raw.append(torch.randn(1, 3, 7, 7, dtype=torch.float64, requires_grad=True))
    copied = [value.detach().clone().requires_grad_() for value in raw]
    expected = F.scaled_dot_product_attention(*raw[:3], attn_mask=raw[3])
    output = layer._attend(*copied)
    torch.testing.assert_close(output, expected, atol=1.e-12, rtol=1.e-12)
    gradient = torch.randn_like(output)
    output.backward(gradient)
    expected.backward(gradient)
    for first, second in zip(raw, copied, strict=True):
        torch.testing.assert_close(first.grad, second.grad, atol=1.e-12, rtol=1.e-12)


def test_explicit_relative_attention_avoids_float16_score_overflow():
    layer = CrossSliceAttention(4, 2)
    query = torch.full((2, 2, 3, 2), 300., dtype=torch.float16, requires_grad=True)
    key = query.detach().clone().requires_grad_()
    value = torch.randn_like(query, requires_grad=True)
    bias = torch.zeros(1, 2, 3, 3, requires_grad=True)
    output = layer._attend(query, key, value, bias)
    torch.testing.assert_close(output, value.mean(dim=-2, keepdim=True).expand_as(value), atol=1.e-3, rtol=1.e-3)
    output.float().square().mean().backward()
    assert all(torch.isfinite(tensor.grad).all() for tensor in (query, key, value, bias))


def test_cross_slice_attention_runs_in_single_compiled_graph_with_bias_gradients():
    attention = CrossSliceAttention(8, 2)
    compiled = torch.compile(attention, backend='eager', fullgraph=True)
    x = torch.rand(2, 8, 3, 5, 7, requires_grad=True)
    result = compiled(x)
    torch.testing.assert_close(result, attention(x))
    result.square().mean().backward()
    assert attention.relative_bias.grad.abs().sum() > 0


@pytest.mark.parametrize('size',[0,-1,True,1.5])
def test_invalid_chunk_limits_rejected(size):
    x=torch.zeros(1,1,1,1)
    with pytest.raises(ValueError,match='positive integer'):
        batched_attention(x,x,x,size)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='A800 allocated GPU regression')
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_original_cuda_cross_z_shape_forward_backward(dtype):
    q=torch.randn(131072,4,7,16,device='cuda',dtype=dtype,requires_grad=True)
    k=torch.randn_like(q,requires_grad=True);v=torch.randn_like(q,requires_grad=True)
    result=batched_attention(q,k,v)
    result.square().mean().backward()
    torch.cuda.synchronize()
    assert result.shape==q.shape and torch.isfinite(result).all()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q,k,v))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='A800 allocated GPU regression')
def test_cuda_cross_slice_relative_bias_has_gradients():
    attention = CrossSliceAttention(64, 4).cuda()
    x = torch.randn(32, 64, 7, 24, 24, device='cuda', requires_grad=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        output = attention(x)
    output.square().mean().backward()
    assert torch.isfinite(attention.relative_bias.grad).all()
    assert attention.relative_bias.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available() or sys.platform != "linux",
                    reason="Linux CUDA Inductor regression")
def test_cuda_fullgraph_compiles_relative_attention_and_backpropagates():
    attention = CrossSliceAttention(64, 4).cuda()

    def block(value):
        return attention(value.cos()).sin()

    compiled = torch.compile(block, fullgraph=True)
    x = torch.randn(4, 64, 7, 16, 16, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = compiled(x).square().mean()
    loss.backward()
    assert torch.isfinite(attention.relative_bias.grad).all()
    assert attention.relative_bias.grad.abs().sum() > 0
