from itertools import product

import pytest
import torch

from vemgsbm.mri_transforms import ensemble_predictor, transform_volume


def test_rotations_and_flips_produce_16_unique_paired_geometries():
    volume = torch.arange(3 * 5 * 5).reshape(1, 1, 3, 5, 5)
    rectangular = volume[..., :3]
    views = set()
    for k, x, y, z in product(range(4), (False, True), (False, True), (False, True)):
        options = dict(flip_x=x, flip_y=y, flip_z=z)
        transformed = transform_volume(volume, k, **options)
        views.add(tuple(transformed.flatten().tolist()))
        view = transform_volume(rectangular, k, **options)
        assert torch.equal(transform_volume(view, k, inverse=True, **options), rectangular)
    assert len(views) == 16


@pytest.mark.parametrize("mode,views", [
    ("x4", tuple((0, x, y) for x, y in product((False, True), repeat=2))),
    ("x8", tuple((k, x, False) for k, x in product(range(4), (False, True)))),
])
def test_tta_is_equivariant_and_averages_inverse_hr_views(mode, views):
    volume = torch.arange(24, dtype=torch.float32).reshape(1, 1, 2, 3, 4)
    original = volume.clone()
    calls = []

    def predictor(lr, generator):
        calls.append((lr.shape, generator))
        # A position-dependent HR predictor is deliberately not equivariant.
        upscaled = lr.repeat_interleave(4, -2).repeat_interleave(4, -1)
        bias = torch.arange(upscaled.shape[-1]) + torch.arange(upscaled.shape[-2])[:, None] * 3
        return upscaled + bias

    generator = torch.Generator().manual_seed(17)
    predict = ensemble_predictor(predictor, mode)
    result = predict(volume, generator)
    assert len(calls) == len(views)
    assert all(active is generator for _, active in calls)
    assert result.shape == (1, 1, 2, 12, 16)
    assert torch.equal(volume, original)
    assert not torch.equal(result, predictor(volume, generator))

    for k, x, y in views:
        options = dict(flip_x=x, flip_y=y)
        transformed = transform_volume(volume, k, **options)
        assert torch.equal(predict(transformed, generator), transform_volume(result, k, **options))


def test_tta_none_preserves_original_and_invalid_modes_fail():
    predictor = lambda volume, generator: volume
    assert ensemble_predictor(predictor) is predictor
    with pytest.raises(ValueError, match="MRI TTA mode"):
        ensemble_predictor(predictor, "x16")


def test_d4_pairwise_reduction_is_exact_under_float32_cancellation():
    volume = torch.tensor([[1.e10, 3., 1., -1.e10], [0., 1.5, 2., .25],
                           [-1.e10, 5., .75, 1.e10]])[None,None,None]

    def predictor(lr, generator):
        output = lr.repeat_interleave(4,-2).repeat_interleave(4,-1)
        # Spatially biased deterministic predictor and a broad dynamic range
        # expose summation-order differences across D4 permutations.
        return output*.0001 + lr[..., :1, :1] + torch.arange(output.shape[-1])*.01

    predict = ensemble_predictor(predictor,'x8')
    prediction = predict(volume,None)
    for rotations,flip in product(range(4),(False,True)):
        view = transform_volume(volume,rotations,flip_x=flip)
        expected = transform_volume(prediction,rotations,flip_x=flip)
        assert torch.equal(predict(view,None),expected)
