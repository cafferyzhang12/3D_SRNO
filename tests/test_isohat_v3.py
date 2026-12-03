import pytest
import torch

from vemgsbm.hybrid import (IsoHATBridge25D, OverlappingCrossAttention25D,
                           PixelUnshuffleXY, RHAG25D, WindowAttention25D)
from vemgsbm.mri_v2 import make_model


def small_model(**options):
    return IsoHATBridge25D(dim=8, groups=1, heads=2, bridge_width=8, refine_width=4, **options)


def test_pixel_phases_are_lossless_and_commute_with_native_grid_translation():
    codec = PixelUnshuffleXY()
    image = torch.arange(2 * 3 * 8 * 12).reshape(2, 1, 3, 8, 12).float()
    encoded = codec.encode(image)
    assert encoded.shape == (2, 16, 3, 2, 3)
    torch.testing.assert_close(encoded[:, 14], image[:, 0, :, 3::4, 2::4], rtol=0, atol=0)
    torch.testing.assert_close(codec.decode(encoded), image, rtol=0, atol=0)
    torch.testing.assert_close(codec.encode(image.roll((4, -4), (-2, -1))),
                               encoded.roll((1, -1), (-2, -1)), rtol=0, atol=0)


@pytest.mark.parametrize("codec", ["pixel_unshuffle", "haar"])
def test_atlas_uses_independent_physical_haar_coordinates(codec):
    model = small_model(state_codec=codec, use_band_whitening=True)
    model.set_band_statistics({
        "mean": torch.linspace(-.1, .1, 16),
        "std": torch.linspace(.1, .25, 16),
        "state_mean": torch.full((16,), .03),
        "state_std": torch.full((16,), .85),
    })
    residual = torch.randn(2, 1, 3, 20, 24)*.2
    bridge_state = model.normalize_state(model.codec.encode(residual)).requires_grad_()
    expected = model.normalize_haar(model.atlas_codec.encode(residual))
    actual = model.to_atlas_coefficients(bridge_state)
    torch.testing.assert_close(actual, expected, atol=3.e-6, rtol=2.e-6)
    torch.testing.assert_close(model.from_atlas_coefficients(actual), bridge_state, atol=2.e-6, rtol=2.e-6)
    actual.square().mean().backward()
    assert bridge_state.grad.abs().sum() > 0
    clone = small_model(state_codec=codec)
    clone.load_state_dict(model.state_dict())
    torch.testing.assert_close(clone.normalize_state(clone.codec.encode(residual)), bridge_state.detach())


def test_overlapping_attention_reads_neighboring_window_without_global_attention():
    overlap = OverlappingCrossAttention25D(4, heads=1, window_size=16)
    with torch.no_grad():
        overlap.query.weight.zero_()
        overlap.query.bias.zero_()
        overlap.key_value.weight.zero_()
        overlap.key_value.weight[4:].copy_(torch.eye(4))
        overlap.key_value.bias.zero_()
        overlap.projection.weight.copy_(torch.eye(4))
        overlap.projection.bias.zero_()
    base = torch.zeros(1, 4, 1, 16, 32)
    near = base.clone()
    near[:, 0, :, :2, 16:18] = 1.
    far = base.clone()
    far[:, 0, :, :2, 24:26] = 1.
    assert overlap(near)[0, 0, 0, 0, 0] > 0
    assert overlap(far)[0, 0, 0, 0, 0] == 0


def test_isohat_keeps_full_grid_and_trains_window_z_and_hr_parameters():
    torch.manual_seed(12)
    model = small_model(use_band_whitening=False, refinement_chunk=1)
    lr = torch.rand(2, 1, 3, 16, 19)
    base = model.prepare_base(lr)
    condition = model.lr_encoder(lr)
    assert condition.shape == (2, 8, 3, 16, 19)
    state = model.initial_state(lr, base)
    endpoint, features = model(state, condition, .25)
    assert endpoint.shape == (2, 16, 3, 16, 19)
    assert features.shape == condition.shape
    prediction = model.decode_prediction(endpoint, base, condition, bridge_features=features)
    assert prediction.shape == (2, 1, 3, 64, 76)
    prediction.square().mean().backward()
    group = model.lr_encoder.groups[0]
    assert group.shifted.shifted and not group.regular.shifted
    assert group.regular.window_size == group.shifted.window_size == group.overlap.window_size == 16
    assert group.local_3d.groups == 8 and group.local_3d.kernel_size == (3, 3, 3)
    for parameter in (model.lr_encoder.stem.weight, group.regular.qkv.weight, group.shifted.qkv.weight,
                      group.overlap.key_value.weight, group.cross_slice.relative_bias, group.local_3d.weight,
                      model.state.bias, model.time[0].weight, model.refinement.output.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_euler_restoration_reuses_encoder_and_keeps_true_haar_ll_in_online_atlas():
    model = small_model(use_band_whitening=False, window_size=4).eval()
    torch.nn.init.zeros_(model.refinement.output.weight)
    lr = torch.rand(1, 1, 3, 8, 8)
    base = model.prepare_base(lr)
    encodes, times = [], []
    condition_handle = model.lr_encoder.register_forward_pre_hook(lambda *args: encodes.append(1))
    model_handle = model.register_forward_pre_hook(lambda _, args: times.append(args[2]))
    offline = model.restore(lr, base, steps=2)
    assert encodes == [1] and times == [0., .5]
    condition_handle.remove()
    model_handle.remove()

    class Atlas:
        def __init__(self):
            self.calls = 0

        def inference_refine(self, coefficients, native_lr, tau_eb):
            self.calls += 1
            assert native_lr is lr and tau_eb == model.eb_tau
            adjusted = coefficients.clone()
            adjusted[:, :1] += 20.
            adjusted[:, 1:2] += .1
            return adjusted

    atlas = Atlas()
    online = model.restore(lr, base, steps=2, atlas=atlas)
    assert atlas.calls == 1
    difference = model.atlas_codec.encode(online-offline)
    expected = torch.zeros_like(difference)
    expected[:, 1:2] = .1
    torch.testing.assert_close(difference, expected, atol=6.e-7, rtol=1.e-5)


def test_partial_checkpointing_matches_plain_trunk_gradients(monkeypatch):
    import vemgsbm.hybrid as hybrid

    settings = dict(dim=8, groups=6, heads=2, window_size=4, bridge_width=8,
                    refine_width=4, use_band_whitening=False)
    plain = IsoHATBridge25D(**settings, gradient_checkpointing="refinement_only")
    partial = IsoHATBridge25D(**settings, gradient_checkpointing=2)
    partial.load_state_dict(plain.state_dict())
    checkpointed = []
    original = hybrid.checkpoint

    def record(module, *args, **kwargs):
        if isinstance(module, RHAG25D):
            checkpointed.append(module)
        return original(module, *args, **kwargs)

    monkeypatch.setattr(hybrid, "checkpoint", record)
    lr = torch.rand(1, 1, 2, 4, 6)
    expected = plain.lr_encoder(lr)
    actual = partial.lr_encoder(lr)
    torch.testing.assert_close(actual, expected)
    assert checkpointed == [partial.lr_encoder.groups[1], partial.lr_encoder.groups[4]]
    expected.square().mean().backward()
    actual.square().mean().backward()
    for parameter, reference in zip(partial.lr_encoder.parameters(), plain.lr_encoder.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, reference.grad)


def test_mixed_windows_and_selective_overlap_preserve_all_slice_and_shifted_blocks():
    settings = dict(architecture='IsoHATBridge25D', dim=8, groups=6, heads=2,
                    bridge_width=8, refine_width=4)
    sizes = [8,16,8,16,8,16]
    flags = [False,True,False,True,False,True]
    cfg = {'model': dict(settings, window_sizes=sizes, use_overlap=flags), 'sampling': {'steps': 2}}
    mixed = make_model(cfg)
    for index, (block, size, use_overlap) in enumerate(zip(mixed.lr_encoder.groups, sizes, flags, strict=True)):
        assert block.regular.window_size == block.shifted.window_size == size
        assert block.shifted.shifted
        assert isinstance(block.overlap, OverlappingCrossAttention25D) == use_overlap
        assert block.local_3d.kernel_size == (3,3,3)
        assert block.cross_slice.relative_bias.requires_grad
        assert any(key.startswith(f'lr_encoder.groups.{index}.overlap.') for key in mixed.state_dict()) == use_overlap

    # Old configurations still construct a strict-loadable v3.0 state layout.
    old = make_model({'model': settings, 'sampling': {'steps': 2}})
    explicit = make_model({'model': dict(settings, window_sizes=[16]*6, use_overlap=[True]*6,
                                         bridge_blocks=1), 'sampling': {'steps': 2}})
    assert 'bridge.norm.weight' in old.state_dict()
    explicit.load_state_dict(old.state_dict(), strict=True)
    for block in explicit.lr_encoder.groups:
        assert isinstance(block.overlap, OverlappingCrossAttention25D) and block.overlap.window_size == 16


def test_spatial_bridge_96_backpropagates_through_both_gated_blocks_and_attention():
    model = IsoHATBridge25D(dim=8, groups=1, heads=4, window_size=4, use_overlap=False,
                            bridge_width=96, bridge_blocks=2, bridge_window_size=8,
                            refine_width=4, use_band_whitening=False, gradient_checkpointing=False)
    model.train()
    lr = torch.rand(2,1,3,9,10)
    condition = model.lr_encoder(lr)
    base = model.prepare_base(lr)
    state = model.initial_state(lr, base)
    start, _ = model(state, condition, 0.)
    endpoint, features = model(.5*start.detach(), condition, .5)
    assert endpoint.shape == (2,16,3,9,10) and features.shape == (2,96,3,9,10)
    assert isinstance(model.bridge[1], WindowAttention25D) and model.bridge[1].window_size == 8
    assert not torch.equal(endpoint, start)
    prediction = model.decode_prediction(endpoint, base, condition, bridge_features=features)
    assert prediction.shape == (2,1,3,36,40)
    prediction.square().mean().backward()
    for p in (model.bridge[0].project.weight, model.bridge[1].qkv.weight, model.bridge[2].project.weight,
              model.time[0].weight, model.endpoint.weight, model.refinement.first.weight):
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0


def test_mixed_graph_supports_new_z_xy_shapes_and_runtime_checkpoint_switch():
    model = IsoHATBridge25D(dim=4, groups=2, heads=1, window_sizes=[4,8], use_overlap=[False,True],
                            bridge_width=8, bridge_blocks=2, bridge_window_size=4,
                            refine_width=4, gradient_checkpointing=1).train()
    original_parameters = tuple(id(p) for p in model.parameters())
    compiled = torch.compile(model.lr_encoder, backend='eager', fullgraph=True)
    first = torch.rand(1,1,7,4,5)
    torch.testing.assert_close(compiled(first), model.lr_encoder(first))
    assert model.lr_encoder.checkpoint_groups == {1}
    model.set_gradient_checkpointing(True)
    assert model.lr_encoder.checkpoint_groups == {0,1}
    assert tuple(id(p) for p in model.parameters()) == original_parameters
    second = torch.rand(1,1,5,8,10)
    actual = compiled(second)
    assert actual.shape == (1,4,5,8,10)
    torch.testing.assert_close(actual, model.lr_encoder(second))
    actual.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.lr_encoder.parameters())


def test_mixed_checkpoint_policy_prefers_ocab_and_larger_windows():
    settings = dict(dim=8, groups=6, heads=2, bridge_width=8, refine_width=4)
    mixed = IsoHATBridge25D(**settings, window_sizes=[8,16,8,16,8,16],
                            use_overlap=[False,True,False,True,False,True], gradient_checkpointing=1)
    assert mixed.lr_encoder.checkpoint_groups == {3}
    mixed.set_gradient_checkpointing(2)
    assert mixed.lr_encoder.checkpoint_groups == {1,5}
    mixed.set_gradient_checkpointing(4)
    assert mixed.lr_encoder.checkpoint_groups == {1,2,3,5}
    mixed.set_gradient_checkpointing('refinement_only')
    assert not mixed.lr_encoder.checkpoint_groups

    # First compare overlap and then window size within the same tier.
    different = IsoHATBridge25D(**settings, window_sizes=[4,16,8,8,8,4],
                                use_overlap=[True,True,False,False,False,False], gradient_checkpointing=1)
    assert different.lr_encoder.checkpoint_groups == {1}
    different.set_gradient_checkpointing(2)
    assert different.lr_encoder.checkpoint_groups == {0,1}

    uniform = IsoHATBridge25D(**settings)
    for count in range(1,6):
        uniform.set_gradient_checkpointing(count)
        assert uniform.lr_encoder.checkpoint_groups == {(2*i+1)*6//(2*count) for i in range(count)}


@pytest.mark.parametrize('options,match', [({'window_sizes': []}, 'window_sizes'),
                                          ({'window_sizes': [7]}, 'even window'),
                                          ({'use_overlap': [1]}, 'boolean'),
                                          ({'bridge_blocks': True}, 'bridge blocks')])
def test_invalid_isohat_architecture_overrides_fail_early(options, match):
    with pytest.raises(ValueError, match=match):
        small_model(**options)
