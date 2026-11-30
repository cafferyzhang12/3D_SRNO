import torch
from torch import nn
import pytest

from vemgsbm.frequency_bridge import integrate_frequency_bridge, self_conditioned_bridge_state
from vemgsbm.momentum.model import HaarXY
from vemgsbm.mri_v2 import V2Objective
from vemgsbm.mri_v2_losses import ReconstructionLoss
from vemgsbm.mri_v2_train import prepare_train_geometry


class RecordingBridge(nn.Module):
    sigma_bridge = 0.
    frequency_split = True
    state_codec = 'haar'

    def __init__(self):
        super().__init__()
        self.codec = HaarXY()
        self.atlas_codec = self.codec
        self.scalar = nn.Parameter(torch.tensor(.8))
        self.encoder_calls = 0
        self.states = []
        self.times = []
        self.decoded = []
        self.atlas_inputs = []

    def prepare_base(self, lr):
        return lr.repeat_interleave(4, -2).repeat_interleave(4, -1)

    def lr_encoder(self, lr):
        self.encoder_calls += 1
        return lr

    def normalize_state(self, state):
        return state

    def to_atlas_coefficients(self, state):
        self.atlas_inputs.append(state)
        return state*2

    def forward(self, state, condition, time, **kwargs):
        self.states.append(state)
        self.times.append(time)
        return state*self.scalar + self.scalar*.01, condition*self.scalar

    def decode_prediction(self, state, base, condition, *, bridge_features):
        self.decoded.append(bridge_features)
        return base+self.codec.decode(state)+self.prepare_base(bridge_features)*.1

    def set_band_statistics(self, stats):
        self.stats = stats


class RecordingAtlas(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(.1))
        self.calls = []

    def forward(self, prediction, target, case_ids, *, lr_features, state, reference):
        self.calls.append((prediction, target, case_ids, lr_features, state, reference))
        return {'loss': self.scale*(prediction-target).square().mean()}


def config():
    return dict(model={'architecture':'IsoHATBridge25D'}, base_interpolation='bicubic',
                data={'patch_size':[1,12,12]}, atlas_weight=.02,
                train=dict(seed=4,workers=0,bridge_weight=.8,bridge_warmup_epochs=2,atlas_warmup_epochs=5),
                loss=dict(charbonnier=1.,ssim=.8,msssim=.15,grad_l1=.1))


def test_curriculum_runs_shared_hr_head_for_both_bridge_predictions():
    torch.manual_seed(8)
    model, atlas = RecordingBridge(), RecordingAtlas()
    objective = V2Objective(model,config(),atlas)
    lr = torch.rand(2,1,2,4,4)
    hr = torch.rand(2,1,2,16,16)
    cases = ['train-a','train-b']

    assert objective.has_unused_parameters
    initial = objective(lr,hr,cases)
    assert len(model.decoded) == 1 and model.encoder_calls == 1 and not atlas.calls
    assert initial['bridge_scale'] == initial['atlas_scale'] == 0
    assert initial['bridge_grad_l1'] == 0

    objective.set_epoch(1.)
    ramped = objective(lr,hr,cases)
    assert ramped.keys() == initial.keys()
    assert ramped['bridge_scale'].item() == pytest.approx(.4)
    assert ramped['atlas_scale'].item() == pytest.approx(.004)
    assert len(model.decoded) == 3 and model.encoder_calls == 2 and len(atlas.calls) == 1
    assert model.times[-2] == 0
    time = model.times[-1][:,None,None,None,None]
    target = model.codec.encode(hr-model.prepare_base(lr))
    torch.testing.assert_close(model.states[-1],time*target)
    _, atlas_target, seen_cases, seen_lr, atlas_state, seen_hr = atlas.calls[-1]
    torch.testing.assert_close(atlas_target,2*target)
    torch.testing.assert_close(atlas_state,2*time*(model.states[-1]*model.scalar + model.scalar*.01))
    assert seen_cases == cases and seen_lr is lr and seen_hr is hr
    for name in ('charbonnier','ssim','msssim','grad_l1'):
        assert ramped[f'bridge_{name}'].requires_grad
        assert ramped[f'start_{name}'].requires_grad
    ramped['loss'].backward()
    assert model.scalar.grad.abs() > 0 and atlas.scale.grad.abs() > 0

    objective.set_epoch(5.)
    assert objective.bridge_scale == .8 and objective.atlas_scale == .02
    objective.set_epoch(100.)
    assert objective.bridge_scale == .8 and objective.atlas_scale == .02


def test_self_conditioning_matches_euler_midpoint_and_reads_hr_once():
    model, atlas = RecordingBridge(), RecordingAtlas()
    cfg = config()
    cfg['train'].update(self_conditioned_bridge=True, start_residual_weight=.25)
    original_atlas = atlas.forward
    atlas.forward = lambda prediction, target, cases, **kw: original_atlas(
        prediction, target, cases, state=None, **kw)
    objective = V2Objective(model,cfg,atlas)
    hr_calls = []
    objective.reconstruction.register_forward_hook(
        lambda module, args, kwargs, output: hr_calls.append((len(args[0]), kwargs)), with_kwargs=True)
    lr = torch.rand(4,1,2,4,4)
    hr = torch.rand(4,1,2,16,16)
    cases = ['train-a','train-b','train-c','train-d']

    assert not objective.has_unused_parameters
    before = objective(lr,hr,cases)
    before['loss'].backward()
    assert atlas.scale.grad == 0 and model.scalar.grad.abs() > 0
    assert not atlas.calls and hr_calls == [(4,{})]
    objective.zero_grad()
    objective.set_epoch(5.)

    measured = objective(lr,hr,cases)
    interior = model.states[-1]
    assert hr_calls[-1] == (4,{'split_at':2})
    assert len(hr_calls) == len(model.decoded) == model.encoder_calls == 2
    assert model.times == [0.,0.,.5]
    assert not interior.requires_grad
    assert measured['start_residual'].requires_grad
    predicted_endpoint, coordinate_target, seen_cases, seen_lr, _, seen_hr = atlas.calls[-1]
    torch.testing.assert_close(coordinate_target, 2*model.codec.encode(hr-model.prepare_base(lr)))
    torch.testing.assert_close(predicted_endpoint[:2], 2*(model.scalar*.01).expand_as(predicted_endpoint[:2]))
    assert seen_cases == cases and seen_lr is lr and seen_hr is hr

    endpoint = lambda x, t: model(x,lr[2:],t)
    expected, _ = integrate_frequency_bridge(endpoint, torch.zeros_like(interior), 2,
                                             solver='euler', return_aux=True)
    torch.testing.assert_close(interior, model.states[-1], atol=0, rtol=0)
    torch.testing.assert_close(predicted_endpoint[2:], 2*expected)
    objective(lr, 1-hr, cases)
    torch.testing.assert_close(interior, model.states[-1], atol=0, rtol=0)
    assert measured['start_ssim'].requires_grad and measured['bridge_ssim'].requires_grad
    measured['loss'].backward()
    assert model.scalar.grad.abs() > 0 and atlas.scale.grad.abs() > 0


def test_training_bridge_noise_perturbs_at_most_half_without_haar_ll():
    endpoint = torch.rand(5,16,2,3,4, requires_grad=True)
    midpoint, time = self_conditioned_bridge_state(endpoint)
    torch.testing.assert_close(midpoint, endpoint.detach()*.5, atol=0, rtol=0)
    assert time == .5 and not midpoint.requires_grad
    torch.manual_seed(4)
    noisy, _ = self_conditioned_bridge_state(endpoint, sigma=.03, preserve_ll=True)
    torch.manual_seed(4)
    identical, _ = self_conditioned_bridge_state(endpoint, sigma=.03, preserve_ll=True)
    torch.testing.assert_close(noisy, identical, atol=0, rtol=0)
    torch.testing.assert_close(noisy[:,:1], midpoint[:,:1], atol=0, rtol=0)
    assert (noisy != midpoint).flatten(1).any(1).sum().item() == 2


def test_split_shared_reconstruction_matches_terms_and_gradients_of_two_calls():
    torch.manual_seed(17)
    loss = ReconstructionLoss({'grad_l1':.1})
    prediction = torch.rand(3,1,2,19,17,requires_grad=True)
    reference = torch.rand_like(prediction)
    combined = loss(prediction,reference,split_at=1)
    separate = (loss(prediction[:1],reference[:1]),loss(prediction[1:],reference[1:]))
    for observed, expected in zip(combined,separate,strict=True):
        assert observed.keys() == expected.keys()
        for key in observed:
            torch.testing.assert_close(observed[key],expected[key],atol=5.e-7,rtol=1.e-6)
    def gradient(groups, retain_graph):
        value = groups[0]['loss']+.5*groups[1]['loss']
        return torch.autograd.grad(value,prediction,retain_graph=retain_graph)[0]
    torch.testing.assert_close(gradient(combined,True),gradient(separate,False),atol=1.e-7,rtol=1.e-5)


def test_sobel_charbonnier_respects_constant_offsets_and_has_edge_gradient():
    truth = torch.zeros(1,1,2,8,8)
    prediction = torch.zeros_like(truth)
    prediction[:, :, :, 3:] = 1
    prediction.requires_grad_()
    loss = ReconstructionLoss({'grad_l1':.1})
    edge = loss(prediction,truth)['grad_l1']
    torch.testing.assert_close(loss(prediction+1,truth)['grad_l1'],edge)
    torch.testing.assert_close(loss(truth,truth)['grad_l1'],torch.zeros_like(edge))
    assert edge > 0
    edge.backward()
    assert prediction.grad.isfinite().all() and prediction.grad.abs().sum() > 0
    assert 'grad_l1' not in ReconstructionLoss()(truth,truth)


def test_phase_bridge_can_return_terminal_condition_and_keep_every_corrected_channel():
    state = torch.zeros(1,16,1,3,3)
    terminal = torch.ones_like(state)
    calls = []

    def predict(x, time):
        calls.append(time)
        return terminal, x

    corrected, auxiliary = integrate_frequency_bridge(
        predict,state,steps=2,solver='euler',shrink=lambda x,t:x+t,
        preserve_ll=False,return_aux=True)
    assert calls == [0.,.5]
    torch.testing.assert_close(auxiliary,terminal)
    torch.testing.assert_close(corrected,2*terminal)


class GeometryDataset:
    split = 'train'
    augment = True
    samples_per_volume = 3

    def __len__(self):
        return self.samples_per_volume

    def set_epoch(self, epoch):
        assert epoch == 0

    def __getitem__(self, index):
        assert not self.augment
        return dict(lr=torch.zeros(1,1,3,3),
                    hr=torch.arange(144).float().reshape(1,1,12,12)/143, id=f'train-{index}')


def test_isohat_geometry_whitens_shared_phases_and_keeps_haar_statistics_separate():
    cfg = config()
    cfg['atlas_weight'] = 0.
    dataset = GeometryDataset()
    model = RecordingBridge()
    bank = prepare_train_geometry(model,dataset,cfg,'cpu','train-identity')
    stats = bank['statistics']
    assert dataset.augment
    assert stats['identity']['split'] == 'train'
    assert bank['contract']['state_codec'] == 'pixel_unshuffle'
    torch.testing.assert_close(stats['state_mean'],torch.full((16,),.5))
    torch.testing.assert_close(stats['state_std'],stats['state_std'][0].expand(16))
    assert stats['mean'][0] != stats['state_mean'][0]
    assert not torch.equal(stats['mean'],stats['state_mean'])
