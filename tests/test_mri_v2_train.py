import copy
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vemgsbm import mri_perceptual, mri_v2_train
from vemgsbm.runtime import fingerprint, load_checkpoint


def test_ddp_layout_distinguishes_single_channel_stem_from_depthwise_refinement():
    stem = torch.nn.Conv3d(1, 24, 3)
    depthwise = torch.nn.Conv3d(24, 24, (3, 1, 1), groups=24)
    module = torch.nn.Sequential(stem, depthwise)
    mri_v2_train._cuda_convolution_layout(module)
    assert stem.weight.stride() == (27, 27, 9, 3, 1)
    assert depthwise.weight.stride() == (3, 1, 1, 1, 1)


class TinyDataset:
    all_cases = ()

    def __init__(self):
        self.loaded = []

    def __len__(self):
        return 5

    def __getitem__(self, key):
        epoch, index = key
        self.loaded.append((epoch, index))
        return {"lr": torch.tensor(0.1 * index), "hr": torch.tensor(0.2 * (index + epoch)), "id": "train"}


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def set_band_statistics(self, stats):
        pass


class TinyObjective(torch.nn.Module):
    has_unused_parameters = False

    def __init__(self, model, cfg, atlas, paired):
        super().__init__()
        self.model = model

    def forward(self, lr, hr, case_ids):
        perturbation = 0.1 * (torch.rand(()) + random.random() + np.random.rand())
        loss = (lr * self.model.weight + perturbation - hr).square().mean()
        return {"loss": loss, "error": loss.detach().sqrt()}


def test_mid_epoch_resume_restores_used_patches_rng_optimizer_and_ema(tmp_path, monkeypatch):
    setup = dict(epochs=2, batch_size=2, workers=0, accumulation_steps=2,
                 seed=17, threads=torch.get_num_threads(), learning_rate=0.1, warmup_epochs=0,
                 clip_grad_norm=1., baseline_psnr=32., save_every_updates=1,
                 val_every_epochs=2, val_final_epochs=0)
    run_dir = tmp_path / "uninterrupted"
    cfg = dict(run_dir=str(run_dir), train=setup, loss={}, perceptual={"weights_dir": str(tmp_path)},
               base_interpolation="bicubic", data={"patch_size": [1, 16, 16]})
    dataset = TinyDataset()
    val_epochs = []
    monkeypatch.setattr(mri_v2_train, "read_config", lambda _: cfg)
    monkeypatch.setattr(mri_v2_train, "make_model", lambda _: TinyModel())
    monkeypatch.setattr(mri_v2_train, "V2Objective", TinyObjective)
    monkeypatch.setattr(mri_v2_train, "training_data",
                        lambda *a, **kw: (dataset, dataset, "digest", [{"split": "train"}]))
    monkeypatch.setattr(mri_v2_train, "prepare_train_geometry", lambda *a: {
        "statistics": {}, "jetatlas": None, "contract": mri_v2_train.geometry_contract(cfg, "digest"),
    })
    monkeypatch.setattr(mri_perceptual, "load_extractors", lambda *a: (torch.nn.Identity(), None))

    def validate(model, *args):
        val_epochs.append(float(model.weight))
        return dict(psnr=32., ssim=.95, lpips=.01, fid=1.), []

    monkeypatch.setattr(mri_v2_train, "validate", validate)
    expected = mri_v2_train.run("ignored", device="cpu")
    full_order = dataset.loaded[:]
    complete = load_checkpoint(run_dir / "last.pt")
    assert len(val_epochs) == 1
    assert not (run_dir / "val_epoch_0001.json").exists()
    assert (run_dir / "val_epoch_0002.json").exists()

    run_dir = tmp_path / "resumed"
    cfg["run_dir"] = str(run_dir)
    dataset.loaded.clear()
    atomic_save = mri_v2_train.atomic_save

    def interrupt_after_save(value, path, **kwargs):
        atomic_save(value, path, **kwargs)
        if path.name == "last.pt" and value["next_batch"] == 2:
            raise InterruptedError("simulated shutdown after durable checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(mri_v2_train, "atomic_save", interrupt_after_save)
        with pytest.raises(InterruptedError, match="simulated shutdown"):
            mri_v2_train.run("ignored", device="cpu")
    before_resume = load_checkpoint(run_dir / "last.pt")
    assert (before_resume["epoch"], before_resume["next_batch"], before_resume["ema_updates"]) == (0, 2, 1)
    assert len(dataset.loaded) == 4

    assert mri_v2_train.run("ignored", device="cpu", resume=run_dir / "last.pt") == expected
    assert dataset.loaded == full_order
    after_resume = load_checkpoint(run_dir / "last.pt")
    assert after_resume["ema_updates"] == complete["ema_updates"] == 4
    assert after_resume["history"] == complete["history"]
    for key in ("model", "ema_model", "optimizer", "scheduler"):
        assert after_resume[key] == complete[key]

    best = run_dir / "best.pt"
    mri_v2_train.run("ignored", device="cpu", resume=best, evaluate=True)
    assert json.loads((run_dir / "final_val.json").read_text())["checkpoint_sha256"] == fingerprint(best)


@pytest.mark.parametrize('save_stage,save_cursor', [(1,0), (2,1)])
def test_two_stage_training_resume_and_shared_validation(tmp_path, monkeypatch, save_stage, save_cursor):
    settings = dict(epochs=1,batch_size=2,workers=0,accumulation_steps=2,
                    seed=17,threads=1,learning_rate=.1,warmup_epochs=0,clip_grad_norm=1.,
                    baseline_psnr=32.,save_every_updates=1,val_every_epochs=2,val_final_epochs=0)
    settings['stage2'] = dict(epochs=2,samples_per_epoch=5,batch_size=3,accumulation_steps=1,
                              learning_rate=.023,patch_size=[5,512,512],loss={'ssim':1.2},
                              gradient_checkpointing=2,refinement_chunk=4)
    cfg = dict(run_dir=str(tmp_path/'reference'),train=settings,loss={'ssim':.85,'charbonnier':1.},
               model={'architecture':'IsoHATBridge25D','gradient_checkpointing':1,'refinement_chunk':8},
               perceptual={'weights_dir':str(tmp_path)},base_interpolation='bicubic',
               data={'scale':4,'patch_size':[7,256,256]},evaluation={'patch_size':[5,512,512]})
    original_cfg = copy.deepcopy(cfg)
    train, full = TinyDataset(), TinyDataset()
    train.patch_size, full.patch_size = cfg['data']['patch_size'], settings['stage2']['patch_size']
    train.cases = full.cases = [SimpleNamespace(id='train')]
    calls, stage_optimizers = [], []

    class ProgressiveModel(TinyModel):
        gradient_checkpointing = 1
        refinement_chunk = 8

        def set_gradient_checkpointing(self, value):
            self.gradient_checkpointing = value

    class ProgressiveObjective(TinyObjective):
        def __init__(self, model, stage_cfg, atlas, paired):
            super().__init__(model,stage_cfg,atlas,paired)
            calls.append(('loss',stage_cfg['loss']['ssim'],model.gradient_checkpointing,model.refinement_chunk))

        def set_epoch(self, epoch):
            pass

    monkeypatch.setattr(mri_v2_train,'read_config',lambda _: cfg)
    monkeypatch.setattr(mri_v2_train,'make_model',lambda _: ProgressiveModel())
    monkeypatch.setattr(mri_v2_train,'V2Objective',ProgressiveObjective)
    monkeypatch.setattr(mri_v2_train,'training_data',lambda *args,**kwargs:
                        (train, train, 'digest', [{'split':'train'}]))

    def build_full(stage_cfg, split, cases, **kwargs):
        assert split == 'train' and cases is train.all_cases
        assert stage_cfg['data']['patch_size'] == [7,256,256]
        assert stage_cfg['train']['patch_size'] == [5,512,512]
        assert stage_cfg['train']['require_full_plane']
        return full

    monkeypatch.setattr(mri_v2_train,'build_mri_split_dataset',build_full)
    monkeypatch.setattr(mri_v2_train,'prepare_train_geometry',lambda *args: {
        'statistics':{},'jetatlas':None,'contract':mri_v2_train.geometry_contract(cfg,'digest'),
    })
    monkeypatch.setattr(mri_perceptual,'load_extractors',lambda *args: (torch.nn.Identity(),None))

    def validate(model,cases,validation_cfg,*args):
        assert validation_cfg['data']['patch_size'] == [7,256,256]
        assert mri_v2_train.evaluation_config(validation_cfg)['data']['patch_size'] == [5,512,512]
        calls.append(('val',float(model.weight.detach())))
        return dict(psnr=32.,ssim=.95,lpips=.01,fid=1.), []

    create_optimizer = mri_v2_train._optimizer

    def optimizer(params, stage_settings, device):
        stage_optimizers.append((stage_settings['learning_rate'],float(params[0].detach())))
        return create_optimizer(params,stage_settings,device)

    monkeypatch.setattr(mri_v2_train,'validate',validate)
    monkeypatch.setattr(mri_v2_train,'_optimizer',optimizer)
    result = mri_v2_train.run('ignored',device='cpu')
    reference = load_checkpoint(tmp_path/'reference'/'last.pt')
    assert cfg == original_cfg
    assert [x for x in calls if x[0] == 'loss'] == [('loss',.85,1,8),('loss',1.2,2,4)]
    assert len([x for x in calls if x[0] == 'val']) == 3
    assert stage_optimizers == [(.1,1.),(.023,calls[1][1])]
    assert [row['stage'] for row in reference['history']] == [1,2,2]
    assert reference['ema_updates'] == 6
    assert all((tmp_path/'reference'/f'val_epoch_{i:04}.json').is_file() for i in range(1,4))

    cfg['run_dir'] = str(tmp_path/'interrupted')
    save = mri_v2_train.atomic_save

    def interrupt(value,path,**kwargs):
        save(value,path,**kwargs)
        if path.name == 'last.pt' and (value['stage'],value['next_batch']) == (save_stage,save_cursor):
            raise InterruptedError('simulated stage interruption')

    with monkeypatch.context() as patch:
        patch.setattr(mri_v2_train,'atomic_save',interrupt)
        with pytest.raises(InterruptedError,match='simulated stage interruption'):
            mri_v2_train.run('ignored',device='cpu')
    last = tmp_path/'interrupted'/'last.pt'
    assert mri_v2_train.run('ignored',device='cpu',resume=last) == result
    resumed = load_checkpoint(last)
    for key in ('epoch','stage','history','ema_updates','model','ema_model','optimizer','scheduler'):
        assert resumed[key] == reference[key]
    assert all((last.parent/f'val_epoch_{i:04}.json').is_file() for i in range(1,4))


def test_perceptual_observer_reuses_decoded_hq_without_changing_metrics(monkeypatch):
    paths = ("a", "b", "c")
    volume = np.stack([np.full((8, 8), 0.1 * i, dtype=np.float32) for i in range(3)])
    reads = []
    observations = []
    case = SimpleNamespace(hq=paths, scale=2, lr_shape=(4, 4), normalization_scale=255,
                           normalization_offset=0, channel_policy="native", bits=8)

    def read_plane(path, *args):
        reads.append(path)
        return volume[paths.index(path)]

    monkeypatch.setattr(mri_perceptual, "read_plane", read_plane)
    paired = lambda pred, truth: (pred - truth).square().mean((1, 2, 3))
    features = lambda values: (values.float().mean((2, 3)),)
    pred = mri_perceptual.FeatureMoments(3)
    ref = mri_perceptual.FeatureMoments(3)
    metrics = mri_perceptual.consume_case(
        volume, case, paired, features, pred, ref, "cpu", 2,
        observe=lambda p, y: observations.append((p.copy(), y.copy())),
    )
    assert reads == list(paths)
    for p, y in observations:
        np.testing.assert_array_equal(p, y)
    assert metrics == {"lpips_sum": 0., "slice_count": 3, "lpips": 0.}
    np.testing.assert_array_equal(pred.outer, ref.outer)
