import copy
import hashlib
import json

import pytest
import torch

from vemgsbm.mri_v2_compare import comparison_configs,verify_identity


def checkpoint():
    return dict(format_version=6,config=dict(online_atlas=False,frequency_split=True,
        atlas_weight=.05,data={'train':{},'val':{}},sampling={'steps':8,'solver':'heun'}),
        jetatlas={'train_bank':True},jetatlas_state={'trained_router':True})


def test_paired_configs_change_only_online_switch_and_preserve_source():
    ck=checkpoint();original=copy.deepcopy(ck)
    cfg=comparison_configs(ck)
    assert cfg['offline']==ck['config']
    assert cfg['online']=={**cfg['offline'],'online_atlas':True}
    cfg['online']['sampling']['steps']=16
    assert ck==original and cfg['offline']['sampling']['steps']==8


def test_step_ablation_uses_four_modes_with_a_single_sampling_change():
    ck = checkpoint()
    ck['config'].update(model={'architecture': 'IsoHATBridge25D'})
    ck['config']['sampling'].update(steps=2, solver='euler')
    cfg = comparison_configs(ck, 'x4', step_ablation=True)
    assert list(cfg) == ['one_step', 'offline', 'online_atlas', 'offline_tta_x4']
    assert [value['sampling']['steps'] for value in cfg.values()] == [1, 2, 2, 2]
    assert [value['online_atlas'] for value in cfg.values()] == [False, False, True, False]
    assert [value.get('tta_mode', 'none') for value in cfg.values()] == ['none', 'none', 'none', 'x4']
    assert ck['config']['sampling']['steps'] == 2


@pytest.mark.parametrize("mode", ["x4", "x8"])
def test_tta_modes_use_the_same_sampling_and_independent_atlas_flags(mode):
    ck = checkpoint()
    ck["config"]["tta_mode"] = "x8"
    cfgs = comparison_configs(ck, mode)
    assert list(cfgs) == ["offline", "online_atlas", f"offline_tta_{mode}", f"online_atlas_tta_{mode}"]
    for name, cfg in cfgs.items():
        assert cfg["sampling"] == ck["config"]["sampling"]
        assert cfg["online_atlas"] == name.startswith("online_atlas")
        assert cfg.get("tta_mode", "none") == (mode if "_tta_" in name else "none")
    cfgs[f"online_atlas_tta_{mode}"]["sampling"]["steps"] = 7
    assert cfgs["offline"]["sampling"]["steps"] == ck["config"]["sampling"]["steps"] == 8
    ck["config"]["sampling"]["sampler_type"] = "sde"
    with pytest.raises(ValueError, match="deterministic ODE"):
        comparison_configs(ck, mode)


def test_multimode_comparison_uses_one_checkpoint_and_val_inventory(tmp_path, monkeypatch):
    from vemgsbm import mri_v2_compare as compare

    source = tmp_path / "best.pt"
    source.write_bytes(b"immutable checkpoint")
    inventory = tmp_path / "trainval.json.gz"
    inventory.touch()
    output = tmp_path / "results"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("GSBM_SCRATCH_DIR", str(scratch))
    identity = [dict(split="train", id="train", fingerprint="a"), dict(split="val", id="val", fingerprint="b")]
    ck = checkpoint()
    ck.update(epoch=35, data_identity=identity, jetatlas_state={},
              manifest_sha256=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest())
    ck["config"].update(train=dict(seed=17, validation_seed=23),
                        perceptual=dict(weights_dir=str(tmp_path)))
    val_cases, model = [object()], object()
    loads, modes = [], []

    def load_checkpoint(path):
        assert path == output / "checkpoint.pt"
        assert path.read_bytes() == source.read_bytes()
        loads.append(path)
        return ck

    def load_inventory(path, data, splits):
        assert path == inventory and splits == ("val",)
        return {"val": val_cases}, identity

    def validate(loaded, cases, config, context, folder, atlas, extractors):
        assert loaded is model and cases is val_cases
        modes.append((folder.name, config["online_atlas"], config.get("tta_mode", "none")))
        metrics = {key: len(modes) for key in
                   ("psnr", "ssim", "lpips", "fid", "local_variance_ratio", "textured_region_ssim")}
        return metrics, [{"case_id": "val"}]

    monkeypatch.setattr(compare, "load_checkpoint", load_checkpoint)
    monkeypatch.setattr(compare, "load_inventory", load_inventory)
    monkeypatch.setattr(compare, "build_models", lambda ck, device: (model, None))
    monkeypatch.setattr(compare, "load_extractors", lambda *args: None)
    monkeypatch.setattr(compare, "setup", lambda *args: None)
    monkeypatch.setattr(compare, "validate", validate)
    monkeypatch.setattr(compare.JetAtlasRegularizer, "from_payload", lambda payload: torch.nn.Identity())
    report = compare.run(source, inventory, output, "cpu", tta_mode="x4")
    assert len(loads) == 1
    assert modes == [
        ("offline", False, "none"), ("online_atlas", True, "none"),
        ("offline_tta_x4", False, "x4"), ("online_atlas_tta_x4", True, "x4"),
    ]
    assert not list(scratch.iterdir())
    assert report["identity"]["selection"] == "offline_VAL_best"
    assert report["identity"]["test_used"] is False
    assert report["online_minus_offline"]["psnr"] == 1
    assert report["offline_tta_minus_offline"]["psnr"] == 2
    assert report["online_tta_minus_online_atlas"]["psnr"] == 2
    mode_reports = [json.loads((output / name / "val.json").read_text()) for name, _, _ in modes]
    assert {row["checkpoint_sha256"] for row in mode_reports} == {report["identity"]["checkpoint_sha256"]}


@pytest.mark.parametrize('field,value', [
    ('format_version',5),('next_batch',2),('jetatlas',None),('jetatlas_state',None)])
def test_untrained_or_legacy_geometry_is_rejected(field,value):
    ck=checkpoint();ck[field]=value
    with pytest.raises(ValueError,match='exp3 checkpoint'):comparison_configs(ck)


def test_online_selected_checkpoint_and_test_contract_are_rejected():
    ck=checkpoint();ck['config']['online_atlas']=True
    with pytest.raises(ValueError):comparison_configs(ck)
    ck=checkpoint();ck['config']['data']['test']={}
    with pytest.raises(ValueError,match='TRAIN/VAL'):comparison_configs(ck)


def test_inventory_identity_must_be_exact_and_exclude_test():
    rows=[dict(split='train',id='a',fingerprint='x'),dict(split='val',id='b',fingerprint='y')]
    ck=dict(data_identity=rows,manifest_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
    verify_identity(ck,rows)
    with pytest.raises(ValueError,match='differs'):verify_identity(ck,[*rows[:-1],{**rows[-1],'fingerprint':'other'}])
    with pytest.raises(ValueError,match='TEST'):verify_identity(ck,[*rows,dict(split='test',id='c')])


def test_shared_metadata_preparation_preserves_exp1_and_training_budget(tmp_path):
    import gzip
    import importlib.util
    from pathlib import Path
    import yaml
    path=Path(__file__).resolve().parents[1]/'tools'/'mri_v2_prepare_shared.py'
    spec=importlib.util.spec_from_file_location('prepare_shared_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    root=Path(__file__).resolve().parents[1]
    source=tmp_path/'old';source.mkdir()
    cfg=yaml.safe_load((root/'configs/mri_v2_exp3_freq_gsbm_jetatlas_train.yaml').read_text())
    cfg['run_dir']=str(source/'exp3')
    protected={**cfg,'run_dir':str(source/'exp1')}
    (source/'exp1.yaml').write_text(yaml.safe_dump(protected))
    (source/'exp3.yaml').write_text(yaml.safe_dump(cfg))
    (source/'gate_passed').touch()
    with gzip.open(source/'trainval_inventory.json.gz','wt') as stream:
        json.dump({'data':cfg['data'],'splits':{'train':[{'id':'train'}],'val':[{'id':'val'}]}},stream)
    before={p.name:p.read_bytes() for p in source.iterdir()}
    with pytest.raises(ValueError,match='separate'):module.prepare(source,source/'exp1'/'nested')
    result=module.prepare(source,tmp_path/'new')
    actual=yaml.safe_load((tmp_path/'new'/'exp3.yaml').read_text())
    assert actual['train']==cfg['train'] and actual['online_atlas'] is False
    assert result['config_only_changed_run_dir']
    assert all((source/name).read_bytes()==value for name,value in before.items())
    assert (source/'trainval_inventory.json.gz').read_bytes()==(tmp_path/'new'/'trainval_inventory.json.gz').read_bytes()
