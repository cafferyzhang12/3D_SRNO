import importlib.util
import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from vemgsbm.mri_data import PairedMRIPatchDataset, _train_memmap_manifest, index_cases
from vemgsbm.mri_inventory import prepare_inventory


def _packer():
    path = Path(__file__).resolve().parents[1] / "tools" / "mri_pack_memmap.py"
    spec = importlib.util.spec_from_file_location("mri_pack_memmap_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _case(root, name, shape=(6, 7), rgb=False, scale=2, frames=(0, 1, 2, 7, 8, 9), bits=8):
    rng = np.random.default_rng(391)
    for kind, factor in (("lq", 1), ("hq", scale)):
        directory = root / kind / name
        directory.mkdir(parents=True)
        for number in frames:
            size = tuple(s * factor for s in shape)
            if bits == 16:
                plane = rng.integers(0, 65536, size, dtype=np.uint16)
                plane[0, :6] = [0, 1, 256, 32767, 32768, 65535]
            else:
                plane = rng.integers(17, 233, size, dtype=np.uint8)
            if rgb:
                plane = np.repeat(plane[..., None], 3, axis=-1)
            Image.fromarray(plane).save(directory / f"slice{number}.png")


def test_uint8_manifest_matches_legacy_digest(tmp_path):
    _case(tmp_path, "legacy", shape=(64, 64), scale=4, frames=range(3))
    case, = index_cases(tmp_path / "lq", tmp_path / "hq", scale=4)
    # Remove path/mtime variation before comparing against the original uint8 packer.
    manifest = _train_memmap_manifest([replace(case, fingerprint="static")])
    assert manifest["manifest_sha256"] == "b577bd3e55a5b1293058b007cbcae9bb8940fb19f040bc85bbfe3d17278e6aa6"


def test_uint16_cache_rejects_mixed_depth_or_invalid_scale_before_publication(tmp_path):
    _case(tmp_path, "native", bits=16)
    case, = index_cases(tmp_path / "lq", tmp_path / "hq", scale=2)
    cache = tmp_path / "cache"
    packer = _packer()
    with pytest.raises(ValueError, match="paired 16-bit"):
        packer.pack_train_memmap([case, replace(case, id="other", bits=8)], cache)
    with pytest.raises(ValueError, match="normalization exceeds"):
        packer.pack_train_memmap([replace(case, normalization_scale=255.)], cache)
    Image.fromarray(np.zeros(case.lr_shape, dtype=np.uint8)).save(case.lq[0])
    with pytest.raises(ValueError, match="bit depth changed"):
        packer.pack_train_memmap([case], cache)
    assert not cache.exists()


@pytest.mark.parametrize("bits,offset,divisor", [(8, 16, 220), (16, 0, 65535)])
def test_pack_cli_and_training_memmap_are_bit_exact(tmp_path, monkeypatch, capsys, bits, offset, divisor):
    _case(tmp_path / "train", "case2", rgb=bits == 8, bits=bits)
    _case(tmp_path / "train", "case10", shape=(8, 9), bits=bits)
    _case(tmp_path / "val", "case3", bits=bits)
    data = {"kind": "paired_mri_png", "degradation": "paired_xy", "scale": 2, "normalization_offset": offset,
            "normalization_scale": divisor, "patch_size": [3, 8, 8]}
    for split in ("train", "val"):
        data[split] = {f"root_{kind}": str(tmp_path / split / kind) for kind in ("lq", "hq")}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"mode": "momentum", "data": data,
                                     "path": {"sigma": 0.0}, "sampling": {"sigma": 0.0},
                                     "train": {"samples_per_epoch": 8, "batch_size": 2}}), encoding="utf-8")
    inventory = tmp_path / "inventory.json.gz"
    prepare_inventory(config, inventory)
    roots = data["train"]["root_lq"], data["train"]["root_hq"]
    cases = index_cases(*roots, scale=2, normalization_offset=offset, normalization_scale=divisor)
    raw = PairedMRIPatchDataset(*roots, "train", scale=2, patch_size=(3, 8, 8), cases=cases, augment=True)
    expected = [raw[4, i] for i in (0, 7, 33, 41)]

    packer = _packer()
    packer_read = packer._read_raw

    def train_only(path, *args, **kwargs):
        assert "val" not in path.parts
        return packer_read(path, *args, **kwargs)

    monkeypatch.setattr(packer, "_read_raw", train_only)
    cache = tmp_path / "memmap"
    args = ["--config", str(config), "--inventory", str(inventory), "--output", str(cache),
            "--workers", "2", "--verify-slices", "20"]
    packer.main(args)
    receipt = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert receipt["status"] == "published"
    assert receipt["max_abs_err"] == 0.0
    assert receipt["paired_slices_verified"] == receipt["pairs"] == 12
    manifest = json.loads((cache / "manifest.json").read_text())
    assert receipt["manifest_sha256"] == manifest["manifest_sha256"]
    assert list(manifest["cases"]) == ["case2", "case10"]
    itemsize = bits // 8
    assert manifest["dtype"] == f"uint{bits}"
    assert manifest["cases"]["case10"]["lr_offset"] == 6 * 6 * 7 * itemsize
    assert manifest["cases"]["case10"]["hr_offset"] == 6 * 12 * 14 * itemsize
    assert receipt["bytes"] == 6 * (6 * 7 + 8 * 9) * (1 + 4) * itemsize
    if bits == 16:
        codes = np.fromfile(cache / "train_lr.uint16.bin", dtype="<u2", count=6)
        assert codes.tolist() == [0, 1, 256, 32767, 32768, 65535]
    packer.main([*args, "--verify-only"])
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["status"] == "verified_existing"

    def no_png(*args, **kwargs):
        raise AssertionError("Packed TRAIN patches should not reopen PNGs")

    monkeypatch.setattr("vemgsbm.mri_data.read_plane", no_png)
    for return_base in (True, False):
        packed = PairedMRIPatchDataset(*roots, "train", scale=2, patch_size=(3, 8, 8), cases=cases,
                                      augment=True, memmap_dir=cache, return_base=return_base)
        assert packed._memmaps is None
        for index, before in zip((0, 7, 33, 41), expected, strict=True):
            after = packed[4, index]
            assert after.keys() == (before.keys() if return_base else {"lr", "hr", "id"})
            for name in after.keys() - {"id"}:
                assert torch.equal(after[name], before[name])
            assert after["id"] == before["id"]
        worker = pickle.loads(pickle.dumps(packed))
        assert worker._memmaps is None
        assert torch.equal(worker[4, 33]["hr"], expected[2]["hr"])
    for split in ("val", "test"):
        with pytest.raises(ValueError, match="only available for TRAIN"):
            PairedMRIPatchDataset(*roots, split, memmap_dir=cache)


@pytest.mark.parametrize("bits", [8, 16])
def test_memmap_refuses_manifest_or_content_corruption(tmp_path, bits):
    _case(tmp_path, "case1", bits=bits)
    lq, hq = tmp_path / "lq", tmp_path / "hq"
    cases = index_cases(lq, hq, scale=2)
    cache = tmp_path / "cache"
    packer = _packer()
    packer.pack_train_memmap(cases, cache, workers=1)
    lr_binary = cache / f"train_lr.uint{bits}.bin"
    with lr_binary.open("r+b") as stream:
        stream.write(b"\xff")
    with pytest.raises(ValueError, match="memmap differs from"):
        packer.pack_train_memmap(cases, cache, workers=1)
    with lr_binary.open("r+b") as stream:
        stream.truncate(1)
    with pytest.raises(ValueError, match="binary size differs"):
        PairedMRIPatchDataset(lq, hq, "train", scale=2, patch_size=(3, 8, 8), cases=cases, memmap_dir=cache)
    path = cache / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["cases"]["case1"]["hr_offset"] = 1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest differs"):
        PairedMRIPatchDataset(lq, hq, "train", scale=2, patch_size=(3, 8, 8), cases=cases, memmap_dir=cache)


@pytest.mark.parametrize("bits,side", [(8, 128), (16, 64), (16, 80)])
def test_full_plane_sampling_reuses_memmap_and_pair_augmentation(tmp_path, monkeypatch, bits, side):
    _case(tmp_path, 'native', shape=(side,side), scale=4, frames=range(7), bits=bits)
    lq, hq = tmp_path/'lq', tmp_path/'hq'
    cases = index_cases(lq,hq,scale=4)
    cache = tmp_path/'cache'
    _packer().pack_train_memmap(cases,cache,workers=1)
    common = dict(scale=4,patch_size=(5,4*side,4*side),cases=cases,augment=True,
                  return_base=False,require_full_plane=True,samples_per_epoch=4)
    reference = PairedMRIPatchDataset(lq,hq,'train',**common)[3,1]
    assert reference['lr'].shape == (1,5,side,side)
    assert reference['hr'].shape == (1,5,4*side,4*side)

    def no_png(*args,**kwargs):
        raise AssertionError('Stage 2 should reuse the mapped data')

    monkeypatch.setattr('vemgsbm.mri_data.read_plane',no_png)
    patch = PairedMRIPatchDataset(lq,hq,'train',scale=4,patch_size=(7,256,256),
                                  cases=cases,memmap_dir=cache,return_base=False)[0]
    assert patch['lr'].shape == (1,7,64,64)
    mapped = PairedMRIPatchDataset(lq,hq,'train',memmap_dir=cache,**common)[3,1]
    for key in ('lr','hr'):
        torch.testing.assert_close(mapped[key],reference[key],rtol=0,atol=0)
    with pytest.raises(ValueError,match='full plane requires'):
        PairedMRIPatchDataset(lq,hq,'train',memmap_dir=cache,**{**common,'patch_size':(5,128,128)})
