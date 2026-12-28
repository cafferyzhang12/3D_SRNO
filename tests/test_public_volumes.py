import gzip
import json
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pytest

from vemgsbm.public_volumes import discover_volumes, load_volume


def _ids(splits):
    return {split: [r["id"] for r in cases] for split, cases in splits.items()}


def _nifti(shape=(256, 256, 105), axial=True):
    nib = pytest.importorskip("nibabel")
    image = np.zeros(shape, dtype=np.int16)
    image[11, 27, :] = np.arange(shape[2]) + 1
    image[0, 0, 0] = 3000  # outside the retained volume
    affine = np.diag([-1., 1., 1., 1.])
    if not axial:
        affine = affine[:, [0, 2, 1, 3]]
    return gzip.compress(nib.Nifti1Image(image, affine).to_bytes(), compresslevel=1)


def test_ixi_native_center_and_subject_split_match_tar_and_extracted(tmp_path):
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    payload = _nifti()
    archive = tmp_path / "archive" / "IXI-T2.tar"
    archive.parent.mkdir()
    with tarfile.open(archive, "w") as destination:
        for number in reversed(range(10)):
            path = extracted / f"IXI{number:03d}-HH-1212-T2.nii.gz"
            path.write_bytes(payload)
            destination.add(path, arcname="nested/" + path.name)
    (extracted / "IXI001-HH-1212-T1.nii.gz").touch()
    files = discover_volumes("ixi", extracted, 7)
    compressed = discover_volumes("ixi_t2", archive, 7)
    assert compressed == discover_volumes("ixi", archive.parent, 7)
    assert _ids(files) == _ids(compressed) != _ids(discover_volumes("ixi", archive, 8))
    assert [len(files[key]) for key in ("train", "val", "test")] == [7, 2, 1]
    assert len({r["subject_id"] for cases in files.values() for r in cases}) == 10
    for source in (files, compressed):
        record = json.loads(json.dumps(source))["train"][0]
        assert record["orientation"] == "LAS" and record["start"] == 2
        volume = load_volume("ixi", record)
        assert volume.dtype == np.float32 and volume.flags.c_contiguous
        assert volume.shape == (100, 256, 256)
        assert volume.min() == 0 and volume.max() == 1
        np.testing.assert_allclose(volume[:, 27, 11], np.arange(3, 103) / 102)


def test_ixi_reports_ineligible_subjects_and_rejects_duplicate_ids(tmp_path):
    raw = _nifti()
    for i in range(3):
        (tmp_path / f"IXI{i:03d}-Guys-0000-T2.nii.gz").write_bytes(raw)
    (tmp_path / "IXI003-HH-0000-T2.nii.gz").write_bytes(_nifti((256, 256, 28)))
    (tmp_path / "IXI004-HH-0000-T2.nii.gz").write_bytes(_nifti((128, 256, 120)))
    (tmp_path / "IXI005-HH-0000-T2.nii.gz").write_bytes(_nifti(axial=False))
    exclusions = []
    with pytest.warns(UserWarning, match="Excluded 3"):
        splits = discover_volumes("ixi", tmp_path, 17, exclusions=exclusions)
    assert [len(s) for s in splits.values()] == [1, 1, 1]
    assert {r["reason"] for r in exclusions} == {"too_few_slices", "unexpected_shape", "non_axial"}
    assert all("path" not in item for item in exclusions)
    (tmp_path / "IXI01-HH-0000-T2.nii.gz").write_bytes(raw)
    with pytest.raises(ValueError, match="Duplicate IXI subject"):
        discover_volumes("ixi", tmp_path, 17)


def _knee(root, name, split="train", subject=None, acquisition="CORPD_FBK", coil="singlecoil",
          shape=(3, 320, 320)):
    path = root / f"{coil}_{split}" / f"{name}.h5"
    path.parent.mkdir(exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs["acquisition"] = np.bytes_(acquisition)
        if subject is not None:
            handle.attrs["patient_id"] = subject
        key = "reconstruction_esc" if coil == "singlecoil" else "reconstruction_rss"
        data = handle.create_dataset(key, shape=shape, dtype="f4", chunks=True)
        data[1, 0, 0] = 2
        data[2, 0, 0] = 4
    return path


@pytest.mark.parametrize("coil", ["singlecoil", "multicoil"])
def test_knee_official_val_is_test_and_pd_subjects_are_disjoint(tmp_path, coil):
    for number in range(10):
        _knee(tmp_path, f"file{number}", subject=f"patient{number}", coil=coil)
    extra = _knee(tmp_path, "extra", coil=coil)
    with h5py.File(extra, "r+") as handle:
        handle["ismrmrd_header"] = np.bytes_(
            '<header xmlns="example"><subjectInformation><patientID>patient7</patientID>'
            '</subjectInformation></header>')
        if coil == "singlecoil":
            handle.create_dataset("reconstruction_rss", shape=(3, 320, 320), dtype="f4")
    _knee(tmp_path, "official", split="val", acquisition="CORPD", subject="heldout", coil=coil)
    _knee(tmp_path, "fs", acquisition="CORPDFS_FBK", subject="ignored", coil=coil)
    hidden = tmp_path / f"{coil}_test"
    hidden.mkdir()
    (hidden / "hidden.h5").write_bytes(b"should never be opened")
    excluded = []
    with pytest.warns(UserWarning, match="Excluded 1"):
        splits = discover_volumes("fastmri_knee", tmp_path, 10, exclusions=excluded)
    assert excluded[0]["reason"] == "not_pd"
    assert json.loads(json.dumps(splits)) == splits
    assert all(ids == sorted(ids) for ids in _ids(splits).values())
    records = [r for cases in splits.values() for r in cases]
    assert len({r["id"] for r in records if r["id"].isalnum()}) == 12
    assert all(r["subject_source"] == "metadata" for r in records)
    subjects = [{r["subject_id"] for r in cases} for cases in splits.values()]
    assert [len(s) for s in subjects] == [9, 1, 1]
    assert len(set.union(*subjects)) == 11
    assert [Path(r["path"]).stem for r in splits["test"]] == ["official"]
    assert all(r["official_split"] == "train" for r in splits["train"] + splits["val"])
    volume = load_volume("fastmri", next(r for r in records if Path(r["path"]) == extra))
    assert volume.shape == (3, 320, 320) and volume.dtype == np.float32
    np.testing.assert_array_equal(volume[:, 0, 0], [0., .5, 1.])


def test_knee_groups_from_subject_map_and_rejects_official_overlap(tmp_path):
    for name in ("a", "b"):
        _knee(tmp_path, name)
    _knee(tmp_path, "c", "val")
    with pytest.warns(UserWarning, match="Filename grouping"):
        splits = discover_volumes("fastmri", tmp_path, 11)
    assert splits["test"][0]["subject_source"] == "filename"
    mapping = tmp_path / "subjects.csv"
    text = "filename,subject_id\na.h5,p1\nb.h5,p2\n"
    mapping.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="Missing subjects.csv"):
        discover_volumes("fastmri", tmp_path, 11)
    mapping.write_text(text + "c.h5,p1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Subject overlap"):
        discover_volumes("fastmri", tmp_path, 11)
    mapping.write_text(text + "c.h5,p3\n", encoding="utf-8")
    assert discover_volumes("fastmri", tmp_path, 11)["test"][0]["subject_source"] == "subjects.csv"


@pytest.mark.parametrize(("name", "kwargs", "message"), [
    ("a", {"split": "val"}, "Duplicate fastMRI scan"),
    ("x", {"coil": "multicoil"}, "Do not mix"),
    ("x", {"shape": (3, 321, 320)}, "Unexpected fastMRI shape"),
    ("x", {"split": "val", "subject": "P1"}, "Subject overlap"),
])
def test_knee_rejects_ambiguous_cases(tmp_path, name, kwargs, message):
    _knee(tmp_path, "a", subject="p1")
    _knee(tmp_path, "b", subject="p2")
    _knee(tmp_path, "c", "val", subject="p3")
    _knee(tmp_path, name, **kwargs)
    with pytest.raises(ValueError, match=message):
        discover_volumes("fastmri", tmp_path, 10)


def test_knee_rejects_missing_reference_and_wrong_kspace_coils(tmp_path):
    path = _knee(tmp_path, "a", subject="p1")
    with h5py.File(path, "r+") as handle:
        handle.create_dataset("kspace", shape=(3, 8, 10, 12), dtype="c8")
    with pytest.raises(ValueError, match="Inconsistent fastMRI kspace"):
        discover_volumes("fastmri", tmp_path, 10)
    with h5py.File(path, "r+") as handle:
        del handle["reconstruction_esc"]
        handle.create_dataset("reconstruction_rss", shape=(3, 320, 320), dtype="f4")
    with pytest.raises(ValueError, match="Missing fastMRI full reference reconstruction_esc"):
        discover_volumes("fastmri", tmp_path, 10)


@pytest.mark.parametrize("value", [np.nan, np.inf, 0.])
def test_knee_rejects_nonfinite_or_constant_data(tmp_path, value):
    _knee(tmp_path, "a", subject="p1")
    _knee(tmp_path, "b", subject="p2")
    path = _knee(tmp_path, "c", "val", subject="p3")
    record = discover_volumes("fastmri", tmp_path, 10)["test"][0]
    with h5py.File(path, "r+") as handle:
        handle["reconstruction_esc"][...] = value
    with pytest.raises(ValueError, match="Nonfinite or constant"):
        load_volume("fastmri", record)
