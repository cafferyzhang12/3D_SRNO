"""Local full-reference MRI sources. Keep path-bearing records private.

IXI uses native axial T2 data. The formal pipeline supplies a full-volume
N4 and SynthStrip preprocessor before cropping the central slices.
fastMRI uses magnitude reconstructions from the official train/validation sets.
Each source is min-max normalized once per retained volume, before degradation.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import re
import tarfile
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np


def _token(namespace, value):
    return hashlib.sha256(f"{namespace}:{value}".encode()).hexdigest()[:20]


def _dataset(name):
    if name in {"ixi", "ixi_t2"}:
        return "ixi"
    if name in {"fastmri", "fastmri_knee"}:
        return "fastmri"
    raise ValueError(f"Unknown public dataset {name!r}")


def _ixi_image(stream):
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError("Install nibabel to read IXI NIfTI volumes") from exc
    image = nib.Nifti1Image.from_file_map(nib.Nifti1Image.make_file_map({"image": stream}), mmap=False)
    # Without either transform nibabel guesses LAS from the array dimensions.
    known = image.header["sform_code"] or image.header["qform_code"]
    axes = "".join(axis or "?" for axis in nib.aff2axcodes(image.affine)) if known else "???"
    return image, axes


def _ixi_sources(root):
    """Index uncompressed tar members without extracting or rescanning the archive."""
    if root.is_dir():
        files = sorted(root.rglob("*-T2.nii.gz"))
        archives = sorted(root.glob("IXI-T2.tar"))
        if files and archives:
            raise ValueError("Point to IXI-T2.tar or to just the extracted T2 files")
        if not archives:
            for path in files:
                with path.open("rb") as stream:
                    yield {"path": str(path)}, stream
            return
        root = archives[0]
    with tarfile.open(root, mode="r:") as archive:
        for member in archive:
            if member.isfile() and member.name.endswith("-T2.nii.gz"):
                with archive.extractfile(member) as stream:
                    yield {"path": str(root), "member": member.name, "offset": member.offset_data,
                           "size": member.size}, stream


def _ixi_records(root, exclusions):
    seen = set()
    records = []
    for record, stream in _ixi_sources(root):
        filename = Path(record.get("member", record["path"])).name
        match = re.fullmatch(r"IXI(\d+)(?:-.+)?-T2\.nii\.gz", filename)
        if not match:
            raise ValueError(f"Unexpected IXI T2 filename {filename!r}")
        subject = _token("ixi", int(match[1]))
        if subject in seen:
            raise ValueError(f"Duplicate IXI subject {subject}")
        seen.add(subject)
        with gzip.GzipFile(fileobj=stream, mode="rb") as nifti:
            image, axes = _ixi_image(nifti)
            shape = list(map(int, image.shape[::-1]))
        reason = None
        if len(shape) != 3 or shape[1:] != [256, 256]:
            reason = "unexpected_shape"
        elif "?" in axes or axes[2] not in "SI":
            reason = "non_axial"
        elif shape[0] < 100:
            reason = "too_few_slices"
        if reason:
            exclusions.append(dict(id=subject, shape=shape, orientation=axes, reason=reason))
            continue
        records.append(dict(record, id=subject, subject_id=subject, subject_source="ixi_id",
                            shape=[100, 256, 256], source_shape=shape, orientation=axes,
                            start=(shape[0] - 100) // 2))
    return records


def _load_ixi(record, preprocessor=None):
    with open(record["path"], "rb") as raw:
        source = raw
        if "member" in record:
            raw.seek(record["offset"])
            source = io.BytesIO(raw.read(record["size"]))
        with gzip.GzipFile(fileobj=source, mode="rb") as nifti:
            image, axes = _ixi_image(nifti)
            if list(image.shape[::-1]) != record["source_shape"] or axes != record["orientation"]:
                raise ValueError(f"IXI geometry changed after discovery for {record['id']}")
            start = record["start"]
            if preprocessor is None:
                voxels = image.dataobj[:, :, start:start + 100]
            else:
                corrected = preprocessor(image.get_fdata(dtype=np.float32), image.affine)
                voxels = corrected[:, :, start:start + 100]
            nifti.read()  # verify the gzip checksum, including the uncropped tail
    return voxels.transpose(2, 1, 0)


def _text(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value).strip()


def _subject_metadata(handle):
    for key, value in handle.attrs.items():
        if key.lower().replace("_", "") in {"subjectid", "patientid"} and _text(value):
            return _text(value)
    if "ismrmrd_header" in handle:
        header = ET.fromstring(handle["ismrmrd_header"][()])
        patient = header.findtext(".//{*}subjectInformation/{*}patientID")
        if patient and patient.strip():
            return patient.strip()
    return None


def _subject_map(path):
    if not path.is_file():
        return None
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            filename = (row.get("filename") or "").strip()
            subject = (row.get("subject_id") or "").strip()
            if not filename or not subject or filename in result:
                raise ValueError("subjects.csv needs unique filenames and nonempty subject IDs")
            result[filename] = subject
    return result


def _fastmri_records(root, exclusions):
    subjects = _subject_map(root / "subjects.csv")
    seen = set()
    records = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".h5", ".hdf5"}:
            continue
        folder = re.fullmatch(r"(?:knee_)?(?:(singlecoil|multicoil)_)?(train|val)", path.parent.name)
        if not folder:
            continue  # never open the hidden-reference test or challenge files
        case = _token("fastmri", path.stem.casefold())
        if case in seen:
            raise ValueError(f"Duplicate fastMRI scan {case}")
        seen.add(case)
        with h5py.File(path, "r") as handle:
            acquisition = _text(handle.attrs.get("acquisition", "")).upper()
            if not acquisition:
                raise ValueError(f"Missing fastMRI acquisition for {case}")
            if acquisition not in {"CORPD", "CORPD_FBK", "PD"}:
                exclusions.append(dict(id=case, reason="not_pd", acquisition=acquisition))
                continue
            # Single-coil files may also contain an RSS target.
            coil = folder[1] or ("singlecoil" if "reconstruction_esc" in handle else "multicoil")
            key = "reconstruction_esc" if coil == "singlecoil" else "reconstruction_rss"
            if key not in handle:
                raise ValueError(f"Missing fastMRI full reference {key} for {case}")
            shape = list(handle[key].shape)
            if len(shape) != 3 or shape[0] < 1 or shape[1:] != [320, 320]:
                raise ValueError(f"Unexpected fastMRI shape {shape} for {case}")
            if "kspace" in handle:
                kspace = handle["kspace"]
                if kspace.ndim != (3 if coil == "singlecoil" else 4) or kspace.shape[0] != shape[0]:
                    raise ValueError(f"Inconsistent fastMRI kspace and reconstruction for {case}")
            if subjects is not None:
                if path.name not in subjects:
                    raise ValueError(f"Missing subjects.csv entry for {case}")
                subject, source = subjects[path.name], "subjects.csv"
            else:
                subject = _subject_metadata(handle)
                source = "metadata" if subject else "filename"
        records.append(dict(id=case, subject_id=_token("knee", (subject or path.stem).casefold()),
                            subject_source=source, path=str(path), shape=shape, key=key,
                            acquisition=acquisition, official_split=folder[2]))
    if len({r["key"] for r in records}) > 1:
        raise ValueError("Do not mix singlecoil and multicoil fastMRI reconstructions")
    if any(r["subject_source"] == "filename" for r in records):
        warnings.warn("Missing fastMRI subject IDs. Filename grouping only guarantees scan separation. "
                      "Supply subjects.csv (filename,subject_id) for subject grouping.", stacklevel=3)
    return records


def discover_volumes(name, root, seed, *, exclusions=None):
    """Return sorted private records grouped by split, optionally logging excluded cases.

    IXI uses a seeded 70/20/10 subject split. For fastMRI, official val is the
    full-reference test and 10% of official train groups are validation. Use
    subjects.csv (filename,subject_id) in the fastMRI root if deidentified
    scans cannot be grouped by metadata. Otherwise only scans are disjoint.
    """
    dataset = _dataset(name)
    root = Path(root).expanduser().resolve(strict=True)
    dropped = []
    records = (_ixi_records if dataset == "ixi" else _fastmri_records)(root, dropped)
    if exclusions is not None:
        exclusions.extend(sorted(dropped, key=lambda item: item["id"]))
    if dropped:
        warnings.warn(f"Excluded {len(dropped)} ineligible {dataset} cases", stacklevel=2)
    candidates = {r["subject_id"] for r in records if r.get("official_split") != "val"}
    ordered = sorted(candidates, key=lambda subject: _token(seed, subject))
    n = len(ordered)
    if dataset == "ixi":
        if n < 3:
            raise ValueError("Need at least three eligible IXI subjects for train/val/test")
        n_test = max(1, round(n * 0.1))
        n_val = max(1, round(n * 0.2))
        test = set(ordered[-n_test:])
        val = set(ordered[-n_test - n_val:-n_test])
    else:
        test = {r["subject_id"] for r in records if r["official_split"] == "val"}
        if test.intersection(candidates):
            raise ValueError("Subject overlap between fastMRI official train and val")
        if n < 2 or not test:
            raise ValueError("Need at least two fastMRI PD training subjects and one official val subject")
        val = set(ordered[:max(1, round(n * 0.1))])
    splits = {"train": [], "val": [], "test": []}
    for record in sorted(records, key=lambda item: item["id"]):
        subject = record["subject_id"]
        split = "test" if subject in test else "val" if subject in val else "train"
        splits[split].append(record)
    return splits


def load_volume(name, record, *, preprocessor=None) -> np.ndarray:
    """Load one retained full-reference volume as contiguous float32 (Z, Y, X)."""
    if _dataset(name) == "ixi":
        data = _load_ixi(record, preprocessor)
    else:
        with h5py.File(record["path"], "r") as handle:
            data = handle[record["key"]][()]
    if list(data.shape) != record["shape"] or data.dtype.kind not in "iuf":
        raise ValueError(f"Expected a real-valued volume of shape {record['shape']} for {record['id']}")
    volume = np.array(data, dtype=np.float32, order="C", copy=True)
    low, high = volume.min(), volume.max()
    if not np.isfinite([low, high]).all() or high <= low or float(high) - float(low) > np.finfo(np.float32).max:
        raise ValueError(f"Nonfinite or constant MRI volume {record['id']}")
    volume -= low
    volume /= high - low
    return volume
