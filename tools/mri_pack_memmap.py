"""Pack indexed TRAIN MRI PNGs into an immutable uint8 or uint16 memmap."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from vemgsbm.mri_data import (TRAIN_MEMMAP_DTYPES, _load_train_memmap, _read_raw,
                              _train_memmap_manifest, read_plane)
from vemgsbm.mri_inventory import load_inventory
from vemgsbm.runtime import project_path, read_config


def _pack_case(task):
    case, manifest, staging = task
    record = manifest["cases"][case.id]
    dtype = TRAIN_MEMMAP_DTYPES[case.bits]
    for kind, paths in (("lr", case.lq), ("hr", case.hq)):
        shape = tuple(record[kind + "_shape"])
        volume = np.empty((record["count"], *shape), dtype=dtype)
        for position, path in enumerate(paths):
            raw, bits = _read_raw(path, case.channel_policy)
            if bits != case.bits or raw.shape != shape:
                raise ValueError(f"MRI PNG shape or bit depth changed after indexing: {path}")
            volume[position] = raw
        if case.normalization_offset != 0 or case.normalization_scale != np.iinfo(dtype).max:
            extrema = np.array([volume.min(), volume.max()], dtype=np.float32)
            extrema = (extrema - case.normalization_offset) / case.normalization_scale
            if not np.isfinite(extrema).all() or extrema.min() < 0 or extrema.max() > 1:
                raise ValueError(f"TRAIN memmap normalization exceeds [0, 1] for {case.id}/{kind}")
        with (staging / manifest["files"][kind]).open("r+b", buffering=0) as stream:
            stream.seek(record[kind + "_offset"])
            volume.tofile(stream)


def verify_memmap(cases, directory, sample_count):
    manifest = _load_train_memmap(directory, cases)
    count = min(sample_count, manifest["pair_count"])
    records = manifest["cases"]
    by_id = {case.id: case for case in cases}
    # Midpoints of equal-size intervals across all TRAIN slices.
    targets = iter((2 * i + 1) * manifest["pair_count"] // (2 * count) for i in range(count))
    cursor, target = 0, next(targets, None)
    for case_id, record in records.items():
        end = cursor + record["count"]
        while target is not None and target < end:
            case, position = by_id[case_id], target - cursor
            for kind, paths in (("lr", case.lq), ("hr", case.hq)):
                # Keep this mapping local so it is released before publishing the cache.
                shape = (record["count"], *record[kind + "_shape"])
                offset = record[kind + "_offset"]
                mapping = np.memmap(directory / manifest["files"][kind], mode="r",
                                    dtype=TRAIN_MEMMAP_DTYPES[case.bits], offset=offset, shape=shape)
                decoded = read_plane(paths[position], case.normalization_scale, case.normalization_offset,
                                     case.channel_policy, case.bits)
                packed = (mapping[position].astype(np.float32) - case.normalization_offset) / case.normalization_scale
                del mapping
                if not np.array_equal(packed, decoded):
                    error = float(np.max(np.abs(packed - decoded)))
                    raise ValueError(f"TRAIN memmap differs from {paths[position]} (max_abs_err={error})")
            target = next(targets, None)
        cursor = end
    return dict(cases=len(records), pairs=manifest["pair_count"], paired_slices_verified=count,
                bytes=sum(manifest["sizes"].values()), manifest_sha256=manifest["manifest_sha256"],
                train_fingerprint=manifest["train_fingerprint"], max_abs_err=0.0)


def pack_train_memmap(cases, directory, workers=6, verify_slices=128, *, verify_only=False):
    if workers < 1 or verify_slices < 1:
        raise ValueError("workers and verify_slices must be positive")
    directory = Path(directory)
    if verify_only or directory.exists():
        receipt = verify_memmap(cases, directory, verify_slices)
        return {**receipt, "status": "verified_existing", "output": str(directory)}

    manifest = _train_memmap_manifest(cases)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{directory.name}-", dir=directory.parent) as temporary:
        staging = Path(temporary)
        for kind, filename in manifest["files"].items():
            with (staging / filename).open("wb") as stream:
                stream.truncate(manifest["sizes"][kind])
        jobs = ((case, manifest, staging) for case in cases)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for completed, _ in enumerate(executor.map(_pack_case, jobs), start=1):
                if completed == 1 or completed % 100 == 0 or completed == len(cases):
                    print(json.dumps({"packed_cases": completed, "total_cases": len(cases)}), flush=True)
        for filename in manifest["files"].values():
            with (staging / filename).open("r+b") as stream:
                os.fsync(stream.fileno())
        with (staging / "manifest.json").open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, allow_nan=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        receipt = verify_memmap(cases, staging, verify_slices)
        # Readers see either no cache or the complete, verified directory.
        try:
            staging.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
            receipt = verify_memmap(cases, directory, verify_slices)
            return {**receipt, "status": "verified_existing", "output": str(directory)}
    return {**receipt, "status": "published", "output": str(directory)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify-slices", type=int, default=128)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    data = read_config(args.config)["data"]
    if data.get("kind") != "paired_mri_png":
        parser.error("TRAIN memmap requires paired_mri_png data")
    splits, _ = load_inventory(args.inventory, data, ("train",))
    report = pack_train_memmap(splits["train"], project_path(args.output), args.workers,
                               args.verify_slices, verify_only=args.verify_only)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
