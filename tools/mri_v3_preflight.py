"""Size and verify the formal IsoHAT run inside a four-A800 Slurm allocation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import gzip
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import yaml


GIB = 2**30
PEAK_LIMIT = 68 * GIB
CANDIDATES = ((16, "refinement_only"), (20, "refinement_only"), (24, 3), (28, 3),
              (32, 3), (24, 2), (48, True))


def prepare_config(config, inventory, scratch, run_dir, weights):
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    with gzip.open(inventory, "rt", encoding="utf-8") as stream:
        cohort = json.load(stream)
    if cohort["version"] != 1 or set(cohort["splits"]) != {"train", "val"}:
        raise ValueError("An indexed TRAIN/VAL-only inventory is required")
    if "test" in cohort["data"] or any(not cohort["splits"][split] for split in ("train", "val")):
        raise ValueError("Expected nonempty isolated TRAIN and VAL cohorts")
    ids = [row["id"].casefold() for rows in cohort["splits"].values() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated case identity in the TRAIN/VAL inventory")
    data = {**cohort["data"], "patch_size": cfg["data"]["patch_size"], "augment": cfg["data"]["augment"]}
    if data["scale"] != 4 or data.get("debug_case_limit") is not None:
        raise ValueError("Expected the full paired XY4 cohort")
    for split in ("train", "val"):
        if not all(Path(path).is_absolute() and Path(path).is_dir() for path in data[split].values()):
            raise ValueError(f"The inventory must identify accessible absolute {split} roots")
    cfg.update(data=data, run_dir=str(run_dir))
    cfg["perceptual"]["weights_dir"] = str(weights)
    cfg["train"]["geometry_cache"] = str(scratch / "train_geometry.pt")
    with gzip.open(scratch / "trainval_inventory.json.gz", "wt", encoding="utf-8") as stream:
        json.dump({**cohort, "data": data}, stream, allow_nan=False)
    return cfg


def probe_atlas(settings, path):
    import torch

    from vemgsbm.jetatlas import JetAtlasRegularizer

    # Fit few synthetic charts, then repeat their geometry to exercise full router
    # width, chart materialization, and query sizes independently of bank-fitting cost.
    torch.manual_seed(43)
    torch.set_num_threads(4)
    banks = torch.randn(5*96, 135)*.15
    ids = [f"probe-TRAIN-{index}" for index in range(5) for _ in range(96)]
    payload = JetAtlasRegularizer.fit_from_bank(banks, ids, {**settings, "centers": 4}).payload()
    count = settings["centers"]
    for atlas, router in zip(payload["atlases"], payload["routers"], strict=True):
        indices = torch.arange(count) % atlas["centers"].shape[0]
        for name in atlas.keys() - {"settings"}:
            atlas[name] = atlas[name][indices]
        for name in ("network.2.weight", "network.2.bias"):
            router[name] = router[name][indices]
    payload["settings"]["centers"] = count
    torch.save(payload, path)


def write_config(cfg, path):
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def rank_trial(config, atlas_file, output, *, compiled):
    import torch
    from torch.nn.parallel import DistributedDataParallel

    from vemgsbm.distributed import initialize_distributed
    from vemgsbm.jetatlas import JetAtlasRegularizer
    from vemgsbm.mri_perceptual import load_extractors
    from vemgsbm.mri_v2 import V2Objective, make_model
    from vemgsbm.mri_v2_train import _compile_backbone, _cuda_convolution_layout, _optimizer
    from vemgsbm.runtime import atomic_save, read_config, setup
    from vemgsbm.training_state import ModelEMA

    ctx = initialize_distributed("cuda", timeout_minutes=15)
    try:
        if ctx.world_size != (4 if compiled else 1):
            raise ValueError("Unexpected number of calibration ranks")
        cfg = read_config(config)
        settings = cfg["train"]
        batch = settings["batch_size"]
        setup(43, str(ctx.device), 4)
        if "A800" not in torch.cuda.get_device_name(ctx.device):
            raise RuntimeError("Calibration requires an A800")
        model = make_model(cfg).to(ctx.device).train()
        _cuda_convolution_layout(model)
        stats = {"mean": torch.zeros(16), "std": torch.full((16,), .15)}
        model.set_band_statistics({**stats, "state_mean": stats["mean"], "state_std": stats["std"]})
        atlas = JetAtlasRegularizer.from_payload(torch.load(atlas_file, weights_only=True)).to(ctx.device)
        ema = ModelEMA(model, settings["ema_decay"])
        extractors = load_extractors(cfg["perceptual"]["weights_dir"], ctx.device)
        objective = V2Objective(model, cfg, atlas)
        objective.set_epoch(float(max(settings["bridge_warmup_epochs"], settings["atlas_warmup_epochs"])))
        params = [p for p in objective.parameters() if p.requires_grad]
        optim = _optimizer(params, settings, ctx.device)
        torch.manual_seed(43 + ctx.rank)
        depth, height, width = cfg["data"]["patch_size"]
        lr = torch.rand(batch, 1, depth, height//4, width//4, device=ctx.device)
        with torch.no_grad():
            x = torch.linspace(-1, 1, width, device=ctx.device)
            y = torch.linspace(-1, 1, height, device=ctx.device).unsqueeze(-1)
            hr = (model.prepare_base(lr) + .025 * (21*x).sin() * (13*y).cos()).clamp(0, 1)
        cases = [f"probe-TRAIN-{index%5}" for index in range(batch)]
        times, losses = [], []
        torch.cuda.reset_peak_memory_stats(ctx.device)
        with ExitStack() as stack:
            if compiled:
                _compile_backbone(model, settings, ctx, stack)
                wrapped = DistributedDataParallel(objective, device_ids=[ctx.local_rank],
                    broadcast_buffers=False, gradient_as_bucket_view=True,
                    find_unused_parameters=objective.has_unused_parameters)
            else:
                wrapped = objective
            print(json.dumps({"rank": ctx.rank, "batch": batch, "compiled": compiled, "phase": "updates"}), flush=True)
            for update in range(3):
                torch.cuda.synchronize(ctx.device)
                started = time.perf_counter()
                optim.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    terms = wrapped(lr, hr, cases)
                if not torch.stack([value.detach() for value in terms.values()]).isfinite().all():
                    raise FloatingPointError("Nonfinite preflight loss")
                terms["loss"].backward()
                torch.nn.utils.clip_grad_norm_(params, settings["clip_grad_norm"], error_if_nonfinite=True)
                optim.step()
                ema.update(model)
                loss = float(terms["loss"].detach())
                torch.cuda.synchronize(ctx.device)
                times.append(time.perf_counter()-started)
                losses.append(loss)
                print(json.dumps({"rank": ctx.rank, "update": update+1,
                    "loss": loss, "seconds": times[-1], "peak_gib": torch.cuda.max_memory_allocated()/GIB}), flush=True)
        if compiled:
            # Compare full parameter checksums after three real NCCL updates.
            checksum = torch.stack([sum(p.detach().double().sum() for p in params),
                sum(p.detach().double().square().sum() for p in params)])
            low, high = checksum.clone(), checksum.clone()
            torch.distributed.all_reduce(low, op=torch.distributed.ReduceOp.MIN)
            torch.distributed.all_reduce(high, op=torch.distributed.ReduceOp.MAX)
            if not torch.allclose(low, high, rtol=1.e-10, atol=1.e-10):
                raise RuntimeError("DDP parameters diverged")
        compiled_graphs = 0
        if compiled:
            from torch._dynamo.utils import counters

            compiled_graphs = counters["stats"].get("unique_graphs", 0)
            ctx.check_errors(None if compiled_graphs else "No compiled graph ran in the DDP trial")
        local = dict(rank=ctx.rank, timings=times, losses=losses, compiled_graphs=compiled_graphs,
            peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
        ranks = [local]
        if compiled:
            ranks = [None]*ctx.world_size
            torch.distributed.all_gather_object(ranks, local)
        ctx.main_call(lambda: atomic_save(dict(batch=batch, checkpointing=cfg["model"]["gradient_checkpointing"],
            rank_count=ctx.world_size, compile_requested=compiled, ranks=ranks,
            seconds_per_batch=max(statistics.median(row["timings"][1:]) for row in ranks),
            peak_allocated=max(row["peak_allocated"] for row in ranks),
            peak_reserved=max(row["peak_reserved"] for row in ranks)), output, json_file=True))
        del extractors
    finally:
        ctx.cleanup()


def preflight(args):
    scratch = args.scratch.resolve()
    cfg = prepare_config(args.config, args.inventory, scratch, args.run_dir.resolve(), args.weights.resolve())
    atlas_file = scratch / "probe_atlas.pt"
    probe_atlas(cfg["jetatlas"], atlas_file)
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != 4 or not all(devices):
        raise RuntimeError("Expected four Slurm CUDA devices")

    def trial(batch, checkpoint, tag, device=None):
        candidate = copy.deepcopy(cfg)
        candidate["train"].update(batch_size=batch, accumulation_steps=max(1, math.ceil(128/(4*batch))))
        candidate["model"]["gradient_checkpointing"] = checkpoint
        config, output, log = (scratch / f"{tag}.{ext}" for ext in ("yaml", "json", "log"))
        write_config(candidate, config)
        cmd = [sys.executable]
        env = dict(os.environ)
        if device is None:
            cmd.extend(("-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4"))
        else:
            env["CUDA_VISIBLE_DEVICES"] = device
        cmd.extend((str(Path(__file__).resolve()), "--worker", "--config", str(config),
                    "--atlas-file", str(atlas_file), "--output", str(output)))
        if device is None:
            cmd.append("--compiled")
        print(json.dumps({"trial": tag, "batch": batch, "checkpointing": checkpoint}), flush=True)
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            detail = log.read_text(encoding="utf-8", errors="replace")[-6000:]
            if "out of memory" in detail.lower() or "OutOfMemoryError" in detail:
                return None
            raise RuntimeError(f"Preflight trial failed ({log})\n{detail}")
        row = json.loads(output.read_text(encoding="utf-8"))
        print(json.dumps({"trial": tag, **row}), flush=True)
        return candidate, row

    # Single-GPU eager screens isolate OOMs and avoid recompiling every failed shape.
    screened = []
    for start in range(0, len(CANDIDATES), 4):
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(trial, batch, mode, f"eager_{start+i}", devices[i])
                       for i, (batch, mode) in enumerate(CANDIDATES[start:start+4])]
            screened.extend(filter(None, (future.result() for future in futures)))
    compatible = [(cfg, row) for cfg, row in screened if row["peak_reserved"] <= PEAK_LIMIT]
    compatible.sort(key=lambda pair: (pair[1]["peak_reserved"] >= 60*GIB,
                   pair[1]["batch"]/pair[1]["seconds_per_batch"]), reverse=True)
    for index, (_, row) in enumerate(compatible):
        measured = trial(row["batch"], row["checkpointing"], f"ddp_{index}")
        if measured is None:
            continue
        candidate, report = measured
        if report["peak_reserved"] <= PEAK_LIMIT:
            write_config(candidate, scratch / "formal.yaml")
            (scratch / "selected.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            return
    raise RuntimeError("No candidate completed four-rank updates within the 68 GiB reservation limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--compiled", action="store_true")
    parser.add_argument("--atlas-file", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Use sbatch to allocate A800 GPUs")
    if args.worker:
        rank_trial(args.config, args.atlas_file, args.output, compiled=args.compiled)
    else:
        if not all((args.scratch, args.inventory, args.run_dir, args.weights)):
            parser.error("Expected scratch, inventory, run directory and weights")
        preflight(args)


if __name__ == "__main__":
    main()
