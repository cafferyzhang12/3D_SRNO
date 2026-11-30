"""Size and verify self-conditioned IsoHAT on real TRAIN data in Slurm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import yaml


GIB = 2**30
PEAK_LIMIT = 68 * GIB
CANDIDATES = ((32, 3), (28, 2), (48, 4), (32, 4))
STAGES = ('dataloader_h2d', 'lr_encoder', 'bridge_head', 'pixel_refinement',
          'reconstruction_loss', 'jetatlas_regularizer', 'backward', 'optimizer_and_ema_step')


def prepare_config(config, inventory, scratch, run_dir, weights, geometry):
    cfg = yaml.safe_load(config.read_text(encoding='utf-8'))
    with gzip.open(inventory, 'rt', encoding='utf-8') as stream:
        cohort = json.load(stream)
    if cohort['version'] != 1 or set(cohort['splits']) != {'train', 'val'} or 'test' in cohort['data']:
        raise ValueError('Expected indexed TRAIN/VAL cohorts')
    ids = [row['id'].casefold() for rows in cohort['splits'].values() for row in rows]
    if len(ids) != len(set(ids)) or any(not rows for rows in cohort['splits'].values()):
        raise ValueError('Expected nonempty isolated TRAIN and VAL cases')
    data = {**cohort['data'], **{key: cfg['data'][key] for key in ('patch_size', 'augment', 'memmap_dir')}}
    if data['scale'] != 4 or data.get('debug_case_limit') is not None:
        raise ValueError('Expected the full paired XY4 cohort')
    data['memmap_dir'] = str(Path(data['memmap_dir']).resolve(strict=True))
    for split in ('train', 'val'):
        if not all(Path(path).is_absolute() and Path(path).is_dir() for path in data[split].values()):
            raise ValueError(f'The inventory must identify accessible absolute {split} roots')
    cfg.update(data=data, run_dir=str(run_dir))
    cfg['perceptual']['weights_dir'] = str(weights)
    cfg['train']['geometry_cache'] = str(geometry)
    with gzip.open(scratch / 'trainval_inventory.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump({**cohort, 'data': data}, stream, allow_nan=False)
    return cfg


class StageTimer:
    def __init__(self, torch):
        self.torch = torch
        self.events = None

    @contextmanager
    def mark(self, name):
        if self.events is None:
            yield
            return
        start, end = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        yield
        end.record()
        self.events.setdefault(name, []).append((start, end))

    def wrap(self, module, method, name, stack):
        original = getattr(module, method)

        def timed(*args, **kwargs):
            with self.mark(name):
                return original(*args, **kwargs)

        stack.callback(setattr, module, method, original)
        setattr(module, method, timed)

    def read(self):
        return {key: sum(start.elapsed_time(end) for start, end in pairs)
                for key, pairs in self.events.items()}


def validation_pair(model, cases, cfg, context, scratch):
    from vemgsbm.mri_infer import _infer_case
    from vemgsbm.mri_v2 import inference_predictor

    cases = sorted(cases, key=lambda case: (len(case.lq), case.id))[:context.world_size]
    metrics = {}
    for steps in (1, 2):
        totals, error = [0., 0., 0., 0.], None
        try:
            for case in cases[context.rank::context.world_size]:
                with tempfile.TemporaryDirectory(dir=scratch) as temporary:
                    _, row = _infer_case(case, Path(temporary) / 'case', model, None, cfg, context.device,
                                         cfg['train']['validation_seed'], steps, 1,
                                         volume_predictor=inference_predictor(model, cfg, steps=steps))
                ssim_count = row['ssim_slice_count']
                totals = [a+b for a,b in zip(totals, (row['squared_error_sum'], row['pixel_count'],
                                                     row['mean_slice_ssim']*ssim_count, ssim_count))]
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        context.check_errors(error)
        sse, pixels, ssim, slices = context.sum(totals)
        metrics[str(steps)] = dict(psnr=-10*math.log10(max(sse/pixels, 1.e-30)), ssim=ssim/slices)
    return dict(cases=[case.id for case in cases], metrics=metrics,
                two_minus_one={key: metrics['2'][key]-metrics['1'][key] for key in ('psnr','ssim')})


def rank_trial(args):
    import torch
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader
    from vemgsbm.datasets import training_data
    from vemgsbm.distributed import initialize_distributed
    from vemgsbm.jetatlas import JetAtlasRegularizer
    from vemgsbm.mri_perceptual import load_extractors
    from vemgsbm.mri_v2 import V2Objective, make_model
    from vemgsbm.mri_v2_train import (EpochPatchSampler, _compile_backbone, _cuda_convolution_layout,
                                    _optimizer, geometry_contract)
    from vemgsbm.runtime import atomic_save, load_checkpoint, read_config, setup
    from vemgsbm.training_state import ModelEMA

    context = initialize_distributed('cuda', timeout_minutes=12)
    try:
        if context.world_size != (4 if args.compiled else 1) or 'A800' not in torch.cuda.get_device_name(context.device):
            raise ValueError('A800 rank allocation does not match the preflight mode')
        cfg = read_config(args.config)
        settings = cfg['train']
        batch_size = settings['batch_size']
        setup(settings['seed'], str(context.device), settings['threads'] if args.compiled else 1)
        train, val, digest, _ = training_data(cfg, args.inventory, return_base=False, fast_trusted=True)
        bank = load_checkpoint(settings['geometry_cache'])
        if bank['contract'] != geometry_contract(cfg,digest):
            raise ValueError('Preflight requires the matching fitted TRAIN geometry')
        model = make_model(cfg).to(context.device).train()
        _cuda_convolution_layout(model)
        model.set_band_statistics(bank['statistics'])
        atlas = JetAtlasRegularizer.from_payload(bank['jetatlas']).to(context.device)
        extractors = load_extractors(cfg['perceptual']['weights_dir'], context.device)
        objective = V2Objective(model, cfg, atlas)
        if objective.has_unused_parameters:
            raise RuntimeError('The formal self-conditioned objective must use all trainable parameters')
        parameters = [parameter for parameter in objective.parameters() if parameter.requires_grad]
        optimizer = _optimizer(parameters, settings, context.device)
        ema = ModelEMA(model, settings['ema_decay'], warmup=settings['ema_warmup'])

        sample = EpochPatchSampler(train, context.world_size, context.rank, seed=settings['seed'])
        loader = DataLoader(train, batch_size=batch_size, sampler=sample, num_workers=settings['workers'],
                            pin_memory=True, persistent_workers=True, prefetch_factor=4)
        torch.manual_seed(settings['seed'] + context.rank)
        iterator = iter(loader)
        timer = StageTimer(torch)
        steps = 76 if args.quality else (14 if args.compiled else 3)
        tail_batch = sample.num_samples % batch_size if args.quality else 0
        warmup = 3 if args.compiled else 1
        records, losses, gradients = [], [], []
        counters = None
        with ExitStack() as stack:
            if args.compiled:
                _compile_backbone(model, settings, context, stack)
                from torch._dynamo.utils import counters

                if not hasattr(model.lr_encoder.forward, '_torchdynamo_orig_callable'):
                    raise RuntimeError('LR encoder was not wrapped by torch.compile')
                wrapped = DistributedDataParallel(objective, device_ids=[context.local_rank],
                    broadcast_buffers=False, gradient_as_bucket_view=True, find_unused_parameters=False)
            else:
                wrapped = objective
            for module, method, name in (
                (model.lr_encoder,'forward','lr_encoder'), (model,'forward','bridge_head'),
                (model,'decode_prediction','pixel_refinement'),
                (objective.reconstruction,'forward','reconstruction_loss'),
                (atlas,'forward','jetatlas_regularizer'),
            ):
                timer.wrap(module, method, name, stack)
            groups = dict(lr_encoder=list(model.lr_encoder.parameters()), refinement=list(model.refinement.parameters()),
                          jetatlas=[p for p in atlas.parameters() if p.requires_grad])
            other = {id(p) for group in groups.values() for p in group}
            groups['bridge_head'] = [p for p in parameters if id(p) not in other]
            for index in range(steps + bool(tail_batch)):
                # The first update checks DDP at zero curriculum weight. Later
                # measurements use the fully active training graph and peak LR.
                objective.set_epoch(5. if index else 0.)
                if index == warmup:
                    torch.cuda.reset_peak_memory_stats(context.device)
                if index == steps:
                    sample.set_progress(0,sample.num_samples//batch_size,batch_size)
                    iterator = iter(loader)
                timed = warmup <= index < warmup+10
                timer.events = {} if timed else None
                start = time.perf_counter()
                batch = next(iterator)
                loader_ms = (time.perf_counter()-start)*1000
                with timer.mark('h2d'):
                    lr = batch['lr'].to(context.device, non_blocking=True)
                    hr = batch['hr'].to(context.device, non_blocking=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    terms = wrapped(lr, hr, batch['id'])
                if not torch.isfinite(terms['loss']):
                    raise FloatingPointError('Nonfinite preflight loss')
                with timer.mark('backward'):
                    terms['loss'].backward()
                if not timed and (index in {0, steps-1} or args.quality and index % 8 == 0):
                    gradients.append({name: float(torch.stack([p.grad.detach().float().norm()
                                         for p in group if p.grad is not None]).norm())
                                      for name,group in groups.items()})
                with timer.mark('optimizer_and_ema_step'):
                    grad = torch.nn.utils.clip_grad_norm_(parameters, settings['clip_grad_norm'], error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    ema.update(model)
                torch.cuda.synchronize(context.device)
                elapsed = (time.perf_counter()-start)*1000
                loss = float(terms['loss'].detach())
                potential = float(terms['jet_potential'].detach())
                if not math.isfinite(potential):
                    raise FloatingPointError('Nonfinite JetAtlas potential')
                losses.append(dict(loss=loss, jet_potential=potential, norm=float(grad),
                                   residual_rms_ratio=float(terms['start_residual_rms_ratio'].detach())))
                if timed:
                    row = timer.read()
                    row.update(dataloader_h2d=loader_ms+row['h2d'], loader_ms=loader_ms, wall_ms=elapsed)
                    records.append(row)
                if context.is_main and (index < 4 or (index+1) % 8 == 0):
                    print(json.dumps(dict(update=index+1, ms=elapsed, peak_gib=torch.cuda.max_memory_allocated()/GIB,
                                          **losses[-1])), flush=True)
                if index == steps and len(lr) != tail_batch:
                    raise RuntimeError('Preflight did not exercise the expected short last batch')
                del lr, hr, batch, terms
        peaks = dict(peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
        graph_count = counters['stats']['unique_graphs'] if counters is not None else 0
        if args.compiled and not graph_count:
            raise RuntimeError('No compiled graph executed')
        stages = {key: statistics.mean(row.get(key,0.) for row in records) for key in (*STAGES,'loader_ms','h2d')}
        local = dict(rank=context.rank, **peaks, timings=stages,
                     wall_ms=statistics.mean(row['wall_ms'] for row in records),
                     gradients=gradients, losses=losses, compiled_graphs=graph_count)
        ranks = [local]
        if context.is_distributed:
            ranks = [None]*context.world_size
            torch.distributed.all_gather_object(ranks,local)
        paired = validation_pair(ema.model, val.all_cases, cfg, context, os.environ['GSBM_SCRATCH_DIR']) if args.quality else None
        wall_ms = max(row['wall_ms'] for row in ranks)
        result = dict(batch_size=batch_size, checkpointing=cfg['model']['gradient_checkpointing'], ranks=ranks,
                      peak_allocated=max(row['peak_allocated'] for row in ranks),
                      peak_reserved=max(row['peak_reserved'] for row in ranks),
                      wall_ms=wall_ms, patches_per_second=1000*batch_size*context.world_size/wall_ms,
                      tail_batch=tail_batch,
                      validation=paired, stage_mean_ms={key:statistics.mean(row['timings'][key] for row in ranks)
                                                        for key in STAGES})
        context.main_call(lambda: atomic_save(result, args.output, json_file=True))
        del extractors
    finally:
        context.cleanup()


def preflight(args):
    scratch = args.scratch.resolve()
    cfg = prepare_config(args.config,args.inventory,scratch,args.run_dir.resolve(),
                         args.weights.resolve(strict=True),args.geometry.resolve(strict=True))
    devices = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(devices) != 4 or not all(devices):
        raise RuntimeError('Expected four Slurm CUDA devices')

    def trial(batch, checkpoint, tag, device=None, quality=False):
        candidate = copy.deepcopy(cfg)
        candidate['train'].update(batch_size=batch, accumulation_steps=1)
        candidate['model']['gradient_checkpointing'] = checkpoint
        config, output, log = (scratch/f'{tag}.{extension}' for extension in ('yaml','json','log'))
        config.write_text(yaml.safe_dump(candidate,sort_keys=False),encoding='utf-8')
        command = [sys.executable]
        env = dict(os.environ)
        if device is None:
            command.extend(('-m','torch.distributed.run','--standalone','--nproc-per-node=4'))
        else:
            env['CUDA_VISIBLE_DEVICES'] = device
        command.extend((str(Path(__file__).resolve()),'--worker','--config',str(config),
                        '--inventory',str(scratch/'trainval_inventory.json.gz'),'--output',str(output)))
        if device is None:
            command.append('--compiled')
        if quality:
            command.append('--quality')
        print(json.dumps(dict(trial=tag,batch_size=batch,checkpointing=checkpoint)),flush=True)
        with log.open('w',encoding='utf-8') as stream:
            process = subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
        details = log.read_text(encoding='utf-8',errors='replace')
        if process.returncode:
            if 'out of memory' in details.lower() or 'OutOfMemoryError' in details:
                print(json.dumps(dict(trial=tag,result='oom')),flush=True)
                return None
            raise RuntimeError(f'Preflight trial failed ({log})\n{details[-6000:]}')
        if device is None and 'Grad strides do not match bucket view strides' in details:
            raise RuntimeError(f'DDP gradient stride warning ({log})')
        row = json.loads(output.read_text(encoding='utf-8'))
        print(json.dumps({key:value for key,value in dict(trial=tag,**row).items() if key!='ranks'}),flush=True)
        return candidate,row

    with ThreadPoolExecutor(max_workers=4) as executor:
        trials = [executor.submit(trial,batch,mode,f'eager_{index}',devices[index])
                  for index,(batch,mode) in enumerate(CANDIDATES)]
        tested = [result for future in trials if (result := future.result()) is not None]
    eligible = [row for _,row in tested if row['peak_reserved'] <= PEAK_LIMIT]
    eligible.sort(key=lambda row: (row['peak_reserved'] >= 59*GIB,row['patches_per_second']),reverse=True)
    if not eligible:
        raise RuntimeError('No real-data eager trial fit within the A800 reservation budget')
    compiled = []
    for index,row in enumerate(eligible):
        result = trial(row['batch_size'],row['checkpointing'],f'ddp_{index}')
        if result is not None and result[1]['peak_reserved'] <= PEAK_LIMIT:
            compiled.append(result)
            if len(compiled) == 2:
                break
    if not compiled:
        raise RuntimeError('No compiled four-rank trial fit within the A800 reservation budget')
    selected, profile = max(compiled,key=lambda result: (result[1]['peak_reserved'] >= 59*GIB,
                                                        result[1]['patches_per_second']))
    quality = trial(profile['batch_size'],profile['checkpointing'],'quality',quality=True)
    if quality is None:
        raise RuntimeError('Selected candidate did not complete the real-data convergence trial')
    profile.update(convergence=quality[1],gate_job_id=os.environ['SLURM_JOB_ID'])
    (scratch/'measured.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
    delta = quality[1]['validation']['two_minus_one']
    if min(delta.values()) < 0:
        raise RuntimeError(f'Two-step preflight scores are below the one-step readout: {delta}')
    serialized = yaml.safe_dump(selected,sort_keys=False).encode('utf-8')
    (scratch/'formal.yaml').write_bytes(serialized)
    profile['formal_sha256'] = hashlib.sha256(serialized).hexdigest()
    (scratch/'selected.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--inventory',type=Path,required=True)
    for path in ('scratch','run-dir','weights','geometry','output'):
        parser.add_argument('--'+path,type=Path)
    for flag in ('worker','compiled','quality'):
        parser.add_argument('--'+flag,action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Use sbatch to allocate A800 GPUs')
    if args.worker and args.output:
        rank_trial(args)
    elif not args.worker and all((args.scratch,args.run_dir,args.weights,args.geometry)):
        preflight(args)
    else:
        parser.error('Expected worker output or controller scratch, run directory, weights and TRAIN geometry')


if __name__ == '__main__':
    main()
