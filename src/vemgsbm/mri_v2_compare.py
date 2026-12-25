"""Whole-case VAL comparison of offline, online-atlas and TTA inference."""
import argparse
import copy
from functools import lru_cache
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import torch

from .distributed import initialize_distributed
from .infer import tile_starts
from .jetatlas import JetAtlasRegularizer, validate_eb_settings
from .mri_compare import paired_comparison
from .mri_infer import _read_lq, make_mri_tile
from .mri_inventory import load_inventory
from .mri_perceptual import load_extractors
from .mri_transforms import TTA_MODES
from .mri_v2_train import evaluation_config, validate
from .runtime import atomic_save, build_models, fingerprint, load_checkpoint, project_path, setup


MIDPOINT_INTERVENTIONS = ('midpoint_zero', 'midpoint_cross_case')


def _donor_map(cases, seed):
    """A global derangement, independent of rank, case order and tile batch size."""
    if len(cases) < 2 or len({c.id.casefold() for c in cases}) != len(cases):
        raise ValueError('Cross-case midpoint evaluation requires at least two distinct VAL cases')
    ordered = sorted(cases, key=lambda c: hashlib.sha256(f'{seed}:{c.id}'.encode()).digest())
    return {case.id: ordered[(i+1) % len(ordered)] for i, case in enumerate(ordered)}


def _donor_tiles(case, patch):
    """Cycle over a donor's native LR tiles. Respect gaps and never read the paired HR."""
    depth, height, width = patch
    scale = case.scale
    ys = tile_starts(case.lr_shape[0], height//scale, max(1, height//scale//2))
    xs = tile_starts(case.lr_shape[1], width//scale, max(1, width//scale//2))

    @lru_cache(maxsize=2*depth)
    def read(index):
        return _read_lq(case, index)

    if not case.lq:
        raise ValueError('Empty midpoint donor')
    while True:
        for run in case.runs:
            zs = tile_starts(run[1]-run[0], depth, max(1, depth//2))
            for z,y,x in itertools.product(zs,ys,xs):
                yield make_mri_tile(case,run,(z,y*scale,x*scale),patch,scale,
                                    reader=read,with_native_lr=True)[2]


class MidpointProbe:
    """Change only the correction input. The recipient retains its own clean skip."""

    def __init__(self, model, intervention, donors, patch, device):
        if intervention not in MIDPOINT_INTERVENTIONS:
            raise ValueError('Unknown midpoint intervention')
        self.model, self.intervention = model, intervention
        self.donors, self.patch = donors, patch
        self.totals = torch.zeros(4, dtype=torch.float64, device=device)

    def __call__(self, case, normal_predictor):
        tiles = None
        if self.intervention == 'midpoint_cross_case':
            tiles = _donor_tiles(self.donors[case.id], self.patch)

        @torch.no_grad()
        def predict(lr, generator):
            replacement = None
            if tiles is not None:
                donor = torch.cat([next(tiles) for _ in range(len(lr))]).to(lr)
                base = self.model.prepare_base(donor)
                state = self.model.initial_state(donor,base)
                condition = self.model.lr_encoder(donor)
                first, features = self.model(state,condition,0.,trusted_time=True)
                if getattr(self.model, 'detail_bridge', False):
                    first = self.model.refined_anchor(first,features,base,condition)
                    replacement = self.model.correction_midpoint(first)
                else:
                    replacement = .5*first.float()

            def override(clean):
                changed = torch.zeros_like(clean) if replacement is None else replacement
                self.totals[0] += (changed-clean).square().sum(dtype=torch.float64)
                self.totals[1] += clean.numel()
                return changed

            result = self.model.restore(lr,steps=2,generator=generator,midpoint_override=override)
            # Both paths are deterministic. Score the response even when case-level
            # gains and regressions cancel or the final image is clipped.
            reference = normal_predictor(lr,generator)
            self.totals[2] += (result-reference).square().sum(dtype=torch.float64)
            self.totals[3] += result.numel()
            return result

        return predict

    def summarize(self, context):
        input_sse, input_count, output_sse, output_count = context.sum(self.totals.tolist())
        if not input_count or not output_count:
            raise RuntimeError('No midpoint intervention was observed')
        return dict(midpoint_change_rms=math.sqrt(input_sse/input_count),
                    unblended_sr_change_rms=math.sqrt(output_sse/output_count))


def _paired_summary(cases, records):
    """Wrap the flat VAL records in the historical case-bootstrap schema."""
    fingerprints = {case.id: case.fingerprint for case in cases}
    return dict(split='val',subset={'case_ids': sorted(fingerprints)},
                cases=[dict(case_id=row['case_id'],metrics=row,input_fingerprint=fingerprints[row['case_id']])
                       for row in records])


def _online_parameters(checkpoint,sampling):
    atlas_settings = checkpoint['jetatlas'].get('settings',{})
    values = dict(eb_tau=sampling.get('eb_tau',.1),
                  eb_noise_variance=sampling.get('eb_noise_variance',.001),
                  max_geometry_update=sampling.get('max_geometry_update',atlas_settings.get('max_geometry_update',.05)))
    validate_eb_settings(*values.values())
    return values


def comparison_configs(checkpoint, tta_mode="none", *, step_ablation=False,
                       eb_tau=None, eb_noise_variance=None, max_geometry_update=None):
    cfg=checkpoint['config']
    if tta_mode not in TTA_MODES:
        raise ValueError(f"Invalid MRI TTA mode {tta_mode!r}. Expected one of {TTA_MODES}.")
    if (checkpoint.get('format_version')!=6 or checkpoint.get('next_batch',0) or cfg.get('online_atlas',False)
        or not cfg.get('frequency_split') or not cfg.get('atlas_weight',0)
        or checkpoint.get('jetatlas') is None or checkpoint.get('jetatlas_state') is None):
        raise ValueError('Paired evaluation requires an offline-selected exp3 checkpoint with trained router/atlas')
    if 'test' in cfg['data']:
        raise ValueError('Paired development evaluation accepts TRAIN/VAL contracts only')
    offline=copy.deepcopy(cfg)
    offline.pop('tta_mode', None)
    online=copy.deepcopy(offline)
    online['online_atlas']=True
    overrides = dict(eb_tau=eb_tau,eb_noise_variance=eb_noise_variance,max_geometry_update=max_geometry_update)
    online['sampling'].update({key:value for key,value in overrides.items() if value is not None})
    _online_parameters(checkpoint,online['sampling'])
    if step_ablation:
        from .mri_v2 import is_isohat

        if (not is_isohat(cfg) or cfg['sampling']['steps'] != 2 or tta_mode not in {'x4','x8'}
                or cfg['sampling'].get('sampler_type', 'ode') != 'ode'):
            raise ValueError('Step comparison requires a two-step IsoHAT ODE checkpoint and x4 or x8 TTA')
        one_step = copy.deepcopy(offline)
        one_step['sampling']['steps'] = 1
        offline_tta = copy.deepcopy(offline)
        offline_tta['tta_mode'] = tta_mode
        variants = {'one_step': one_step, 'offline': offline, 'online_atlas': online,
                    f'offline_tta_{tta_mode}': offline_tta}
        if tta_mode == 'x8':
            online_tta = copy.deepcopy(online)
            online_tta['tta_mode'] = tta_mode
            variants['online_atlas_tta_x8'] = online_tta
        if cfg['model'].get('residual_correction',False):
            variants.update({name: copy.deepcopy(offline) for name in MIDPOINT_INTERVENTIONS})
        return variants
    if tta_mode == "none":
        return {'offline':offline,'online':online}
    if cfg['sampling'].get('sampler_type', 'ode') != 'ode':
        raise ValueError("MRI TTA comparison requires deterministic ODE inference")
    offline_tta=copy.deepcopy(offline)
    offline_tta['tta_mode']=tta_mode
    online_tta=copy.deepcopy(online)
    online_tta['tta_mode']=tta_mode
    return {'offline':offline,'online_atlas':online,
            f'offline_tta_{tta_mode}':offline_tta,f'online_atlas_tta_{tta_mode}':online_tta}


def verify_identity(checkpoint,identity):
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if any(row['split']=='test' for row in identity):
        raise ValueError('TEST is forbidden in paired development evaluation')
    if digest!=checkpoint['manifest_sha256'] or identity!=checkpoint['data_identity']:
        raise ValueError('Paired VAL inventory differs from training identity')


def _metric_delta(current,reference):
    return {key:current[key]-reference[key] for key in
            ('psnr','ssim','lpips','fid','local_variance_ratio','textured_region_ssim')}


def run(checkpoint,inventory,output,device='auto',*,tta_mode="none",step_ablation=False,
        eb_tau=None,eb_noise_variance=None,max_geometry_update=None):
    context=initialize_distributed(device)
    output=project_path(output)
    source=project_path(checkpoint)
    try:
        source_hash=context.main_call(lambda:fingerprint(source),broadcast_result=True)
        def freeze():
            output.mkdir(parents=True,exist_ok=False)
            frozen=output/'checkpoint.pt'
            with tempfile.TemporaryDirectory(prefix="mri-val-checkpoint-",
                                             dir=os.environ.get("GSBM_SCRATCH_DIR", output)) as scratch:
                temporary=Path(scratch)/frozen.name
                shutil.copyfile(source,temporary)
                if fingerprint(temporary)!=source_hash:
                    raise RuntimeError('Checkpoint changed while freezing; no comparison performed')
                temporary.replace(frozen)
            return str(frozen)
        frozen=Path(context.main_call(freeze,broadcast_result=True))
        ck=load_checkpoint(frozen)
        variants=comparison_configs(ck,tta_mode,step_ablation=step_ablation,eb_tau=eb_tau,
            eb_noise_variance=eb_noise_variance,max_geometry_update=max_geometry_update)
        cfg=variants['offline']
        online_by_mode={name:_online_parameters(ck,mode['sampling']) for name,mode in variants.items()
                        if mode.get('online_atlas',False)}
        eval_patch=evaluation_config(cfg)['data'].get('patch_size')
        cases,identity=load_inventory(inventory,cfg['data'],('val',))
        verify_identity(ck,identity)
        donors = (_donor_map(cases['val'],cfg['train']['validation_seed'])
                  if 'midpoint_cross_case' in variants else {})
        model,_=build_models(ck,context.device)
        atlas=JetAtlasRegularizer.from_payload(ck['jetatlas']).to(context.device)
        atlas.load_state_dict(ck['jetatlas_state'])
        atlas.eval().requires_grad_(False)
        extractors=load_extractors(project_path(cfg['perceptual']['weights_dir']),context.device)
        manifest=dict(checkpoint_sha256=source_hash,source_checkpoint=str(source),
            frozen_checkpoint=str(frozen),epoch=ck['epoch'],weights=ck.get('evaluation_weights','model'),
            selection='offline_VAL_best' if source.name=='best.pt' else 'explicit_checkpoint_or_last_fallback',
            online_metrics_reselect_weights=False,
            inventory_sha256=fingerprint(project_path(inventory)),test_used=False,
            sampling=cfg['sampling'],validation_seed=cfg['train']['validation_seed'],world_size=context.world_size,
            tta_mode=tta_mode,evaluation_patch_zyx=eval_patch,sampling_steps_by_mode={name: mode['sampling']['steps']
                                                     for name,mode in variants.items()},
            online_eb_by_mode=online_by_mode,online_eb_selected_from_val=False)
        if donors:
            manifest.update(midpoint_donors={key:case.id for key,case in donors.items()},
                            midpoint_protocol='The first-step skip stays fixed while the midpoint is zeroed or taken from another VAL LR case')
        context.main_call(lambda:atomic_save(manifest,output/'evaluation_identity.json',json_file=True))
        results={}
        responses, paired = {}, {}
        for name,candidate in variants.items():
            setup(candidate['train']['seed'],str(context.device),candidate['train'].get('threads',4))
            folder=output/name
            context.main_call(lambda:folder.mkdir())
            options = {}
            intervention = name if name in MIDPOINT_INTERVENTIONS else None
            if intervention:
                options['predictor_factory'] = MidpointProbe(model,name,donors,eval_patch,context.device)
            metrics,records=validate(model,cases['val'],candidate,context,folder,atlas,extractors,**options)
            if intervention:
                responses[name] = options['predictor_factory'].summarize(context)
            if donors and (intervention or name=='offline'):
                paired[name] = _paired_summary(cases['val'],records)
            results[name]=metrics
            context.main_call(lambda:atomic_save(dict(checkpoint_sha256=source_hash,
                online_atlas=candidate.get('online_atlas',False),tta_mode=candidate.get('tta_mode','none'),
                sampling_steps=candidate['sampling']['steps'],evaluation_patch_zyx=eval_patch,
                midpoint_intervention=intervention,midpoint_response=responses.get(name),
                online_eb=online_by_mode.get(name),metrics=metrics,cases=records),folder/'val.json',json_file=True))
            if context.is_main:print(json.dumps(dict(variant=name,checkpoint_sha256=source_hash,**metrics)),flush=True)
            if context.main_call(lambda:fingerprint(frozen),broadcast_result=True)!=source_hash:
                raise RuntimeError('Frozen weights changed between evaluations')
        online_name='online' if tta_mode == 'none' else 'online_atlas'
        report=dict(identity=manifest,results=results,
                    online_minus_offline=_metric_delta(results[online_name],results['offline']))
        if step_ablation:
            report['two_steps_minus_one_step']=_metric_delta(results['offline'],results['one_step'])
        if donors:
            report['midpoint_dependence'] = {
                name: dict(**responses[name],
                           intervention_minus_offline=_metric_delta(results[name],results['offline']),
                           paired_case_bootstrap=paired_comparison(paired['offline'],paired[name]))
                for name in MIDPOINT_INTERVENTIONS}
        if tta_mode != 'none':
            offline_tta=results[f'offline_tta_{tta_mode}']
            report['offline_tta_minus_offline']=_metric_delta(offline_tta,results['offline'])
            online_tta=results.get(f'online_atlas_tta_{tta_mode}')
            if online_tta is not None:
                report.update(online_tta_minus_online_atlas=_metric_delta(online_tta,results[online_name]),
                              online_tta_minus_offline_tta=_metric_delta(online_tta,offline_tta))
        context.main_call(lambda:atomic_save(report,output/'comparison.json',json_file=True))
        return report
    finally:
        context.cleanup()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--case-inventory',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='auto')
    p.add_argument('--tta-mode',choices=TTA_MODES,default="none")
    p.add_argument('--step-ablation',action='store_true')
    p.add_argument('--eb-tau',type=float)
    p.add_argument('--eb-noise-variance',type=float)
    p.add_argument('--max-geometry-update',type=float)
    a=p.parse_args();run(a.checkpoint,a.case_inventory,a.output,a.device,tta_mode=a.tta_mode,
                         step_ablation=a.step_ablation,eb_tau=a.eb_tau,eb_noise_variance=a.eb_noise_variance,
                         max_geometry_update=a.max_geometry_update)
