"""2.5D NAF/window/Z attention super-resolution with pixel-domain refinement."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .models import batch_time
from .momentum.model import HaarXY


def _online_eb_kwargs(model, tau, variance, maximum):
    options = {'tau_eb': model.eb_tau if tau is None else tau}
    variance = getattr(model,'eb_noise_variance',None) if variance is None else variance
    maximum = getattr(model,'max_geometry_update',None) if maximum is None else maximum
    if variance is not None:
        options['noise_variance'] = variance
    if maximum is not None:
        options['max_geometry_update'] = maximum
    return options


def batched_attention(query, key, value, max_batch=16384, *, attention_bias=None):
    """SDPA over independent sequences without exceeding CUDA launch grids.

    Cross-Z attention expands B*Y*X into SDPA's batch dimension. Fused CUDA
    backends in the deployed PyTorch 2.8 fail for large batches (e.g. 131072).
    Splitting only that dimension preserves every token, head and gradient;
    attention within each independent window/Z sequence remains unchanged.
    """
    if type(max_batch) is not int or max_batch < 1:
        raise ValueError('Attention max_batch must be a positive integer')
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError('Expected attention tensors shaped batch,heads,tokens,features')
    if not (query.shape[0] == key.shape[0] == value.shape[0]) or query.shape[0] < 1:
        raise ValueError('Attention tensors require aligned nonempty sequence batches')
    def attend(q, k, v):
        if attention_bias is None:
            return F.scaled_dot_product_attention(q, k, v)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attention_bias)

    if query.shape[0] <= max_batch:
        return attend(query, key, value)
    return torch.cat([attend(query[i:i+max_batch], key[i:i+max_batch], value[i:i+max_batch])
                      for i in range(0, query.shape[0], max_batch)], dim=0)


def _lanczos_axis(value, output, axis, radius=3):
    """Separable Lanczos with pixel-centre alignment and replicated boundaries."""
    size = value.shape[axis]
    coordinate = (torch.arange(output, device=value.device, dtype=torch.float32)+.5)*size/output-.5
    offsets = torch.arange(-radius+1, radius+1, device=value.device)
    ids = coordinate.floor().long()[:, None]+offsets
    distance = coordinate[:, None]-ids
    weight = torch.sinc(distance)*torch.sinc(distance/radius)
    weight = weight*(distance.abs() < radius)
    weight = (weight/weight.sum(-1, keepdim=True)).to(value)
    work = value.movedim(axis, -1)
    result = (work[..., ids.clamp(0, size-1)]*weight).sum(-1)
    return result.movedim(-1, axis)


def upsample_xy(lr, mode="bicubic", scale=4):
    """Upsample XY only; never interpolate across slice positions."""
    if lr.ndim != 5 or lr.shape[1] != 1 or mode not in {"bicubic", "lanczos", "bilinear"}:
        raise ValueError("Expected B1ZYX and bicubic/lanczos/bilinear interpolation")
    if type(scale) is not int or scale < 1:
        raise ValueError("Interpolation scale must be a positive integer")
    if mode == "lanczos":
        return _lanczos_axis(_lanczos_axis(lr, lr.shape[-1]*scale, -1), lr.shape[-2]*scale, -2)
    b, _, z, h, w = lr.shape
    planes = lr.transpose(1,2).reshape(b*z, 1, h, w)
    result = F.interpolate(planes, scale_factor=scale, mode=mode, align_corners=False)
    return result.reshape(b, z, 1, h*scale, w*scale).transpose(1,2)


class ChannelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))

    def forward(self, x):
        variance, mean = torch.var_mean(x, dim=1, keepdim=True, unbiased=False)
        return (x-mean)*torch.rsqrt(variance+1.e-6)*self.weight.to(x)+self.bias.to(x)


class NAFBlock25D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm1, self.norm2 = ChannelNorm(channels), ChannelNorm(channels)
        self.expand = nn.Conv3d(channels, 2*channels, 1)
        self.depthwise = nn.Conv3d(2*channels, 2*channels, (1,3,3), padding=(0,1,1), groups=2*channels)
        self.attention = nn.Conv3d(channels, channels, 1)
        self.project = nn.Conv3d(channels, channels, 1)
        self.ffn_in = nn.Conv3d(channels, 2*channels, 1)
        self.ffn_out = nn.Conv3d(channels, channels, 1)
        self.beta = nn.Parameter(torch.zeros(1,channels,1,1,1))
        self.gamma = nn.Parameter(torch.zeros(1,channels,1,1,1))
        self.cross_z = nn.Conv3d(channels, channels, (3,1,1), padding=(1,0,0),
                                 groups=channels, bias=False)
        nn.init.zeros_(self.cross_z.weight)

    def forward(self, x):
        normalized = self.norm1(x)
        a,b = self.depthwise(self.expand(normalized)).chunk(2,1)
        gate = a*b
        hidden = x+self.cross_z(normalized)
        hidden = hidden+self.beta.to(hidden)*self.project(gate*self.attention(gate.mean((-2,-1),keepdim=True)))
        a,b = self.ffn_in(self.norm2(hidden)).chunk(2,1)
        return hidden+self.gamma.to(hidden)*self.ffn_out(a*b)


class WindowAttention25D(nn.Module):
    """Bounded memory window attention, including odd XY sizes."""
    def __init__(self, channels, heads=4, window_size=8, shifted=False):
        super().__init__()
        self.heads = math.gcd(channels, heads)
        self.window_size, self.shifted = window_size, shifted
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels,3*channels)
        self.projection = nn.Linear(channels,channels)
        self.scale = nn.Parameter(torch.tensor(.1))

    def forward(self, x):
        b,c,z,h,w = x.shape
        size = self.window_size
        # Replicate padding avoids introducing artificial dark window borders.
        planes = x.permute(0,2,1,3,4).reshape(b*z,c,h,w)
        shift = size//2 if self.shifted else 0
        # Padding instead of cyclic roll prevents distant image edges mixing.
        top,left = shift,shift
        bottom,right = (-(h+top))%size, (-(w+left))%size
        if left or right or top or bottom:
            planes = F.pad(planes,(left,right,top,bottom),mode="replicate")
        hp,wp = planes.shape[-2:]
        tokens = planes.reshape(b*z,c,hp//size,size,wp//size,size).permute(0,2,4,3,5,1)
        tokens = tokens.reshape(-1,size*size,c)
        qkv = self.qkv(self.norm(tokens)).reshape(-1,size*size,3,self.heads,c//self.heads)
        q,k,v = qkv.permute(2,0,3,1,4).unbind(0)
        attended = batched_attention(q,k,v).transpose(1,2).reshape_as(tokens)
        attended = attended.reshape(b*z,hp//size,wp//size,size,size,c)
        attended = attended.permute(0,1,3,2,4,5).reshape(b,z,hp,wp,c)
        # The token-wise linear map commutes with cropping. Do not run
        # projection or its backward pass on discarded shifted borders.
        attended = self.projection(attended[:,:,top:top+h,left:left+w]).movedim(-1,1)
        return x+self.scale.to(attended)*attended


class CrossSliceAttention(nn.Module):
    """Attention across Z at each spatial site, without Z resampling."""
    def __init__(self, channels, heads=4, max_offset=16):
        super().__init__()
        self.heads = math.gcd(channels,heads)
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels,3*channels)
        self.projection = nn.Linear(channels,channels)
        self.scale = nn.Parameter(torch.tensor(.1))
        self.max_offset = max_offset
        self.relative_bias = nn.Parameter(torch.zeros(self.heads, 2*max_offset+1))

    def _attention_bias(self, z, device):
        positions = torch.arange(z, device=device)
        offsets = positions[None, :] - positions[:, None]
        indices = offsets.clamp(-self.max_offset, self.max_offset) + self.max_offset
        return self.relative_bias[:, indices].unsqueeze(0)

    def _attend(self, query, key, value, bias):
        # The depth axis is short. Explicit attention lets Inductor fuse the
        # scale, relative bias and softmax without a CUDA mask-stride contract.
        if query.dtype == torch.float16:
            with torch.autocast(query.device.type, enabled=False):
                scores = query.float() @ key.float().transpose(-2, -1)
        else:
            scores = query @ key.transpose(-2, -1)
        dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
        scores = scores.to(dtype)*query.shape[-1]**-.5 + bias.to(dtype)
        return scores.softmax(-1).to(value.dtype) @ value

    def forward(self,x):
        b,c,z,h,w = x.shape
        tokens = x.permute(0,3,4,2,1).reshape(b*h*w,z,c)
        qkv = self.qkv(self.norm(tokens)).reshape(b*h*w,z,3,self.heads,c//self.heads)
        q,k,v = qkv.permute(2,0,3,1,4).unbind(0)
        bias = self._attention_bias(z, q.device)
        # Long scans retain variable depth. Bound temporary score matrices when
        # depth is much larger than the default seven-slice patch.
        sites_per_batch = max(1, 2**25//(self.heads*z*z))
        if len(q) > sites_per_batch:
            attended = torch.cat([self._attend(*parts, bias)
                                  for parts in zip(q.split(sites_per_batch), k.split(sites_per_batch),
                                                   v.split(sites_per_batch), strict=True)])
        else:
            attended = self._attend(q, k, v, bias)
        attended = attended.transpose(1,2).reshape_as(tokens)
        attended = self.projection(attended).reshape(b,h,w,z,c).permute(0,4,3,1,2)
        return x+self.scale.to(attended)*attended


class HybridConditionEncoder(nn.Module):
    def __init__(self, widths, blocks, heads, window_size, gradient_checkpointing):
        super().__init__()
        self.checkpointing = gradient_checkpointing
        self.layers = nn.ModuleList()
        inputs = 1
        for index,(width,count) in enumerate(zip(widths,blocks,strict=True)):
            self.layers.append(nn.Sequential(
                nn.Conv3d(inputs,width,(1,3,3),stride=(1,1 if index == 0 else 2,1 if index == 0 else 2),padding=(0,1,1)),
                *[NAFBlock25D(width) for _ in range(count)],
                WindowAttention25D(width,heads,window_size,shifted=index%2 == 1),
                CrossSliceAttention(width,heads)))
            inputs = width

    def forward(self,lr,*,descriptor_only=False):
        if lr.ndim != 5 or lr.shape[1] != 1:
            raise ValueError("Expected B1ZYX native LR")
        levels = []
        for layer in self.layers:
            lr = (checkpoint(layer,lr,use_reentrant=False)
                  if self.checkpointing and self.training and torch.is_grad_enabled() else layer(lr))
            levels.append(lr)
            if descriptor_only:
                return lr
        return levels


class PixelRefinement(nn.Module):
    """PixelShuffle LR→2LR→HR followed by HR-grid NAF residual refinement."""
    def __init__(self, input_width, width):
        super().__init__()
        self.first = nn.Conv2d(input_width,4*width,3,padding=1)
        self.second = nn.Conv2d(width,4*width,3,padding=1)
        self.merge = nn.Conv3d(width+2,width,(1,3,3),padding=(0,1,1))
        self.naf = nn.Sequential(NAFBlock25D(width),NAFBlock25D(width))
        self.output = nn.Conv3d(width,1,(1,3,3),padding=(0,1,1))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,reconstruction,base,low,deterministic_reference=None, *, return_texture=False):
        b,c,z,h,w = low.shape
        planes = low.permute(0,2,1,3,4).reshape(b*z,c,h,w)
        planes = F.gelu(F.pixel_shuffle(self.first(planes),2))
        planes = F.gelu(F.pixel_shuffle(self.second(planes),2))
        features = planes.reshape(b,z,-1,4*h,4*w).permute(0,2,1,3,4)
        reference = reconstruction if deterministic_reference is None else deterministic_reference
        sources = (features, reference.to(features), base.to(features))
        if features.is_contiguous(memory_format=torch.channels_last_3d):
            # Singleton image channels can cause cat to choose NCDHW even
            # when PixelShuffle already produced channel-last features.
            combined = torch.cat([value.movedim(1, -1) for value in sources], -1).movedim(-1, 1)
        else:
            combined = torch.cat(sources, 1)
        hidden = self.naf(self.merge(combined))
        image = reconstruction+self.output(hidden)
        if return_texture:
            # Only the ridge profile installs this head. Project inside the
            # checkpoint to keep four HR channels rather than the NAF volume.
            return image, self.texture(hidden)
        return image


class HybridWaveletNAFNet25D(nn.Module):
    """Haar endpoint/epsilon network with an independent deterministic LL head."""
    predict_target = "x1"

    def __init__(self, widths=(48,96,128), blocks=(2,2,4), window_size=8, heads=4,
                 refine_width=32, sigma_bridge=0., use_band_whitening=True,
                 frequency_split=True, sampler_type="ode", solver="heun", temperature=0.,
                 gradient_checkpointing="refinement_only", base_interpolation="bicubic",
                 refinement_chunk=12):
        super().__init__()
        if (len(widths) != 3 or len(blocks) != 3 or min(widths) < 2 or min(blocks) < 1
                or window_size < 1 or heads < 1 or refine_width < 2):
            raise ValueError("Invalid Hybrid NAF widths, blocks, or attention sizes")
        if base_interpolation not in {"bicubic","lanczos","bilinear"}:
            raise ValueError("Unknown base interpolation")
        if not math.isfinite(sigma_bridge) or sigma_bridge < 0:
            raise ValueError("Invalid bridge sigma")
        if type(gradient_checkpointing) is not bool and gradient_checkpointing != "refinement_only":
            raise ValueError('gradient_checkpointing must be a boolean or "refinement_only"')
        if refinement_chunk is not None and (type(refinement_chunk) is not int or refinement_chunk < 1):
            raise ValueError('refinement_chunk must be a positive batch size or None')
        self.codec = HaarXY()
        self.mode,self.readout,self.spatial = "haar_bridge","endpoint",None
        self.sigma_0 = 0.
        self.sigma_bridge = sigma_bridge if frequency_split else 0.
        self.use_band_whitening,self.frequency_split = use_band_whitening,frequency_split
        self.sampler_type,self.solver,self.temperature = sampler_type,solver,temperature
        self.base_interpolation = base_interpolation
        self.gradient_checkpointing = gradient_checkpointing
        self.refinement_chunk = refinement_chunk
        self._legacy_refinement = False
        self.register_buffer("legacy_refinement", torch.tensor(False))
        self.eb_tau = .1
        self.register_buffer("band_mean",torch.zeros(16))
        self.register_buffer("band_std",torch.ones(16))
        self._band_stats_ready = not use_band_whitening
        self.register_buffer("band_stats_ready",torch.tensor(self._band_stats_ready))
        self.lr_encoder = HybridConditionEncoder(widths, blocks, heads, window_size,
                                                  gradient_checkpointing is True)
        a,b,c = widths
        self.state = nn.Conv3d(16,a,(1,3,3),padding=(0,1,1))
        self.time = nn.Sequential(nn.Linear(4,a),nn.SiLU(),nn.Linear(a,a))
        self.first = nn.Sequential(NAFBlock25D(a),WindowAttention25D(a,heads,window_size,True))
        self.down1 = nn.Conv3d(a,b,(1,3,3),stride=(1,2,2),padding=(0,1,1))
        self.second = nn.Sequential(NAFBlock25D(b),CrossSliceAttention(b,heads))
        self.down2 = nn.Conv3d(b,c,(1,3,3),stride=(1,2,2),padding=(0,1,1))
        self.deep = nn.Sequential(NAFBlock25D(c),WindowAttention25D(c,heads,window_size),CrossSliceAttention(c,heads))
        self.up2 = nn.Sequential(nn.Conv3d(c+b,b,1),NAFBlock25D(b))
        self.up1 = nn.Sequential(nn.Conv3d(b+a,a,1),NAFBlock25D(a))
        self.ll_head = nn.Conv3d(a,1,(1,3,3),padding=(0,1,1))
        self.endpoint = nn.Conv3d(a,15,(1,3,3),padding=(0,1,1))
        self.epsilon = nn.Conv3d(a,15,(1,3,3),padding=(0,1,1))
        self.refinement = PixelRefinement(a,refine_width)
        for head in (self.ll_head,self.endpoint,self.epsilon):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.epsilon.requires_grad_(bool(self.sigma_bridge))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Historical v2 weights predate both cross-Z additions. Zero keeps their
        # computation unchanged and retains the original LL-conditioned head.
        added = {prefix+name: parameter for name, parameter in self.named_parameters()
                 if ".cross_z." in name or name.endswith(".relative_bias")}
        historical = not any(key in state_dict for key in added)
        if historical:
            state_dict.update({key: torch.zeros_like(parameter) for key, parameter in added.items()})
        state_dict.setdefault(prefix+"legacy_refinement", self.legacy_refinement.new_tensor(historical))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
        self._legacy_refinement = bool(self.legacy_refinement)
        self._band_stats_ready = bool(self.band_stats_ready)

    def _run(self,layer,x):
        return (checkpoint(layer,x,use_reentrant=False)
                if self.gradient_checkpointing is True and self.training and torch.is_grad_enabled() else layer(x))

    def forward(self,state,condition,time,direction=0,bound=None,*,predict_noise=None,trusted_time=False):
        if state.ndim != 5 or state.shape[1] != 16:
            raise ValueError("Expected B16ZYX Haar bridge state")
        low,middle,deep = condition
        t = (torch.as_tensor(time, device=state.device, dtype=state.dtype).reshape(-1)
             if trusted_time else batch_time(time,state))[:,None]
        embedding = self.time(torch.cat((t,t.square(),(math.pi*t).sin(),(math.pi*t).cos()),1))
        a = self._run(self.first,self.state(state)+low+embedding[:,:,None,None,None])
        b = self._run(self.second,self.down1(a)+middle)
        c = self._run(self.deep,self.down2(b)+deep)
        def align(x,skip):
            return torch.cat((F.interpolate(x,size=skip.shape[-3:],mode="trilinear",align_corners=False),skip),1)
        hidden = self._run(self.up1,align(self._run(self.up2,align(c,b)),a))
        # The LL head has no access to the state or time, including in SDE mode.
        ll = self.ll_head(low)
        clean = torch.cat((ll,self.endpoint(hidden)),1)
        if predict_noise is None:
            predict_noise = bool(self.sigma_bridge)
        noise = (torch.cat((torch.zeros_like(ll), self.epsilon(hidden)), 1) if predict_noise
                 else clean.new_zeros(()).expand_as(clean))
        return clean,noise

    def zero_state(self,lr,base):
        if lr.shape != (*base.shape[:3],base.shape[-2]//4,base.shape[-1]//4):
            raise ValueError("Native LR must align with the XY x4 base")
        return lr.new_zeros(len(lr),16,*lr.shape[2:])

    def initial_state(self,lr,base,generator=None):
        return self.zero_state(lr,base)

    def prepare_base(self,lr):
        return upsample_xy(lr,self.base_interpolation)

    @torch.no_grad()
    def set_band_statistics(self,payload):
        from .mri_data import _haar_statistics
        mean,std = _haar_statistics(self.band_mean.new_zeros(1,16,1,1,1),payload["mean"],payload["std"])
        self.band_mean.copy_(mean.flatten())
        self.band_std.copy_(std.flatten())
        self.band_stats_ready.fill_(True)
        self._band_stats_ready = True

    def normalize_haar(self,value):
        if not self._band_stats_ready:
            raise ValueError("TRAIN Haar statistics must be fitted before use")
        return ((value-self.band_mean[None,:,None,None,None])/(self.band_std[None,:,None,None,None]+1.e-6)
                if self.use_band_whitening else value)

    def denormalize_haar(self,value):
        if not self._band_stats_ready:
            raise ValueError("TRAIN Haar statistics must be fitted before use")
        return (value*(self.band_std[None,:,None,None,None]+1.e-6)+self.band_mean[None,:,None,None,None]
                if self.use_band_whitening else value)

    def decode_prediction(self,coefficients,base,condition):
        physical = self.denormalize_haar(coefficients)
        reconstruction = base+self.codec.decode(physical)
        ll_reference = None
        if self.sigma_bridge or self._legacy_refinement:
            # Every pixel in a 4x4 block receives one quarter of its LL value.
            ll = physical[:, :1].repeat_interleave(4, -2).repeat_interleave(4, -1)
            ll_reference = base+.25*ll
        low = condition[0]
        if not (self.gradient_checkpointing and self.training and torch.is_grad_enabled()):
            return self.refinement(reconstruction, base, low, ll_reference)
        # Each item is independent in the HR head. Separate checkpoints keep
        # both activation creation and backward recomputation bounded by chunk.
        chunk = self.refinement_chunk
        if chunk is None or len(reconstruction) <= chunk:
            return checkpoint(self.refinement, reconstruction, base, low, ll_reference, use_reentrant=False)
        inputs = [value.split(chunk) for value in (reconstruction, base, low)]
        inputs.append((None,)*len(inputs[0]) if ll_reference is None else ll_reference.split(chunk))
        return torch.cat([checkpoint(self.refinement, *batch, use_reentrant=False)
                          for batch in zip(*inputs, strict=True)])

    @torch.no_grad()
    def restore(self,lr,base=None,steps=8,sigma=None,generator=None,atlas=None,noise_steps=None,
                sampler_type=None,solver=None,initial_state=None,*,eb_tau=None,eb_noise_variance=None,
                max_geometry_update=None):
        from .frequency_bridge import integrate_frequency_bridge
        base = self.prepare_base(lr)
        state = self.initial_state(lr,base,generator) if initial_state is None else initial_state
        if state.shape != (len(lr), 16, *lr.shape[2:]):
            raise ValueError("Initial state shape differs from native LR grid")
        condition = self.lr_encoder(lr)
        if self.frequency_split:
            curvature = ((lambda x,t:atlas.curvature_drift(x,lr))
                         if atlas is not None and self.sigma_bridge else None)
            eb_options = _online_eb_kwargs(self,eb_tau,eb_noise_variance,max_geometry_update)
            shrink = (lambda x,t:atlas.inference_refine(x,lr,**eb_options)
                      if t >= getattr(self,'online_geometry_start',1.) else x) if atlas is not None else None
            residual = integrate_frequency_bridge(lambda x,t:self(x,condition,t,trusted_time=True),state,steps,
                sigma_max=self.sigma_bridge,sampler_type=sampler_type or self.sampler_type,
                solver=solver or self.solver,temperature=self.temperature,generator=generator,
                noise_steps=noise_steps,curvature=curvature,shrink=shrink)
        else:
            residual,_ = self(state,condition,0.,trusted_time=True)
        return self.decode_prediction(residual,base,condition)


class PixelUnshuffleXY(nn.Module):
    """Lossless XY phases on the native LR grid, with independent Z planes."""
    factor = 4
    channels = 16

    def encode(self, image):
        if image.ndim != 5 or image.shape[1] != 1 or any(size % 4 for size in image.shape[-2:]):
            raise ValueError("PixelUnshuffle expects B1ZYX with XY sizes divisible by four")
        b, _, z, y, x = image.shape
        planes = image.transpose(1, 2).reshape(b*z, 1, y, x)
        phases = F.pixel_unshuffle(planes, self.factor)
        return phases.reshape(b, z, self.channels, y//4, x//4).transpose(1, 2)

    def decode(self, phases):
        if phases.ndim != 5 or phases.shape[1] != self.channels:
            raise ValueError("PixelShuffle expects B16ZYX")
        b, c, z, y, x = phases.shape
        planes = phases.transpose(1, 2).reshape(b*z, c, y, x)
        return F.pixel_shuffle(planes, self.factor).reshape(b, z, 1, 4*y, 4*x).transpose(1, 2)


class OverlappingCrossAttention25D(nn.Module):
    """Full-resolution window queries attend to overlapping pooled XY context."""
    def __init__(self, channels, heads=4, window_size=16):
        super().__init__()
        if window_size < 4 or window_size % 2 or channels % heads:
            raise ValueError("Overlapping attention requires an even window and divisible head width")
        self.heads = heads
        self.window_size = window_size
        self.query_norm = nn.LayerNorm(channels)
        self.context_norm = nn.LayerNorm(channels)
        self.query = nn.Linear(channels, channels)
        self.key_value = nn.Linear(channels, 2*channels)
        self.projection = nn.Linear(channels, channels)
        self.scale = nn.Parameter(torch.tensor(.1))

    def forward(self, x):
        b, c, z, h, w = x.shape
        size = self.window_size
        planes = x.permute(0, 2, 1, 3, 4).reshape(b*z, c, h, w)
        if h % size or w % size:
            planes = F.pad(planes, (0, (-w) % size, 0, (-h) % size), mode="replicate")
        ny, nx = (value//size for value in planes.shape[-2:])
        query = planes.reshape(b*z, c, ny, size, nx, size).permute(0, 2, 4, 3, 5, 1)
        query = query.reshape(-1, size*size, c)
        step, margin = size//2, max(1, size//8)
        context_size = step + 2*margin
        context = F.avg_pool2d(planes, 2, 2)
        # LayerNorm and KV are pointwise. Compute them once per pooled site,
        # before overlapping windows duplicate the context and its gradients.
        context = self.key_value(self.context_norm(context.movedim(1,-1))).movedim(-1,1)
        context = F.pad(context, (margin, margin, margin, margin), mode="replicate")
        context = context.unfold(2, context_size, step).unfold(3, context_size, step)
        heads = self.heads
        query = self.query(self.query_norm(query)).reshape(-1, size*size, heads, c//heads)
        kv = context.permute(0, 2, 3, 4, 5, 1).reshape(-1, context_size**2, 2, heads, c//heads)
        key, value = kv.permute(2, 0, 3, 1, 4).unbind(0)
        attend = batched_attention(query.transpose(1, 2), key, value)
        attend = self.projection(attend.transpose(1, 2).reshape(-1, size*size, c))
        attend = attend.reshape(b, z, ny, nx, size, size, c).permute(0, 6, 1, 2, 4, 3, 5)
        attend = attend.reshape(b, c, z, ny*size, nx*size)[..., :h, :w]
        return x + self.scale.to(attend)*attend


class _GatedChannelAttention25D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(2, channels//2)
        self.norm = ChannelNorm(channels)
        self.expand = nn.Conv3d(channels, 2*hidden, 1)
        self.local = nn.Conv3d(2*hidden, 2*hidden, (1,3,3), padding=(0,1,1), groups=2*hidden)
        self.attention = nn.Conv3d(hidden, hidden, 1)
        self.project = nn.Conv3d(hidden, channels, 1)
        self.scale = nn.Parameter(torch.tensor(.1))

    def forward(self, features):
        left, right = self.local(self.expand(self.norm(features))).chunk(2, dim=1)
        mixed = left * right
        gain = self.attention(mixed.mean((-2, -1), keepdim=True)).sigmoid()
        return features + self.scale.to(mixed)*self.project(mixed*gain)


class RHAG25D(nn.Module):
    """Residual hybrid attention with full XY resolution and local Z fusion."""
    def __init__(self, dim, heads=4, window_size=16, use_overlap=True):
        super().__init__()
        if type(window_size) is not int or window_size < 4 or window_size % 2:
            raise ValueError("RHAG requires an even window size of at least four")
        if type(use_overlap) is not bool:
            raise ValueError("RHAG use_overlap must be a boolean")
        self.regular = WindowAttention25D(dim, heads, window_size)
        self.regular_cab = _GatedChannelAttention25D(dim)
        self.shifted = WindowAttention25D(dim, heads, window_size, shifted=True)
        self.shifted_cab = _GatedChannelAttention25D(dim)
        self.overlap = OverlappingCrossAttention25D(dim, heads, window_size) if use_overlap else nn.Identity()
        self.cross_slice = CrossSliceAttention(dim, heads)
        self.local_3d = nn.Conv3d(dim, dim, (3,3,3), padding=1, groups=dim)
        self.project = nn.Conv3d(dim, dim, 1)
        self.scale = nn.Parameter(torch.tensor(.1))

    def forward(self, features):
        hidden = self.regular_cab(self.regular(features))
        hidden = self.shifted_cab(self.shifted(hidden))
        hidden = self.cross_slice(self.overlap(hidden))
        hidden = hidden + self.local_3d(hidden)
        return features + self.scale.to(hidden)*self.project(hidden)


class _IsoHATEncoder25D(nn.Module):
    def __init__(self, dim, heads, window_sizes, use_overlap):
        super().__init__()
        self.stem = nn.Conv3d(1, dim, (3,3,3), padding=1)
        self.groups = nn.ModuleList(RHAG25D(dim, heads, size, overlap)
                                    for size, overlap in zip(window_sizes, use_overlap, strict=True))
        self.project = nn.Conv3d(dim, dim, 1)
        self.checkpoint_groups = frozenset()

    def forward(self, lr):
        if lr.ndim != 5 or lr.shape[1] != 1:
            raise ValueError("Expected B1ZYX native LR")
        stem = self.stem(lr)
        features = stem
        use_checkpoint = self.training and torch.is_grad_enabled()
        for index, group in enumerate(self.groups):
            if use_checkpoint and index in self.checkpoint_groups:
                features = checkpoint(group, features, use_reentrant=False, preserve_rng_state=False)
            else:
                features = group(features)
        return stem + self.project(features)


def phase_detail(state):
    """Orthogonal projection onto the 15 zero-mean modes of each XY x4 cell."""
    if state.ndim != 5 or state.shape[1] != 16:
        raise ValueError('Expected 16 residual pixel phases')
    value = state.float()
    return value - value.mean(1, keepdim=True)


class DetailLift(nn.Module):
    """Linear and quadratic features of the observed HF midpoint, including adjacent slices."""
    def __init__(self, width):
        super().__init__()
        self.xy = nn.Conv3d(16, 32, (1,3,3), padding=(0,1,1), bias=False)
        self.z = nn.Conv3d(32, 32, (3,1,1), padding=(1,0,0), groups=32, bias=False)
        self.mix = nn.Conv3d(32, width, 1, bias=False)
        nn.init.normal_(self.mix.weight, std=1.e-3)

    def forward(self, midpoint):
        xy = self.xy(midpoint)
        left, right = (xy + self.z(xy)).chunk(2, dim=1)
        return self.mix(torch.cat((left, left*right.tanh()), 1))


class IsoHATBridge25D(nn.Module):
    """Deterministic endpoint bridge with a reusable native-LR attention encoder."""
    predict_target = "x1"

    def __init__(self, dim=128, groups=6, window_size=16, heads=4, refine_width=48,
                 state_codec="pixel_unshuffle", sigma_bridge=0., use_band_whitening=True,
                 frequency_split=True, sampler_type="ode", solver="euler", temperature=0.,
                 gradient_checkpointing=True, base_interpolation="bicubic", refinement_chunk=4,
                 bridge_width=64, *, window_sizes=None, use_overlap=True, bridge_blocks=1,
                 bridge_window_size=8, residual_correction=False, detail_bridge=False):
        super().__init__()
        if (any(type(value) is not int or value < 1 for value in (dim, groups, window_size, heads, refine_width, bridge_width))
                or dim % heads or window_size < 4 or window_size % 2):
            raise ValueError("Invalid IsoHAT widths, groups, heads or window size")
        if window_sizes is None:
            window_sizes = (window_size,)*groups
        elif not isinstance(window_sizes, (list, tuple)) or len(window_sizes) != groups:
            raise ValueError("IsoHAT window_sizes must have one window size per group")
        if type(use_overlap) is bool:
            use_overlap = (use_overlap,)*groups
        elif not isinstance(use_overlap, (list, tuple)) or len(use_overlap) != groups:
            raise ValueError("IsoHAT use_overlap must be a boolean or specify one flag per group")
        if (type(bridge_blocks) is not int or bridge_blocks not in (1,2)
                or type(bridge_window_size) is not int or bridge_window_size < 1):
            raise ValueError("IsoHAT requires one or two bridge blocks and a positive bridge window size")
        if not frequency_split or sigma_bridge != 0. or sampler_type != "ode" or temperature != 0.:
            raise ValueError("IsoHAT requires a deterministic ODE bridge")
        if solver not in {"euler", "heun"} or base_interpolation not in {"bicubic", "lanczos", "bilinear"}:
            raise ValueError("Invalid IsoHAT solver or base interpolation")
        if state_codec not in {"pixel_unshuffle", "haar"}:
            raise ValueError("IsoHAT state_codec must be pixel_unshuffle or haar")
        if refinement_chunk is not None and (type(refinement_chunk) is not int or refinement_chunk < 1):
            raise ValueError("refinement_chunk must be a positive batch size or None")

        self.mode, self.readout, self.spatial = "haar_bridge", "endpoint", None
        self.sigma_0 = self.sigma_bridge = self.temperature = 0.
        self.frequency_split = True
        self.sampler_type, self.solver = sampler_type, solver
        self.base_interpolation = base_interpolation
        self.refinement_chunk = refinement_chunk
        self.eb_tau = .1
        self.online_geometry_start = 1.
        self.state_codec = state_codec
        self.codec = PixelUnshuffleXY() if state_codec == "pixel_unshuffle" else HaarXY()
        self.atlas_codec = HaarXY()
        self.use_band_whitening = use_band_whitening
        self._band_stats_ready = not use_band_whitening
        self.register_buffer("band_mean", torch.zeros(1, 16, 1, 1, 1))
        self.register_buffer("band_std", torch.ones(1, 16, 1, 1, 1))
        self.register_buffer("state_mean", torch.zeros(1, 16, 1, 1, 1))
        self.register_buffer("state_std", torch.ones(1, 16, 1, 1, 1))
        self.register_buffer("band_stats_ready", torch.tensor(self._band_stats_ready))

        self.lr_encoder = _IsoHATEncoder25D(dim, heads, window_sizes, use_overlap)
        self.set_gradient_checkpointing(gradient_checkpointing)
        self.condition = nn.Conv3d(dim, bridge_width, 1)
        self.state = nn.Conv3d(16, bridge_width, (1,3,3), padding=(0,1,1))
        self.norm = ChannelNorm(bridge_width)
        self.time = nn.Sequential(nn.Linear(4, bridge_width), nn.SiLU(), nn.Linear(bridge_width, 2*bridge_width))
        self.bridge = _GatedChannelAttention25D(bridge_width)
        if bridge_blocks == 2:
            self.bridge = nn.Sequential(self.bridge, WindowAttention25D(bridge_width, heads, bridge_window_size),
                                        _GatedChannelAttention25D(bridge_width))
        self.endpoint = nn.Conv3d(bridge_width, 16, (1,3,3), padding=(0,1,1))
        self.residual_correction = residual_correction
        self.detail_bridge = detail_bridge
        if detail_bridge and not residual_correction:
            raise ValueError('The detail bridge requires residual correction')
        if residual_correction:
            if solver != 'euler' or state_codec != 'pixel_unshuffle' or not use_band_whitening:
                raise ValueError('Residual correction needs Euler and TRAIN-whitened pixel phases')
            self.correction = nn.Conv3d(bridge_width, 16, (1,3,3), padding=(0,1,1))
            nn.init.normal_(self.correction.weight, std=1.e-4)
            nn.init.zeros_(self.correction.bias)
        if detail_bridge:
            self.detail_lift = DetailLift(bridge_width)
        self.refinement = PixelRefinement(bridge_width, refine_width)
        for head in (self.endpoint, self.refinement.output):
            nn.init.normal_(head.weight, std=1.e-3)
            nn.init.zeros_(head.bias)

    def set_gradient_checkpointing(self, mode):
        """Change training recomputation without rebuilding the model or optimizer."""
        groups = len(self.lr_encoder.groups)
        if type(mode) is bool:
            count = groups if mode else 0
        elif mode == "refinement_only":
            count = 0
        elif type(mode) is int and 0 < mode < groups:
            count = mode
        else:
            raise ValueError("gradient_checkpointing must be a boolean, refinement_only or a partial group count")
        self.gradient_checkpointing = mode
        # OCAB retains an extra set of full-grid activations. Prefer its larger
        # windows, then space checkpoints evenly among groups of equal cost.
        # Uniform v3 trunks still use the original evenly spaced schedule.
        tiers = {}
        for index, group in enumerate(self.lr_encoder.groups):
            priority = isinstance(group.overlap, OverlappingCrossAttention25D), group.regular.window_size
            tiers.setdefault(priority, []).append(index)
        selected = []
        for priority in sorted(tiers, reverse=True):
            if len(selected) == count:
                break
            indices = tiers[priority]
            take = min(len(indices), count-len(selected))
            selected.extend(indices[(2*i+1)*len(indices)//(2*take)] for i in range(take))
        self.lr_encoder.checkpoint_groups = frozenset(selected)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys,
                              unexpected_keys, error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys,
                                      unexpected_keys, error_msgs)
        self._band_stats_ready = bool(self.band_stats_ready)

    @torch.no_grad()
    def set_band_statistics(self, payload):
        from .mri_data import _haar_statistics

        mean, std = _haar_statistics(self.band_mean, payload["mean"], payload["std"])
        self.band_mean.copy_(mean)
        self.band_std.copy_(std)
        if self.state_codec == "haar":
            state_mean, state_std = mean, std
        else:
            state_mean, state_std = _haar_statistics(self.state_mean, payload["state_mean"], payload["state_std"])
        if self.detail_bridge and not torch.equal(state_std, state_std.flatten()[0].expand_as(state_std)):
            raise ValueError('The detail bridge needs a shared TRAIN pixel residual scale')
        self.state_mean.copy_(state_mean)
        self.state_std.copy_(state_std)
        self.band_stats_ready.fill_(True)
        self._band_stats_ready = True

    def _whiten(self, value, mean, std, inverse=False):
        if not self._band_stats_ready:
            raise ValueError("TRAIN residual statistics must be fitted before use")
        if not self.use_band_whitening:
            return value
        scale = std + 1.e-6
        return value*scale+mean if inverse else (value-mean)/scale

    def normalize_state(self, value):
        return self._whiten(value, self.state_mean, self.state_std)

    def denormalize_state(self, value):
        return self._whiten(value, self.state_mean, self.state_std, inverse=True)

    def normalize_haar(self, value):
        return self._whiten(value, self.band_mean, self.band_std)

    def denormalize_haar(self, value):
        return self._whiten(value, self.band_mean, self.band_std, inverse=True)

    def to_atlas_coefficients(self, state):
        if self.state_codec == "haar":
            return state
        with torch.autocast(state.device.type, enabled=False):
            if state.dtype in (torch.bfloat16, torch.float16):
                state = state.float()
            physical = self.denormalize_state(state)
            basis = self.atlas_codec.basis.to(physical)
            return self.normalize_haar(torch.einsum("oc,bczyx->bozyx", basis, physical))

    def sparse_detail_rows(self, rows):
        """Whiten 3x3 neighborhoods of pixel phases in TRAIN Haar coordinates."""
        b, count, _ = rows.shape
        state = rows.reshape(b,count,16,1,9).transpose(1,2)
        hf = self.to_atlas_coefficients(state)[:,1:]
        return hf.transpose(1,2).reshape(b,count,135)

    def from_atlas_coefficients(self, coefficients):
        if self.state_codec == "haar":
            return coefficients
        with torch.autocast(coefficients.device.type, enabled=False):
            if coefficients.dtype in (torch.bfloat16, torch.float16):
                coefficients = coefficients.float()
            physical = self.denormalize_haar(coefficients)
            basis = self.atlas_codec.basis.to(physical)
            return self.normalize_state(torch.einsum("oc,bozyx->bczyx", basis, physical))

    def prepare_base(self, lr):
        return upsample_xy(lr, self.base_interpolation)

    def zero_state(self, lr, base):
        if lr.ndim != 5 or lr.shape[1] != 1 or base.shape != (*lr.shape[:3], 4*lr.shape[-2], 4*lr.shape[-1]):
            raise ValueError("Native LR must align with the XY x4 base")
        return lr.new_zeros(len(lr), 16, *lr.shape[2:])

    def initial_state(self, lr, base, generator=None):
        return self.zero_state(lr, base)

    def forward(self, state, condition, time, direction=0, bound=None, *, predict_noise=False,
                trusted_time=False, correction=False, projected=False):
        if state.ndim != 5 or state.shape[1] != 16:
            raise ValueError("Expected B16ZYX bridge state")
        if predict_noise:
            raise ValueError("IsoHAT predicts a deterministic endpoint")
        t = (torch.as_tensor(time, device=state.device, dtype=state.dtype).reshape(-1)
             if trusted_time else batch_time(time,state))[:, None]
        embedding = self.time(torch.cat((t, t.square(), (math.pi*t).sin(), (math.pi*t).cos()), dim=1))
        gain, bias = embedding[:, :, None, None, None].chunk(2, dim=1)
        anchor = condition if projected else self.condition(condition)
        observed = self.state(state)
        if correction and self.detail_bridge:
            observed = observed + self.detail_lift(state)
        mixed = self.norm(anchor + observed)
        features = self.bridge(anchor + mixed*(1+gain.to(mixed)) + bias.to(mixed))
        if correction:
            if not self.residual_correction:
                raise ValueError('No residual correction head in this model')
            return self.correction(features), features
        return self.endpoint(features), features

    def correct_endpoint(self, anchor, midpoint, condition):
        """Keep the skip clean even when the conditioning midpoint is perturbed."""
        delta, features = self(midpoint, condition, .5, trusted_time=True, correction=True)
        if self.detail_bridge:
            delta = phase_detail(delta)
        return anchor.detach().float() + delta.float(), features, delta.float()

    def refined_anchor(self, coefficients, features, base, condition):
        """Express the actual first-step SR as phase coordinates for the second step."""
        sr = self.decode_prediction(coefficients, base, condition, bridge_features=features)
        return self.normalize_state(self.codec.encode(sr.float() - base.float()))

    def correction_midpoint(self, anchor):
        value = phase_detail(anchor) if self.detail_bridge else anchor.float()
        return .5 * value

    def detail_readout(self, endpoint, base):
        # Already refined. A second unconstrained HR network would break the DC invariant.
        return base.float() + self.codec.decode(self.denormalize_state(endpoint.float()))

    def decode_prediction(self, coefficients, base, condition, bridge_features=None, *, return_texture=False):
        reconstruction = base + self.codec.decode(self.denormalize_state(coefficients))
        features = self.condition(condition) if bridge_features is None else bridge_features
        options = dict(return_texture=True) if return_texture else {}
        if not (self.gradient_checkpointing and self.training and torch.is_grad_enabled()):
            return self.refinement(reconstruction, base, features, **options)
        chunk = self.refinement_chunk or len(reconstruction)
        if len(reconstruction) <= chunk:
            return checkpoint(self.refinement, reconstruction, base, features, use_reentrant=False,
                              preserve_rng_state=False, **options)
        inputs = (tensor.split(chunk) for tensor in (reconstruction, base, features))
        parts = [checkpoint(self.refinement, *batch, use_reentrant=False, preserve_rng_state=False, **options)
                 for batch in zip(*inputs, strict=True)]
        if return_texture:
            return tuple(torch.cat(items) for items in zip(*parts, strict=True))
        return torch.cat(parts)

    @torch.no_grad()
    def restore(self, lr, base=None, steps=2, sigma=None, generator=None, atlas=None, noise_steps=None,
                sampler_type=None, solver=None, initial_state=None, *, eb_tau=None, eb_noise_variance=None,
                max_geometry_update=None, midpoint_override=None):
        from .frequency_bridge import integrate_frequency_bridge

        if sampler_type not in {None, "ode"} or sigma not in {None, 0.} or noise_steps is not None:
            raise ValueError("IsoHAT restoration accepts only deterministic ODE sampling")
        base = self.prepare_base(lr) if base is None else base
        state = self.initial_state(lr, base, generator) if initial_state is None else initial_state
        if state.shape != (len(lr), 16, *lr.shape[2:]):
            raise ValueError("Initial state shape differs from native LR grid")
        condition = self.lr_encoder(lr)
        eb_options = _online_eb_kwargs(self,eb_tau,eb_noise_variance,max_geometry_update)

        def predict(value, time):
            return self(value, condition, time, trusted_time=True)

        def shrink(value, time):
            if time < self.online_geometry_start:
                return value
            haar = self.to_atlas_coefficients(value)
            refined = atlas.inference_refine(haar, lr, **eb_options)
            return self.from_atlas_coefficients(torch.cat((haar[:, :1], refined[:, 1:]), dim=1))

        if midpoint_override is not None and (not self.residual_correction or steps != 2):
            raise ValueError('Midpoint interventions require two correction steps')
        if self.residual_correction:
            if steps not in (1, 2) or (solver or self.solver) != 'euler' or initial_state is not None:
                raise ValueError('Residual correction requires one or two Euler steps from zero')
            first, features = predict(state, 0.)
            if self.detail_bridge:
                first = self.refined_anchor(first, features, base, condition)
            endpoint = first
            if steps == 2:
                midpoint = self.correction_midpoint(first)
                if midpoint_override is not None:
                    midpoint = midpoint_override(midpoint)
                    if midpoint.shape != first.shape or not torch.isfinite(midpoint).all():
                        raise ValueError('Invalid intervention midpoint')
                endpoint, features, _ = self.correct_endpoint(first, midpoint, condition)
            if atlas is not None:
                endpoint = shrink(endpoint, 1.)
            if not torch.isfinite(endpoint).all():
                raise FloatingPointError('Nonfinite corrected endpoint')
            if self.detail_bridge:
                return self.detail_readout(endpoint, base)
            return self.decode_prediction(endpoint, base, condition, bridge_features=features)
        endpoint, features = integrate_frequency_bridge(
            predict, state, steps, solver=solver or self.solver, return_aux=True,
            shrink=shrink if atlas is not None else None, preserve_ll=False)
        return self.decode_prediction(endpoint, base, condition, bridge_features=features)
