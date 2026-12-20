"""HERO single-condition VQ and one-way rolling State358 diffusion.

Both experts read one selected modality through the same condition encoder.
Raw receives detached condition memory and per-layer VQ K/V. Its gradients
cannot update either the VQ expert or the shared condition encoder.
"""
from contextlib import contextmanager
import copy
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from diffusion import DDPM
from vq_model import HEROModel, move_bundle, valid_tokens

PROTOCOL = 'v19_hero_single_shared_dip10_history30_future60_x0_v4'
CONDITIONING = 'hero_single_shared'
LEGACY_ROUTER_PROTOCOL = 'v19_v4_exact_oneway_dip10_history30_future60_x0_v3'
LEGACY_X0_PROTOCOL = 'v19_v4_exact_full_sequence_oneway_ddpm50_x0_v2'
LEGACY_EPSILON_PROTOCOL = 'v19_v4_exact_full_sequence_oneway_ddpm50_v1'
RAW_PREDICTION_TYPE = 'x0'


def detached(value):
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, dict):
        return {k: detached(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(detached(v) for v in value)
    return value


@contextmanager
def raw_randomness(device, seed=None):
    """Restore BOTH CPU and CUDA RNG; raw work cannot change subsequent VQ work."""
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        if seed is None:
            state = torch.cuda.get_rng_state(devices[0]) if devices else torch.get_rng_state()
            seed = int.from_bytes(hashlib.sha256(state.cpu().numpy().tobytes()).digest()[:8], 'little') % (2**63-1)
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.default_generators[devices[0]].manual_seed(seed)
        yield


@contextmanager
def observe_vq(model, *, layers=True):
    """Read-only instrumentation. It neither replaces nor modifies v4 forward."""
    capture = dict(kv=[None] * len(model.base.blocks))
    handles = []
    def inputs(module, args):
        ids, lengths, context = args
        capture.update(context=detached(context), lengths=lengths.detach(), ids=ids.detach())
    handles.append(model.register_forward_pre_hook(inputs))
    if layers:
        for index, block in enumerate(model.base.blocks):
            def save(module, args, index=index):
                # Original v4 MHA uses the same normalized x for Q, K and V.
                # Project only K/V under no_grad; preserve original MHA kernels.
                with torch.no_grad():
                    q = args[0].detach()
                    dim = module.embed_dim
                    bias = None if module.in_proj_bias is None else module.in_proj_bias[dim:]
                    k, v = F.linear(q, module.in_proj_weight[dim:].detach(),
                                    None if bias is None else bias.detach()).chunk(2, -1)
                    shape = (*q.shape[:2], module.num_heads, dim // module.num_heads)
                    capture['kv'][index] = (k.reshape(shape).transpose(1, 2), v.reshape(shape).transpose(1, 2))
            handles.append(block.self_attn.register_forward_pre_hook(save))
    try:
        yield capture
    finally:
        for handle in handles:
            handle.remove()


class RawBlock(nn.Module):
    def __init__(self, dim, heads, dropout, history=False):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.joint_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3*dim)
        self.joint_output = nn.Linear(dim, dim)
        if history:
            self.history_norm = nn.LayerNorm(dim)
            self.history_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(4*dim, dim), nn.Dropout(dropout))

    def joint(self, x, time, valid, vq_kv, vq_valid):
        """One-way mixture attention: continuous queries read detached discrete K/V."""
        b, length, dim = x.shape
        q, k, v = self.qkv(self.joint_norm(x)).reshape(b, length, 3, self.heads, dim//self.heads).unbind(2)
        q, k, v = (y.transpose(1, 2) for y in (q, k, v))
        # One joint attention distribution across both representations.
        keys = torch.cat((vq_kv[0].detach().to(k.dtype), k), 2)
        values = torch.cat((vq_kv[1].detach().to(v.dtype), v), 2)
        allowed = torch.cat((vq_valid, valid), 1)[:, None, None, :]
        out = F.scaled_dot_product_attention(q, keys, values, attn_mask=allowed,
                dropout_p=self.dropout if self.training else 0.)
        return self.joint_output(out.transpose(1, 2).reshape(b, length, dim))

    def forward(self, x, time, valid, vq_kv, vq_valid, context, history_context=None):
        x = x + self.joint(x, time, valid, vq_kv, vq_valid)
        if history_context is not None:
            q = self.history_norm(x)
            x = x + self.history_attn(q, history_context, history_context, need_weights=False)[0]
        q = self.cross_norm(x)
        memory = context['memory'].detach().to(q.dtype)
        x = x + self.cross_attn(q, memory, memory,
                               key_padding_mask=context['padding'], need_weights=False)[0]
        x = x + self.ff(self.ff_norm(x))
        return x.masked_fill(~valid[..., None], 0.)


class ContinuousAutoregressiveDiffusion(nn.Module):
    """Predict the clean, train-normalized State358 sequence at every timestep."""
    def __init__(self, dim, heads, layers, dropout=0., history_frames=0):
        super().__init__()
        self.dim = dim
        self.history_frames = history_frames
        # Recompute block activations on backward so FP32 B=1024 fits a 3090.
        # This has no parameters and is inactive in evaluation/no_grad calls.
        self.gradient_checkpointing = True
        self.input = nn.Linear(358, dim)
        if history_frames:
            self.history_input = nn.Linear(358, dim)
            self.history_positions = nn.Embedding(history_frames, dim)
        self.positions = nn.Embedding(4096, dim)
        self.time = nn.Sequential(nn.Linear(dim, 4*dim), nn.SiLU(), nn.Linear(4*dim, dim))
        self.blocks = nn.ModuleList(RawBlock(dim, heads, dropout, history=bool(history_frames)) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, 358)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, noisy, times, frame_lengths, vq_cache, *, history=None, frame_positions=None):
        if noisy.ndim != 3 or noisy.shape[-1] != 358 or noisy.shape[1] > 4096:
            raise ValueError('Expected full raw sequence [B,T,358], T <= 4096')
        if len(vq_cache['lengths']) != len(noisy) or len(vq_cache['kv']) != len(self.blocks):
            raise ValueError('VQ/raw batch or layer alignment mismatch')
        valid = valid_tokens(noisy, frame_lengths)
        n = vq_cache['ids'].shape[1]
        vq_valid = torch.arange(n, device=noisy.device)[None] < vq_cache['lengths'][:, None]
        half = self.dim // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=noisy.device) / max(half-1, 1))
        angles = times.float()[:, None] * freq[None]
        time = self.time(torch.cat((angles.cos(), angles.sin()), -1))
        if frame_positions is None:
            frame_positions = torch.arange(noisy.shape[1], device=noisy.device)[None].expand(len(noisy), -1)
        if frame_positions.shape != noisy.shape[:2] or bool(((frame_positions < 0) | (frame_positions >= 4096)).any()):
            raise ValueError('Invalid absolute raw frame positions')
        history_context = None
        if self.history_frames:
            if history is None or history.shape != (len(noisy), self.history_frames, 358):
                raise ValueError('Raw rolling prediction requires a complete clean history window')
            history_context = (self.history_input(history)
                + self.history_positions(torch.arange(self.history_frames, device=noisy.device))[None])
        x = (self.input(noisy.masked_fill(~valid[..., None], 0.)) + time[:, None]
             + self.positions(frame_positions))
        context = detached(vq_cache['context'])
        for layer, kv in zip(self.blocks, vq_cache['kv']):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, time, valid, kv, vq_valid, context,
                               history_context, use_reentrant=False)
            else:
                x = layer(x, time, valid, kv, vq_valid, context, history_context)
        return self.output(self.norm(x)).masked_fill(~valid[..., None], 0.)


class DisCoMoT(nn.Module):
    VERSION = 19

    def __init__(self, vq_args, normalization, raw_dropout=0., raw_seed=20261103,
                 raw_prediction_type=RAW_PREDICTION_TYPE, diffusion_steps=10,
                 history_frames=30, prediction_frames=60, raw_ema_decay=.9999,
                 raw_cfg_scale=7.5, use_raw_ema=True, raw_cond_drop_prob=.1,
                 conditioning=CONDITIONING, _vq=None):
        super().__init__()
        if conditioning != CONDITIONING:
            raise ValueError('v19 requires shared HERO single-condition memory; use a new RUN_DIR')
        if raw_prediction_type != RAW_PREDICTION_TYPE:
            raise ValueError('This model trains direct x0 prediction; epsilon weights require an explicit warm start')
        self.raw_prediction_type = raw_prediction_type
        self.protocol = PROTOCOL
        self.history_frames, self.prediction_frames = history_frames, prediction_frames
        self.raw_cfg_scale = raw_cfg_scale
        if not 0 <= raw_cond_drop_prob <= 1:
            raise ValueError('Invalid raw condition dropout probability')
        self.raw_cond_drop_prob = raw_cond_drop_prob
        self.raw_ema_decay = raw_ema_decay
        self.use_raw_ema = use_raw_ema
        self.vq = HEROModel(**vq_args) if _vq is None else _vq
        self.model_args = dict(vq_args=self.vq.model_args, normalization=normalization,
                              raw_dropout=raw_dropout, raw_seed=raw_seed,
                              raw_prediction_type=raw_prediction_type, diffusion_steps=diffusion_steps,
                              history_frames=history_frames, prediction_frames=prediction_frames,
                              raw_ema_decay=raw_ema_decay, raw_cfg_scale=raw_cfg_scale, use_raw_ema=use_raw_ema,
                              raw_cond_drop_prob=raw_cond_drop_prob, conditioning=conditioning)
        dim = self.vq.base.output.in_features
        heads = self.vq.base.blocks[0].self_attn.num_heads
        with raw_randomness('cpu', raw_seed):
            self.raw = ContinuousAutoregressiveDiffusion(dim, heads, len(self.vq.base.blocks), raw_dropout, history_frames=history_frames)
        self.raw_ema = copy.deepcopy(self.raw).requires_grad_(False).eval() if use_raw_ema else None
        if use_raw_ema:
            self.register_buffer('raw_ema_updates', torch.zeros((), dtype=torch.long))
        self.diffusion = DDPM(diffusion_steps)
        for name in ('state_mean', 'state_std'):
            value = torch.as_tensor(normalization[name], dtype=torch.float32)
            if value.shape != (358,) or not torch.isfinite(value).all() or (name == 'state_std' and not (value > 0).all()):
                raise ValueError('Invalid train-only State358 normalization')
            self.register_buffer(name, value.clone())

    @classmethod
    def from_config(cls, cfg, normalization):
        if cfg.get('conditioning') != CONDITIONING:
            raise ValueError('Old router configuration requires a new single-condition RUN_DIR')
        if 'base_config' in cfg:
            vq = HEROModel(cfg['base_config'], cond_drop_prob=cfg['cond_drop_prob'])
        else:
            vq = HEROModel.from_base(cfg['initial'], pretrained=cfg['pretrained'], cond_drop_prob=cfg['cond_drop_prob'])
        return cls(vq.model_args, normalization, cfg['raw_dropout'], cfg['seed']+19000,
                   diffusion_steps=cfg['ddpm_steps'], history_frames=cfg['generator_history'],
                   prediction_frames=cfg['prediction_horizon'], raw_ema_decay=cfg['raw_ema_decay'],
                   raw_cfg_scale=cfg['raw_cfg_scale'], raw_cond_drop_prob=cfg['raw_cond_drop_prob'], _vq=vq)

    def train(self, mode=True):
        super().train(mode)
        if self.raw_ema is not None:
            self.raw_ema.eval()
        return self

    @torch.no_grad()
    def update_raw_ema(self):
        if self.raw_ema is None:
            return
        for average, parameter in zip(self.raw_ema.parameters(), self.raw.parameters()):
            average.lerp_(parameter.detach(), 1-self.raw_ema_decay)
        for average, value in zip(self.raw_ema.buffers(), self.raw.buffers()):
            average.copy_(value)
        self.raw_ema_updates.add_(1)

    def cache_codes(self, codes, lengths, context):
        previous_routing = self.vq.last_routing
        try:
            with torch.no_grad(), observe_vq(self.vq) as cache:
                self.vq(codes, lengths, context)
        finally:
            self.vq.last_routing = previous_routing
        return cache

    def training_vq_loss(self, batch):
        # The collator selects the sole modality once. The VQ objective is CE;
        # there are no router/quality/pair/anchor/distillation objectives.
        with observe_vq(self.vq, layers=False) as observed:
            vq_loss, diagnostics = self.vq.loss(batch['target'], batch['lengths'], batch['bundle'],
                                              dataset=batch.get('dataset'))
        return vq_loss, diagnostics, observed['context']

    def training_raw_loss(self, batch, context, raw_seed):
        with raw_randomness(batch['raw'].device, raw_seed):
            # Teacher-forced full codes; inference substitutes the ONE sampled
            # VQ sequence. Rolling raw training independently drops original
            # semantic conditions, without inheriting v4 corruption/single-mode
            # augmentation or dropping motion history and codes.
            def fp32(value):
                if torch.is_tensor(value):
                    return value.float() if value.is_floating_point() else value
                if isinstance(value, dict): return {k:fp32(v) for k,v in value.items()}
                if isinstance(value, (tuple,list)): return type(value)(fp32(v) for v in value)
                return value
            if self.history_frames and batch.get('bundle') is not None:
                modes = [(module, module.training) for module in self.vq.modules()]
                try:
                    self.vq.eval()
                    with torch.no_grad():
                        drop = torch.rand(len(batch['target']), device=batch['raw'].device) < self.raw_cond_drop_prob
                        clean_context = self.vq.context(batch['bundle'], drop)
                        cache = detached(self.cache_codes(batch['target'], batch['lengths'], fp32(clean_context)))
                finally:
                    for module, training in modes:
                        module.training = training
            else:
                cache = self.cache_codes(batch['target'], batch['lengths'], fp32(context))
            history = positions = None
            future, lengths = batch['raw'], batch['frame_lengths']
            if self.history_frames and 'history' in batch:
                # The epoch dataset has already enumerated a fixed-stride window.
                # Never draw a second random anchor inside the model.
                history = (batch['history']-self.state_mean)/self.state_std
                positions = batch['global_future_positions']
            elif self.history_frames:
                from rolling import sample_windows
                window = sample_windows(future, lengths, self.history_frames, self.prediction_frames)
                future, lengths = window['raw_future'], window['frame_lengths']
                history = (window['history']-self.state_mean)/self.state_std
                positions = window['global_future_positions']
            valid = valid_tokens(future, lengths)
            clean = ((future - self.state_mean) / self.state_std).masked_fill(~valid[..., None], 0.)
            times = torch.randint(self.diffusion.steps, (len(clean),), device=clean.device)
            noise = torch.randn_like(clean).masked_fill(~valid[..., None], 0.)
            noisy = self.diffusion.q_sample(clean, times, noise).masked_fill(~valid[..., None], 0.)
            kwargs = dict(history=history, frame_positions=positions) if self.history_frames else {}
            predicted_clean = self.raw(noisy, times, lengths, cache, **kwargs)
            # DiP/MDM-style START_X supervision: predict normalized clean motion,
            # not the Gaussian noise used to construct the training input.
            error = (predicted_clean.float()-clean).square().mean(-1)
            raw_loss = ((error * valid).sum(-1) / lengths).mean()
        return raw_loss, dict(raw_mse=raw_loss.detach(), ddpm_t_mean=times.float().mean().detach())

    def training_losses(self, batch, raw_seed):
        vq_loss, diagnostics, context = self.training_vq_loss(batch)
        raw_loss, raw_diagnostics = self.training_raw_loss(batch, context, raw_seed)
        return vq_loss, raw_loss, dict(diagnostics, **raw_diagnostics)

    def predict_raw_clean(self, state, times, frame_lengths, cache, *, history=None, frame_positions=None):
        predictor = self.raw_ema if self.raw_ema is not None else self.raw
        kwargs = dict(history=history, frame_positions=frame_positions) if self.history_frames else {}
        return predictor(state, times, frame_lengths, cache, **kwargs).float()

    @torch.no_grad()
    def prepare_plan(self, frame_lengths, bundle, *, steps=8, temperature=1., cfg_scale=1., raw_cfg_scale=None):
        """Sample v4 once, then cache its read-only features for rolling raw plans."""
        if self.training:
            raise ValueError('Call eval() before sampling')
        if frame_lengths.ndim != 1 or not len(frame_lengths) or bool((frame_lengths < 1).any()) or int(frame_lengths.max()) > 4096:
            raise ValueError('Generation needs one frame length in [1,4096] per condition')
        raw_cfg_scale = self.raw_cfg_scale if raw_cfg_scale is None else raw_cfg_scale
        if not math.isfinite(raw_cfg_scale) or raw_cfg_scale < 0:
            raise ValueError('Invalid raw CFG scale')
        lengths = (frame_lengths + 3) // 4
        # Do not insert random draws before or inside the original VQ sampler.
        codes = self.vq.generate(lengths, bundle, steps=steps, temperature=temperature, cfg_scale=cfg_scale)
        routing = self.vq.last_routing.clone()
        with raw_randomness(frame_lengths.device):
            cache = self.cache_codes(codes, lengths, self.vq.context(bundle))
            null_cache = None
            if raw_cfg_scale != 1.:
                null_context = self.vq.context(bundle, torch.ones_like(lengths, dtype=torch.bool))
                # Keep the sampled codes, but remove condition information from
                # every VQ layer as well as the raw cross-attention memory.
                null_cache = self.cache_codes(codes, lengths, null_context)
        return dict(codes=codes, token_lengths=lengths, frame_lengths=frame_lengths.clone(),
                    cache=cache, null_cache=null_cache, raw_cfg_scale=raw_cfg_scale, modality_weights=routing)

    @torch.no_grad()
    def generate_segment(self, plan, frame_lengths, history, frame_offsets, *, raw_seed=None, initial_noise=None):
        """Predict only future states; actual history is never replaced internally."""
        if self.training:
            raise ValueError('Call eval() before sampling')
        if frame_lengths.ndim != 1 or not len(frame_lengths) or bool((frame_lengths < 1).any()):
            raise ValueError('Every active segment needs at least one future frame')
        if self.history_frames and int(frame_lengths.max()) > self.prediction_frames:
            raise ValueError('Raw segment exceeds its trained future horizon')
        if (frame_offsets.shape != frame_lengths.shape or bool((frame_offsets < 0).any())
                or bool((frame_offsets+frame_lengths > plan['frame_lengths']).any())):
            raise ValueError('Raw segment must stay inside the sampled VQ motion plan')
        if self.history_frames:
            if history is None or history.shape != (len(frame_lengths), self.history_frames, 358) or not torch.isfinite(history).all():
                raise ValueError('Rolling generation requires finite physical State358 history')
            normalized_history = (history-self.state_mean)/self.state_std
        else:
            if history is not None and history.numel():
                raise ValueError('This compatibility model requires empty history')
            normalized_history = None
        with raw_randomness(frame_lengths.device, raw_seed):
            shape = (len(frame_lengths), int(frame_lengths.max()), 358)
            state = torch.randn(shape, device=frame_lengths.device) if initial_noise is None else initial_noise.to(frame_lengths.device, torch.float32).clone()
            if state.shape != shape or not torch.isfinite(state).all():
                raise ValueError('Invalid raw initial noise')
            valid = valid_tokens(state, frame_lengths)
            state.masked_fill_(~valid[..., None], 0.)
            positions = (frame_offsets[:, None]+torch.arange(shape[1], device=state.device)[None]).masked_fill(~valid, 0)
            kwargs = dict(history=normalized_history, frame_positions=positions) if self.history_frames else {}
            for step in range(self.diffusion.steps-1, -1, -1):
                times = torch.full_like(frame_lengths, step)
                predicted_clean = self.predict_raw_clean(state, times, frame_lengths, plan['cache'], **kwargs)
                if plan['null_cache'] is not None:
                    unconditional = self.predict_raw_clean(state, times, frame_lengths, plan['null_cache'], **kwargs)
                    predicted_clean = unconditional + plan['raw_cfg_scale'] * (predicted_clean-unconditional)
                noise = torch.randn_like(state) if step else torch.zeros_like(state)
                state = self.diffusion.reverse_step(state, times, predicted_clean=predicted_clean,
                                                    noise=noise).masked_fill(~valid[..., None], 0.)
                if not torch.isfinite(state).all():
                    raise FloatingPointError('Nonfinite DDPM sample at step %d' % step)
            raw = (state * self.state_std + self.state_mean).masked_fill(~valid[..., None], 0.)
        return dict(raw_state=raw, frame_lengths=frame_lengths.clone(), ddpm_steps=self.diffusion.steps,
                    raw_prediction_type=self.raw_prediction_type)

    @torch.no_grad()
    def generate(self, frame_lengths, bundle, *, steps=8, temperature=1., cfg_scale=1.,
                 raw_cfg_scale=None, raw_seed=None, initial_noise=None, history=None):
        """Standalone autoregression; closed-loop rollout calls generate_segment.

The initial history is supplied by the caller. Only this standalone method uses
predicted tails as later history, as DiP does outside the simulator.
"""
        maximum = 4095 if self.history_frames else 4096
        if (frame_lengths.ndim != 1 or not len(frame_lengths)
                or bool((frame_lengths < 1).any()) or int(frame_lengths.max()) > maximum):
            raise ValueError('Generation needs positive future lengths within the positional capacity')
        if not self.history_frames:
            if history is not None and history.numel():
                raise ValueError('This compatibility model requires empty history')
            scale = cfg_scale if raw_cfg_scale is None else raw_cfg_scale
            plan = self.prepare_plan(frame_lengths, bundle, steps=steps, temperature=temperature,
                                     cfg_scale=cfg_scale, raw_cfg_scale=scale)
            result = self.generate_segment(plan, frame_lengths, None, torch.zeros_like(frame_lengths),
                                           raw_seed=raw_seed, initial_noise=initial_noise)
        else:
            if (history is None or history.shape != (len(frame_lengths), self.history_frames, 358)
                    or not torch.isfinite(history).all()):
                raise ValueError('Standalone inference requires an initial State358 history window')
            if initial_noise is not None:
                raise ValueError('Pass per-segment initial_noise to generate_segment for controlled experiments')
            plan = self.prepare_plan(frame_lengths+1, bundle, steps=steps, temperature=temperature,
                                     cfg_scale=cfg_scale, raw_cfg_scale=raw_cfg_scale)
            output = torch.zeros(len(frame_lengths), int(frame_lengths.max()), 358, device=frame_lengths.device)
            current_history = history.clone()
            with raw_randomness(frame_lengths.device, raw_seed):
                seed = int(torch.randint(2**31, (), device='cpu'))
            for start in range(0, int(frame_lengths.max()), self.prediction_frames):
                indices = (frame_lengths > start).nonzero(as_tuple=True)[0]
                def select(value):
                    if torch.is_tensor(value) and value.ndim and value.shape[0] == len(frame_lengths):
                        return value[indices]
                    if isinstance(value, dict): return {k:select(v) for k,v in value.items()}
                    if isinstance(value, (list,tuple)): return type(value)(select(v) for v in value)
                    return value
                counts = (frame_lengths[indices]-start).clamp(max=self.prediction_frames)
                result = self.generate_segment(select(plan), counts, current_history[indices],
                    torch.full_like(counts, start+1), raw_seed=seed+start)
                for j, index in enumerate(indices.tolist()):
                    count = int(counts[j])
                    future = result['raw_state'][j, :count]
                    output[index, start:start+count] = future
                    current_history[index] = torch.cat((current_history[index], future), 0)[-self.history_frames:]
            result = dict(raw_state=output, frame_lengths=frame_lengths.clone(), ddpm_steps=self.diffusion.steps,
                          raw_prediction_type=self.raw_prediction_type)
        result.update(codes=plan['codes'], token_lengths=plan['token_lengths'], modality_weights=plan['modality_weights'])
        return result


def load_model(path, device='cpu', *, allow_legacy_epsilon=False):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError('Expected a v19 checkpoint dictionary')
    arguments = checkpoint.get('model_args')
    if (checkpoint.get('model_version') != 19 or checkpoint.get('protocol') != PROTOCOL
            or not isinstance(arguments, dict)
            or arguments.get('raw_prediction_type') != RAW_PREDICTION_TYPE):
        raise ValueError('Expected a v19 HERO single-condition rolling x0 / DiP10 checkpoint; '
                         'old router, epsilon or DDPM50 checkpoints require their original implementation')
    required = dict(diffusion_steps=10, history_frames=30, prediction_frames=60,
                    use_raw_ema=True, raw_ema_decay=.9999, conditioning=CONDITIONING)
    if (any(arguments.get(name) != value for name, value in required.items())
            or arguments.get('use_raw_ema') is not True):
        raise ValueError('v19 checkpoint protocol parameters require shared single-condition memory, '
                         'DiP10, history30, future60 and raw EMA decay 0.9999; use a new RUN_DIR')
    model = JointModel(**arguments)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device), checkpoint


# Historical names retained for v19 callers.
JointModel = DisCoMoT
RawDDPM = ContinuousAutoregressiveDiffusion
