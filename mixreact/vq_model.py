"""Single-condition HERO masked State358 generator, supervised only by token CE.

The original HERO condition encoder and projection stay inside ``base``. A
context is encoded once, then every VQ layer reads the same masked memory with
one cross-attention. Raw generation may reuse a detached copy of this context.
"""
from __future__ import annotations
from dataclasses import fields
import math
import common as C
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from models.multimodal_obs import (ConditionBundle, ObsTokenTransformer,
    infer_obs_token_config, load_obs_token_state_dict)
from conditioning import sanitize_single_condition


VQ_VERSION = 19


def move_bundle(bundle, device):
    return ConditionBundle(**{f.name: (getattr(bundle, f.name).to(device)
        if torch.is_tensor(getattr(bundle, f.name)) else getattr(bundle, f.name)) for f in fields(bundle)})


def valid_tokens(ids, lengths):
    if lengths.ndim != 1 or len(lengths) != len(ids) or bool((lengths < 1).any()) or bool((lengths > ids.shape[1]).any()):
        raise ValueError("Invalid motion lengths")
    return torch.arange(ids.shape[1], device=ids.device)[None] < lengths[:, None]


def balanced_mean(value, groups):
    return torch.stack([value[groups == g].mean() for g in torch.unique(groups)]).mean()


class DiscreteMaskedModeling(nn.Module):
    VERSION = VQ_VERSION

    def __init__(self, base_config, cond_drop_prob=0., _base=None):
        super().__init__()
        if any(base_config.get(k, False) for k in ("use_intent", "use_mfs", "use_video_global")):
            raise ValueError("Single-condition HERO requires the plain multimodal backbone")
        if not math.isfinite(cond_drop_prob) or not 0 <= cond_drop_prob < 1:
            raise ValueError("Invalid condition dropout probability")
        self.model_args = dict(base_config=dict(base_config), cond_drop_prob=cond_drop_prob)
        self.base = _base if _base is not None else ObsTokenTransformer(**base_config)
        # Keep the complete HERO checkpoint structure. Continuous features take
        # precedence, so these legacy vocabulary parameters are never optimized.
        for name in ('text_embedding', 'audio_embedding', 'audio_level_embedding'):
            getattr(self.base.condition, name).requires_grad_(False)
        self.cond_drop_prob = cond_drop_prob
        self.gradient_checkpointing = True
        # Compatibility metadata only: this is one-hot input selection, not a
        # learned router or confidence estimate.
        self.last_routing = None

    @classmethod
    def from_base(cls, path, pretrained=True, **kwargs):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        config = infer_obs_token_config(payload)
        base = ObsTokenTransformer(**config)
        if pretrained:
            missing, unexpected = load_obs_token_state_dict(base, payload["model"], strict=True)
            if missing or unexpected:
                raise ValueError("Initial HERO backbone mismatch")
        return cls(config, _base=base, **kwargs)

    def parameter_groups(self, learning_rate):
        return [dict(params=[p for p in self.base.parameters() if p.requires_grad], lr=learning_rate)]

    @staticmethod
    def _block(block, x, memory, padding, valid):
        q = block.self_norm(x)
        x = x + block.self_attn(q, q, q, key_padding_mask=~valid, need_weights=False)[0]
        q = block.cross_norm(x)
        x = x + block.cross_attn(q, memory.to(q.dtype), memory.to(q.dtype),
            key_padding_mask=padding, need_weights=False)[0]
        return x + block.ff(block.ff_norm(x))

    def multimodal_conditioning_adapter(self, bundle, drop=None):
        """MCA: encode one selected modality; explicit drops produce null memory.

        Absent/unselected tokens are sanitized before the original projections.
        Dropped rows retain their original valid-key mask and receive zero
        pre-projection features, hence the learned memory_projection bias. This
        is the same safe null construction used by the HERO baseline.
        """
        bundle, active = sanitize_single_condition(bundle)
        selected = active.clone()
        parts = self.base.condition.encode_parts(bundle)
        memory, padding = self.base.condition.memory_from_parts(parts)
        if drop is not None:
            if (not torch.is_tensor(drop) or drop.dtype != torch.bool
                    or drop.shape != (len(active),) or drop.device != active.device):
                raise ValueError("Condition drop must be bool [B] on the condition device")
            memory = self.base._null_out_condition(memory, drop)
            active = active & ~drop[:, None]
        memory = self.base.memory_projection(self.base.condition.dropout(memory))
        # Invalid keys never contribute, and clearing them makes the shared
        # context independent of any unused feature values or projection bias.
        memory = memory.masked_fill(padding[..., None], 0.)
        return dict(memory=memory, padding=padding, active=active, selected=selected)

    context = multimodal_conditioning_adapter

    def forward(self, ids, lengths, context):
        valid = valid_tokens(ids, lengths)
        memory, padding = context['memory'], context['padding']
        if (memory.ndim != 3 or len(memory) != len(ids)
                or padding.shape != memory.shape[:2] or padding.dtype != torch.bool
                or bool(padding.all(-1).any())):
            raise ValueError("Invalid HERO condition memory or key padding mask")
        x = self.base._token_input(ids.masked_fill(~valid, self.base.pad_id))
        for block in self.base.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(self._block, block, x, memory, padding, valid, use_reentrant=False)
            else:
                x = self._block(block, x, memory, padding, valid)
        self.last_routing = context['active'].detach().float()
        return self.base.output(self.base.final_norm(x)).masked_fill(~valid[..., None], 0.)

    def loss(self, clean, lengths, bundle, eligible=None, dataset=None):
        """HERO Bernoulli(.5) token masking and mean CE over all masked tokens.

        ``eligible`` is an obsolete donor-matrix argument retained for callers;
        it has no effect because the model has no corruption or auxiliary loss.
        """
        valid = valid_tokens(clean, lengths)
        if bool(((clean[valid] < 0) | (clean[valid] >= self.base.codebook_size)).any()):
            raise ValueError("Invalid motion targets")
        # Validate the public selection even when this row will be dropped.
        bundle, _ = sanitize_single_condition(bundle)
        masked = (torch.rand_like(clean.float()) < .5) & valid
        # Match HERO's fallback without a per-row CUDA synchronization.
        empty = ~masked.any(dim=1)
        masked[empty, 0] = True
        drop = (torch.rand(len(clean), device=clean.device) < self.cond_drop_prob
                if self.cond_drop_prob else None)
        context = self.context(bundle, drop)
        noisy = clean.masked_fill(masked, self.base.mask_id).masked_fill(~valid, self.base.pad_id)
        logits = self(noisy, lengths, context)
        motion = F.cross_entropy(logits.float()[masked], clean[masked])
        self.last_loss_token_count = masked.sum().detach()
        return motion, dict(motion=motion.detach(),
            accuracy=(logits.argmax(-1)[masked] == clean[masked]).float().mean().detach(),
            mask_fraction=masked.sum().float()/valid.sum())

    @torch.no_grad()
    def generate(self, lengths, bundle, steps=8, temperature=1., cfg_scale=1.):
        if self.training:
            raise ValueError("Call eval() before sampling")
        if steps < 1 or not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(cfg_scale) or cfg_scale < 0:
            raise ValueError("Invalid sampling parameters")
        if cfg_scale != 1. and self.cond_drop_prob == 0:
            raise ValueError("CFG requires unconditional training")
        if lengths.ndim != 1 or not len(lengths) or bool((lengths < 1).any()) or int(lengths.max()) > 1024:
            raise ValueError("Invalid generation lengths")
        ids = torch.full((len(lengths), int(lengths.max())), self.base.mask_id, device=lengths.device, dtype=torch.long)
        valid = valid_tokens(ids, lengths)
        ids.masked_fill_(~valid, self.base.pad_id)
        context = self.context(bundle)
        null = self.context(bundle, torch.ones_like(lengths, dtype=torch.bool)) if cfg_scale != 1 else None
        # Original random reveal sampler: committed codes are never remasked.
        for step in range(steps):
            logits = self(ids, lengths, context).float()
            if null is not None:
                unconditional = self(ids, lengths, null).float()
                logits = unconditional + cfg_scale*(logits-unconditional)
            probability = (logits/temperature).softmax(-1)
            sampled = torch.multinomial(probability.reshape(-1, self.base.codebook_size), 1).reshape_as(ids)
            for row in range(len(ids)):
                pending = torch.where(ids[row].eq(self.base.mask_id) & valid[row])[0]
                count = math.ceil(len(pending)/(steps-step))
                chosen = pending[torch.randperm(len(pending), device=ids.device)[:count]]
                ids[row, chosen] = sampled[row, chosen]
        if bool((ids[valid] >= self.base.codebook_size).any()):
            raise RuntimeError("Sampling did not finish")
        self.last_routing = context['active'].detach().float()
        return ids


# Source compatibility for import sites while callers migrate. Old MACR keyword
# arguments are rejected by HEROModel.__init__, never silently ignored.
HEROModel = MACRModel = DiscreteMaskedModeling


def load_model(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("model_version") != VQ_VERSION:
        raise ValueError("Expected a single-condition HERO VQ checkpoint, not a legacy MACR checkpoint")
    model = HEROModel(**payload["model_args"])
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device), payload
