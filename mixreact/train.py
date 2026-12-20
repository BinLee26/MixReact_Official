"""Shared optimizer/checkpoint helpers and the exhaustive DDP training entrypoint."""
import argparse
import csv
from dataclasses import fields, is_dataclass, replace
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
import common as C
from data import WholeMotionDataset, collate, move_batch
from model import JointModel, load_model, PROTOCOL
from configuration import validate


def rng_state():
    name, keys, position, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name,keys.tolist(),position,has_gauss,cached), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    name, keys, position, has_gauss, cached = state['numpy']
    random.setstate(state['python']); np.random.set_state((name,np.asarray(keys,dtype=np.uint32),position,has_gauss,cached)); torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def atomic_torch(path, value):
    temporary = path.with_name(path.name+'.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def make_optimizers(model, cfg):
    vq = torch.optim.AdamW([p for p in model.vq.parameters() if p.requires_grad],
                          lr=cfg['learning_rate'], weight_decay=.01, betas=(.9, .999), eps=1e-8)
    raw = torch.optim.AdamW(model.raw.parameters(), lr=cfg['raw_lr'], weight_decay=0., betas=(.9, .999))
    return vq, raw


def set_learning_rates(optimizers, cfg, epoch):
    for group in optimizers[0].param_groups:
        group['lr'] = cfg['learning_rate']
    for group in optimizers[1].param_groups:
        group['lr'] = cfg['raw_lr']


def slice_context(value, start, end):
    """Slice the batch axis of VQ context without retaining its autograd graph."""
    if isinstance(value, torch.Tensor):
        return value.detach()[start:end] if value.ndim else value.detach()
    if isinstance(value, dict):
        return {key: slice_context(item, start, end) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(slice_context(item, start, end) for item in value)
    if isinstance(value, list):
        return [slice_context(item, start, end) for item in value]
    return value


def slice_bundle(bundle, start, end):
    """Preserve ConditionBundle fields while selecting one raw optimizer batch."""
    return replace(bundle, **{field.name: getattr(bundle, field.name)[start:end]
                              for field in fields(bundle)
                              if torch.is_tensor(getattr(bundle, field.name))})


def gradient_norm(parameters):
    """Measure gradient magnitude without clipping either branch."""
    squares = [p.grad.detach().float().square().sum() for p in parameters if p.grad is not None]
    return torch.stack(squares).sum().sqrt() if squares else torch.tensor(0.)


def validate_raw_progress(model, optimizer, raw_step):
    """EMA and Adam must resume at the same completed raw optimizer update."""
    if not isinstance(raw_step, int) or isinstance(raw_step, bool) or raw_step < 0:
        raise ValueError('Checkpoint raw_step must be a nonnegative integer')
    counts = {int(state['step']) for state in optimizer.state.values() if 'step' in state}
    if int(model.raw_ema_updates) != raw_step or (counts != {raw_step} if raw_step else bool(counts)):
        raise ValueError('Checkpoint raw optimizer, EMA and raw_step disagree')


def update(model, batch, optimizers, cfg, step, device):
    vq_opt, raw_opt = optimizers
    vq_opt.zero_grad(set_to_none=True); raw_opt.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg['amp'] and device.type=='cuda'):
        vq_loss, diagnostics, context = model.training_vq_loss(batch)
    if not torch.isfinite(vq_loss):
        raise FloatingPointError('Nonfinite VQ loss')
    vq_loss.backward()
    vq_norm = gradient_norm(model.vq.parameters())
    if not torch.isfinite(vq_norm):
        raise FloatingPointError('Nonfinite VQ gradients')
    size = len(batch['target'])
    raw_size = cfg.get('raw_batch_size', 1024)
    first_raw_step = int(getattr(model, 'raw_ema_updates', step))
    raw_totals, raw_steps = {}, 0
    for start in range(0, size, raw_size):
        end = min(start + raw_size, size)
        raw_batch = {key: batch[key][start:end] for key in ('target', 'lengths', 'raw', 'frame_lengths')}
        if is_dataclass(batch.get('bundle')):
            raw_batch['bundle'] = slice_bundle(batch['bundle'], start, end)
        raw_context = slice_context(context, start, end)
        raw_opt.zero_grad(set_to_none=True)
        # Native DiP uses FP32. Preserve the separate HERO VQ autocast path.
        with torch.autocast(device.type, enabled=False):
            raw_loss, raw_diagnostics = model.training_raw_loss(raw_batch, raw_context,
                raw_seed=cfg['seed']+1900003+first_raw_step+raw_steps)
        if not torch.isfinite(raw_loss):
            raise FloatingPointError('Nonfinite raw loss')
        raw_loss.backward()
        raw_norm = gradient_norm(model.raw.parameters())
        if not torch.isfinite(raw_norm):
            raise FloatingPointError('Nonfinite raw gradients')
        raw_opt.step()
        model.update_raw_ema()
        raw_steps += 1
        for key, value in dict(raw_diagnostics, raw_loss=raw_loss.detach(), raw_grad_norm=raw_norm).items():
            raw_totals[key] = raw_totals.get(key, 0.) + float(value) * (end-start)
    # All raw caches above observe the same pre-update VQ weights. Raw work runs
    # inside the model's isolated RNG scope and cannot change the VQ RNG stream.
    vq_opt.step()
    return dict(vq_loss=float(vq_loss.detach()), vq_grad_norm=float(vq_norm),
                raw_optimizer_steps=raw_steps, **{k:v/size for k,v in raw_totals.items()},
                **{k:float(v) for k,v in diagnostics.items()})


def main():
    from training_loop import main as distributed_main
    distributed_main()


if __name__ == '__main__':
    main()
