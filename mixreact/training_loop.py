"""Independent exhaustive VQ/raw epochs with exact DDP sample coverage."""
from datetime import timedelta
from functools import partial
import argparse
from contextlib import nullcontext
import csv
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
import common as C
from configuration import validate
from data import WholeMotionDataset, move_batch
from model import JointModel, load_model, PROTOCOL
from window_data import WindowDataset, WeightedMotions, ExactBatchSampler, motion_collate, window_collate
from train import (rng_state, restore_rng, atomic_torch, make_optimizers,
                   set_learning_rates, gradient_norm, validate_raw_progress)


LOSS_COLUMNS = ['epoch', 'step', 'raw_step', 'raw_optimizer_steps', 'window_offset', 'vq_samples', 'raw_samples',
                'vq_loss', 'raw_loss', 'motion', 'accuracy', 'mask_fraction', 'raw_mse', 'ddpm_t_mean',
                'vq_grad_norm', 'raw_grad_norm', 'seconds']


def format_metrics(values):
    """Print every returned loss/diagnostic, using the same names as loss.csv."""
    keys = [key for key in LOSS_COLUMNS if key in values]
    keys += sorted(set(values) - set(keys))
    return ' '.join('%s=%.6f' % (key, values[key]) for key in keys)


class BranchLoss(nn.Module):
    """Register only the optimized branch in DDP, never its detached teacher/EMA."""
    def __init__(self, owner, branch):
        super().__init__()
        self.network = getattr(owner, branch)
        object.__setattr__(self, 'owner', owner)
        self.branch = branch

    def forward(self, batch, seed=0):
        if self.branch == 'vq':
            loss, diagnostics, _ = self.owner.training_vq_loss(batch)
            # DDP must average over masked tokens, not rank/sample means.
            return loss, dict(diagnostics, loss_weight=self.owner.vq.last_loss_token_count)
        return self.owner.training_raw_loss(batch, {}, raw_seed=seed)


def distributed():
    return dist.is_available() and dist.is_initialized()


def batch_weight(batch, device):
    local=batch['sample_weight'].sum().to(device)
    total=local.clone()
    if distributed():
        dist.all_reduce(total)
    world=dist.get_world_size() if distributed() else 1
    return local, total, local*world/total


def branch_update(model, branch, objective, batch, optimizer, cfg, step, rank, device):
    optimizer.zero_grad(set_to_none=True)
    local,total,scale=batch_weight(batch,device)
    with torch.autocast(device.type,dtype=torch.bfloat16,
                        enabled=branch=='vq' and cfg['amp'] and device.type=='cuda'):
        loss,diagnostics=objective(batch, cfg['seed']+1900003+step*100003+rank)
    metric_local, metric_total = local, total
    if 'loss_weight' in diagnostics:
        metric_local = diagnostics.pop('loss_weight').to(device)*(local > 0)
        metric_total = metric_local.clone()
        if distributed():dist.all_reduce(metric_total)
        world = dist.get_world_size() if distributed() else 1
        scale = metric_local*world/metric_total
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite '+branch+' loss')
    (loss*scale).backward()
    parameters=getattr(model,branch).parameters()
    norm=gradient_norm(parameters)
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite '+branch+' gradient')
    optimizer.step()
    if branch=='raw':
        model.update_raw_ema()
    values=dict(diagnostics,**{branch+'_loss':loss.detach(),branch+'_grad_norm':norm.detach()})
    # All diagnostics have identical keys on every rank, including empty tails.
    keys=sorted(values)
    packed=torch.stack([torch.as_tensor(values[k],device=device).detach().double()*metric_local for k in keys])
    if distributed():
        dist.all_reduce(packed)
    return {k:float(v/metric_total) for k,v in zip(keys,packed)},int(total)


def loader(dataset, collate_fn, cfg, branch, epoch, rank, world):
    sampler=ExactBatchSampler(len(dataset),cfg['batch_size'] if branch=='vq' else cfg['raw_batch_size'],
                              rank,world,cfg['seed']+(0 if branch=='vq' else 900001),epoch)
    if branch == 'raw':
        # Selection happens before forward/raw_randomness. Its own generator
        # prevents the raw data pass from changing the next VQ pass's CPU RNG.
        condition_generator = torch.Generator().manual_seed(cfg['seed']+1900003+epoch*100003+rank)
        collate_fn = partial(collate_fn, condition_generator=condition_generator)
    options=dict(dataset=dataset,batch_sampler=sampler,collate_fn=collate_fn,
                 num_workers=cfg['num_workers'],pin_memory=True,
                 generator=torch.Generator().manual_seed(cfg['seed']+epoch+rank*100003))
    if cfg['num_workers']:
        options.update(multiprocessing_context='spawn',prefetch_factor=2)
    return DataLoader(**options)


def train(run, cfg, rank, world, device):
    motions=WholeMotionDataset(cfg['manifest'],cfg['data_dir'],cfg['max_tokens'])
    vq_data=WeightedMotions(motions)
    raw_data=WindowDataset(motions,cfg['window_stride'],cfg['generator_history'],cfg['prediction_horizon'])
    out=run/'training';out.mkdir(exist_ok=True)
    last=out/'last.pt';start=vq_step=raw_step=0
    payload=None
    if last.exists():
        model,payload=load_model(last,device)
        if payload['fingerprint']!=cfg['fingerprint'] or payload.get('world_size')!=world:
            raise ValueError('DDP resume requires the same experiment and world size')
        optimizers=make_optimizers(model,cfg)
        for optimizer,state in zip(optimizers,payload['optimizers']):
            optimizer.load_state_dict(state)
        start,vq_step,raw_step=payload['epoch'],payload['step'],payload['raw_step']
        validate_raw_progress(model,optimizers[1],raw_step)
    else:
        model=JointModel.from_config(cfg,motions.normalization).to(device)
        optimizers=make_optimizers(model,cfg)
    objectives=[BranchLoss(model,branch) for branch in ('vq','raw')]
    if world>1:
        # A strict single-condition batch can leave other HERO modality
        # encoders unused on a rank. Raw consumes detached shared memory.
        objectives=[DDP(module,device_ids=[device.index],output_device=device.index,
                         broadcast_buffers=False,find_unused_parameters=(i==0),
                         gradient_as_bucket_view=True) for i,module in enumerate(objectives)]
    # Initialization/broadcast agree; stochastic batches differ across ranks.
    if payload is not None:
        restore_rng(payload['rng_by_rank'][rank]);del payload
    else:
        seed=cfg['seed']+rank*100003
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed(seed)
    columns=LOSS_COLUMNS
    log=out/'loss.csv'
    if rank==0:
        with log.open() if log.exists() else nullcontext() as stream:
            previous=list(csv.DictReader(stream)) if stream else []
        with log.open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            writer.writerows(row for row in previous if int(row['epoch'])<=start)
        if start:
            if not any(int(row['epoch'])==start for row in previous):
                raise ValueError('Committed epoch is missing its loss record')
            if start%cfg['save_every']==0 or start%cfg['eval_every']==0 or start==cfg['epochs']:
                snapshot=out/('epoch_%04d.pt'%start)
                if not snapshot.exists():os.link(last,snapshot)
        C.log('HERO single-condition shared memory; DDP GPUs=%s world=%d per-rank VQ=%d raw=%d global VQ=%d raw=%d; '
              'VQ records=%d; raw stride=%d, random offset cycle=%d epochs; resume=%d' %
              (cfg['train_gpus'],world,cfg['batch_size'],cfg['raw_batch_size'],
               world*cfg['batch_size'],world*cfg['raw_batch_size'],len(motions),
               cfg['window_stride'],cfg['window_stride'],start))
        C.log('Loss terms: motion=masked CE (weight=1); raw_mse=clean-state x0 MSE. '
              'vq_loss and raw_loss are the corresponding branch totals.')
        C.log('VQ method_hero: random initialization, FP32 AdamW lr=%g constant, '
              'betas=(0.9,0.999), eps=1e-8, wd=0.01, no clipping; '
              'mask=Bernoulli(0.5), condition dropout=0, global masked-token mean; '
              'raw AdamW lr=%g constant, wd=0, EMA=0.9999' %
              (cfg['learning_rate'],cfg['raw_lr']))
    for epoch in range(start+1,cfg['epochs']+1):
        model.train();set_learning_rates(optimizers,cfg,epoch)
        raw_data.set_epoch(epoch,cfg['seed'])
        totals={};counts={};epoch_raw_steps=0;begin=time.monotonic()
        for index,(branch,dataset,collate_fn) in enumerate((('vq',vq_data,motion_collate),('raw',raw_data,window_collate))):
            data_loader=loader(dataset,collate_fn,cfg,branch,epoch,rank,world)
            sums={};seen=0
            if rank==0:
                C.log('epoch %d/%d %s samples=%d batches=%d offset=%d' %
                      (epoch,cfg['epochs'],branch,len(dataset),len(data_loader),raw_data.offset))
            for iteration,batch in enumerate(data_loader,1):
                batch=move_batch(batch,device)
                values,n=branch_update(model,branch,objectives[index],batch,optimizers[index],cfg,
                                      vq_step if branch=='vq' else raw_step,rank,device)
                if branch=='vq':vq_step+=1
                else:raw_step+=1;epoch_raw_steps+=1
                seen+=n
                for key,value in values.items():sums[key]=sums.get(key,0.)+value*n
                if rank==0 and (iteration==1 or iteration%cfg['log_every']==0
                               or iteration==len(data_loader)
                               or iteration==cfg['max_train_steps']):
                    C.log('epoch %d %s iter %d/%d %s global_batch=%d' %
                          (epoch,branch,iteration,len(data_loader),format_metrics(values),n))
                if cfg['max_train_steps'] and iteration>=cfg['max_train_steps']:break
            if not cfg['max_train_steps'] and seen!=len(dataset):
                raise RuntimeError('Incomplete '+branch+' epoch coverage')
            counts[branch]=seen
            totals.update({key:value/seen for key,value in sums.items()})
        validate_raw_progress(model,optimizers[1],raw_step)
        state=rng_state()
        states=[None]*world
        if world>1:dist.all_gather_object(states,state)
        else:states[0]=state
        if rank==0:
            row=dict(epoch=epoch,step=vq_step,raw_step=raw_step,raw_optimizer_steps=epoch_raw_steps,
                window_offset=raw_data.offset,vq_samples=counts['vq'],raw_samples=counts['raw'],
                seconds=time.monotonic()-begin,**totals)
            with log.open('a') as stream:csv.DictWriter(stream,fieldnames=columns).writerow(row)
            atomic_torch(last,dict(model_version=19,protocol=PROTOCOL,conditioning=cfg['conditioning'],
                raw_prediction_type=model.raw_prediction_type,
                model=model.state_dict(),model_args=model.model_args,optimizers=[o.state_dict() for o in optimizers],
                rng=states[0],rng_by_rank=states,world_size=world,epoch=epoch,step=vq_step,raw_step=raw_step,
                ddpm_steps=cfg['ddpm_steps'],raw_ema_decay=cfg['raw_ema_decay'],raw_ema_updates=int(model.raw_ema_updates),
                raw_training_budget=cfg['raw_training_budget'],window_offset=raw_data.offset,
                fingerprint=cfg['fingerprint'],config=cfg))
            C.write_json(run/'training_status.json',dict(row,epochs=cfg['epochs'],finished=epoch==cfg['epochs'],
                conditioning=cfg['conditioning'],
                train_gpus=cfg['train_gpus'],world_size=world,per_rank_batch_size=cfg['batch_size'],
                global_batch_size=cfg['batch_size']*world))
            if epoch%cfg['save_every']==0 or epoch%cfg['eval_every']==0 or epoch==cfg['epochs']:
                snapshot=out/('epoch_%04d.pt'%epoch)
                if snapshot.exists():raise ValueError('Snapshot exists: '+str(snapshot))
                os.link(last,snapshot)
            C.log('Epoch %d saved in %.1fs; VQ=%d records raw=%d windows offset=%d; epoch_mean %s' %
                  (epoch,row['seconds'],counts['vq'],counts['raw'],raw_data.offset,format_metrics(totals)))
        if world>1:dist.barrier()
    if rank==0:
        C.complete(run/'training_done.json',cfg['fingerprint'],[last,log],epoch=cfg['epochs'],step=vq_step,raw_step=raw_step)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();cfg=C.read_json(args.run/'config.json');validate(cfg)
    world=int(os.environ.get('WORLD_SIZE','1'));rank=int(os.environ.get('RANK','0'))
    local=int(os.environ.get('LOCAL_RANK','0'))
    if world!=len(cfg['train_gpus']):
        raise ValueError('Launch ./train.sh --gpus with one GPU ID per training process')
    torch.set_num_threads(2)
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    if world>1:
        dist.init_process_group('nccl',timeout=timedelta(minutes=10))
    try:
        train(args.run,cfg,rank,world,device)
    finally:
        if distributed():dist.destroy_process_group()
