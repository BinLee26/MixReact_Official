"""Epoch-offset, fixed-stride raw windows; independent of the v4 VQ dataset."""
import bisect
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from data import condition_bundle, obs_key


def epoch_offset(seed, epoch, stride=30):
    """Shuffle all residues once per stride epochs; resume/ranks agree exactly."""
    if stride < 1 or epoch < 1:
        raise ValueError('stride and epoch must be positive')
    cycle, slot = divmod(epoch-1, stride)
    generator = torch.Generator().manual_seed(seed + 730003 + cycle)
    return int(torch.randperm(stride, generator=generator)[slot])


class WindowDataset(Dataset):
    def __init__(self, motions, stride=30, history=30, future=60):
        self.motions = motions
        self.stride, self.history, self.future = stride, history, future
        if min(stride, history, future) < 1:
            raise ValueError('Invalid window dimensions')
        self.motion_lengths = np.array([min(motions.motions[obs_key(row)]['frames'],
                                           motions.max_tokens*4) for row in motions.rows])
        self.set_epoch(1, 0)

    def set_epoch(self, epoch, seed):
        self.offset = epoch_offset(seed, epoch, self.stride)
        counts = np.maximum((self.motion_lengths-2-self.offset)//self.stride+1, 0)
        self.ends = counts.cumsum().tolist()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def identity(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = bisect.bisect_right(self.ends, index)
        start = self.ends[row-1] if row else 0
        return row, self.offset + (index-start)*self.stride

    def __getitem__(self, index):
        weight = float(index >= 0)
        row, anchor = self.identity(max(index, 0))
        item = self.motions[row]
        raw = item.pop('raw')
        history_indices = np.maximum(np.arange(anchor-self.history+1, anchor+1), 0)
        count = min(self.future, len(raw)-anchor-1)
        return dict(item, history=raw[history_indices].copy(),
                    raw=raw[anchor+1:anchor+1+count].copy(),
                    global_future_positions=np.arange(anchor+1,anchor+1+count,dtype=np.int64),
                    window_anchor=anchor, window_id=max(index,0), sample_weight=weight)


class WeightedMotions(Dataset):
    """Only a rank with an empty final batch receives a zero-weight sentinel."""
    def __init__(self, motions):
        self.motions = motions

    def __len__(self):
        return len(self.motions)

    def __getitem__(self, index):
        return dict(self.motions[max(index, 0)], sample_weight=float(index >= 0))


def window_collate(items, condition_generator=None):
    """Select one semantic condition shared by the VQ teacher and raw predictor."""
    n = len(items)
    lengths = torch.tensor([len(x['target']) for x in items], dtype=torch.long)
    target = torch.full((n,int(lengths.max())),513,dtype=torch.long)
    frames = torch.tensor([len(x['raw']) for x in items],dtype=torch.long)
    raw = torch.zeros(n,int(frames.max()),358)
    positions = torch.zeros(n,int(frames.max()),dtype=torch.long)
    for i, item in enumerate(items):
        target[i,:lengths[i]] = torch.from_numpy(item['target'])
        raw[i,:frames[i]] = torch.from_numpy(item['raw'])
        positions[i,:frames[i]] = torch.from_numpy(item['global_future_positions'])
    return dict(target=target,lengths=lengths,raw=raw,frame_lengths=frames,
                history=torch.from_numpy(np.stack([x['history'] for x in items])),
                global_future_positions=positions,
                window_anchor=torch.tensor([x['window_anchor'] for x in items]),
                window_id=torch.tensor([x['window_id'] for x in items]),
                sample_weight=torch.tensor([x['sample_weight'] for x in items]),
                bundle=condition_bundle([x['record'] for x in items], training=True, generator=condition_generator),
                motion_keys=[x['motion_key'] for x in items])


def motion_collate(items):
    from data import collate
    result = collate(items)
    result['sample_weight'] = torch.tensor([x['sample_weight'] for x in items])
    return result


class ExactBatchSampler(Sampler):
    """Shuffle globally, shard each batch; no dropped or repeated real samples."""
    def __init__(self, size, batch_size, rank=0, world_size=1, seed=0, epoch=1):
        if min(size,batch_size,world_size) < 1 or not 0 <= rank < world_size:
            raise ValueError('Invalid distributed batch sampler')
        self.size,self.batch_size,self.rank,self.world_size=size,batch_size,rank,world_size
        self.seed,self.epoch=seed,epoch

    def __len__(self):
        return (self.size+self.batch_size*self.world_size-1)//(self.batch_size*self.world_size)

    def __iter__(self):
        indices=torch.randperm(self.size,generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist()
        block=self.batch_size*self.world_size
        for start in range(0,self.size,block):
            batch=indices[start:start+block][self.rank::self.world_size]
            yield batch if batch else [-1]
