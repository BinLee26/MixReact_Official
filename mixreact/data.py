"""Original records/tokens aligned to the same motion; collate selects one condition."""
from pathlib import Path
import numpy as np
import torch
from vq_data import (TokenDataset, collate as vq_collate, condition_bundle, feature,
                     feature_path, obs_key, MODALITIES, SHAPES)
import common as C


class WholeMotionDataset(TokenDataset):
    def __init__(self, manifest, directory, max_tokens=128):
        super().__init__(manifest, max_tokens)
        self.root = Path(directory)
        self.metadata = C.read_json(self.root/'complete.json')
        if self.metadata['protocol'] != 'v19_original_v4_tokens_aligned_raw_v1':
            raise ValueError('Incompatible full-motion state cache')
        if self.metadata['manifest_sha256'] != C.sha256(manifest):
            raise ValueError('State cache was built for different v4 records')
        self.motions = C.read_json(self.root/'motions.json')
        self.normalization = C.read_json(self.root/'normalization.json')

    def __getitem__(self, index):
        item = super().__getitem__(index)
        key = obs_key(item['record'])
        motion = self.motions[key]
        if C.canonical_path(item['record']['target_tokens_path']) != C.canonical_path(motion['token_path']):
            raise ValueError('Token and state motion identities differ: '+key)
        raw = np.load(self.root/motion['file'], mmap_mode='r', allow_pickle=False)
        frames = min(len(raw), self.max_tokens*4)
        if len(item['target']) != min(motion['tokens'], self.max_tokens):
            raise ValueError('Changed source token length: '+key)
        return dict(item, raw=np.array(raw[:frames], dtype=np.float32, copy=True), motion_key=key)


def collate(items):
    result = vq_collate(items)
    lengths = torch.tensor([len(item['raw']) for item in items], dtype=torch.long)
    raw = torch.zeros(len(items), int(lengths.max()), 358)
    for index, item in enumerate(items):
        raw[index, :lengths[index]] = torch.from_numpy(item['raw'])
    result.update(raw=raw, frame_lengths=lengths, motion_keys=[item['motion_key'] for item in items])
    return result


def move_batch(batch, device):
    from vq_model import move_bundle
    return {key: move_bundle(value, device) if key == 'bundle' else
            value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
