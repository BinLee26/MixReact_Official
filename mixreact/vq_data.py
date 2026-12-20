"""Frozen-feature inputs with HERO's per-sample single-condition selection."""
from __future__ import annotations
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
import common as C
from models.multimodal_obs import ConditionBundle

MODALITIES = ("text", "audio", "video")
SHAPES = ((77, 768), (1, 1024), (16, 512))


@lru_cache(maxsize=1024)
def feature(path):
    value = np.load(C.canonical_path(path), allow_pickle=False)
    if isinstance(value, np.lib.npyio.NpzFile):
        with value:
            f = value["features"].astype(np.float32)
            mask = value["mask"].astype(bool) if "mask" in value else None
    else:
        f, mask = np.asarray(value, np.float32), None
    if f.ndim == 1:
        f = f[None]
    if f.ndim != 2 or not np.isfinite(f).all():
        raise ValueError("Invalid features: " + str(path))
    mask = np.ones(len(f), bool) if mask is None else mask
    if mask.shape != (len(f),) or not mask.any():
        raise ValueError("Invalid feature mask: " + str(path))
    return f, mask


def feature_path(row, mode):
    return (row.get(mode + ("_features_path" if mode == "video" else "_feature_path"))
            or row.get("feature_paths", {}).get(mode))


def obs_key(row):
    return row["dataset"] + "/" + str(row["motion_id"])


def condition_bundle(rows, modes=None, training=False, generator=None):
    """Select one condition once, before either model branch consumes the batch.

    React training uniformly chooses an available text/audio modality. Evaluation
    accepts an explicit single mode, otherwise text has priority. ViMo uses video;
    custom inputs must provide exactly one feature file. Inactive files are never
    read or copied into the returned bundle. An optional CPU generator isolates
    raw-window condition draws from the VQ training random stream.
    """
    b = len(rows)
    if not b:
        raise ValueError("Every batch needs at least one condition record")
    if modes is not None and (isinstance(modes, str) or len(modes) != b):
        raise ValueError("One mode per row is required")
    values = [np.zeros((b, *s), np.float32) for s in SHAPES]
    masks = [np.zeros((b, s[0]), bool) for s in SHAPES]
    active = np.zeros((b, 3), bool)
    for i, row in enumerate(rows):
        dataset = row.get("dataset", row.get("branch", "custom"))
        if dataset == "vimo":
            choices = ["video"] if feature_path(row, "video") else []
        elif dataset == "reactmotion":
            choices = [name for name in ("text", "audio") if feature_path(row, name)]
        else:
            choices = [name for name in MODALITIES if feature_path(row, name)]
            if len(choices) != 1:
                raise ValueError("Custom input requires exactly one condition feature file")
        if not choices:
            raise ValueError("Every record needs at least one actual condition")
        requested = modes[i] if modes is not None else (None if training else row.get("eval_modality"))
        if requested is not None:
            if requested not in MODALITIES:
                raise ValueError("Only one condition mode is supported: text, audio or video")
            if requested not in choices:
                raise ValueError("Requested unavailable or incompatible modality: " + requested)
            selected = requested
        elif training and len(choices) > 1:
            selected = choices[int(torch.randint(len(choices), (), generator=generator).item())]
        else:
            selected = choices[0]
        m = MODALITIES.index(selected)
        f, mask = feature(feature_path(row, selected))
        if f.shape != SHAPES[m]:
            raise ValueError("Unexpected %s feature shape %s" % (selected, f.shape))
        values[m][i], masks[m][i], active[i, m] = f, mask, True
    cv = torch.from_numpy
    return ConditionBundle(
        text_ids=torch.zeros(b, 77, dtype=torch.long), text_mask=cv(masks[0]),
        audio_ids=torch.full((b, 1), -1, dtype=torch.long),
        audio_levels=torch.zeros(b, 1, dtype=torch.long), video_memory=cv(values[2]),
        branch=torch.from_numpy(active[:, 2].astype(np.int64)),
        text_features=cv(values[0]), text_feature_mask=cv(masks[0]),
        audio_features=cv(values[1]), audio_feature_mask=cv(masks[1]),
        video_feature_mask=cv(masks[2]), modality_mask=cv(active))


class TokenDataset(Dataset):
    def __init__(self, manifest, max_tokens=128):
        self.rows = [json.loads(s) for s in Path(manifest).read_text().splitlines() if s.strip()]
        if not self.rows or any(r["split"] != "train" for r in self.rows):
            raise ValueError("Training manifest must contain train rows only")
        self.max_tokens = max_tokens

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        ids = np.asarray(np.load(C.canonical_path(row["target_tokens_path"]), allow_pickle=False))
        if ids.ndim != 1 or len(ids) == 0 or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= 512:
            raise ValueError("Invalid State358 token sequence")
        return dict(record=row, target=ids[:self.max_tokens].astype(np.int64))


def collate(items):
    rows = [x["record"] for x in items]
    lengths = torch.tensor([len(x["target"]) for x in items])
    target = torch.full((len(items), int(lengths.max())), 513, dtype=torch.long)
    for i, item in enumerate(items):
        target[i, :lengths[i]] = torch.from_numpy(item["target"])
    return dict(target=target, lengths=lengths, bundle=condition_bundle(rows, training=True),
                dataset=torch.tensor([int(r["dataset"] == "vimo") for r in rows]))
