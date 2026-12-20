"""Validate and sanitize the single shared condition consumed by HERO."""
from __future__ import annotations
from dataclasses import replace
import torch


MODALITIES = (("text_features", "text_feature_mask", 768),
              ("audio_features", "audio_feature_mask", 1024),
              ("video_memory", "video_feature_mask", 512))


def sanitize_single_condition(bundle):
    """Validate one selected modality and clear inactive features before encoding.

    Selection is explicit in ``modality_mask``. Features for other modalities
    may exist in the same record, but neither their values nor masked NaNs may
    reach a projection. Unconditional examples are created *after* this check
    by HERO.context(drop=...), never by supplying an empty public condition.
    """
    active = bundle.modality_mask
    if (not torch.is_tensor(active) or active.dtype != torch.bool
            or active.ndim != 2 or active.shape[1] != 3 or not len(active)):
        raise ValueError("modality_mask must be a nonempty bool tensor [B,3]")
    if not bool(active.sum(-1).eq(1).all()):
        raise ValueError("Each sample must select exactly one condition modality")
    branch = bundle.branch
    if (not torch.is_tensor(branch) or branch.dtype != torch.long
            or branch.shape != (len(active),) or branch.device != active.device
            or not bool(((branch == 0) | (branch == 1)).all())):
        raise ValueError("branch must be int64 [B]: ReactMotion=0, video=1")
    if not torch.equal(branch.eq(1), active[:, 2]):
        raise ValueError("Selected condition modality disagrees with the dataset branch")
    values = {}
    for index, (feature_name, mask_name, width) in enumerate(MODALITIES):
        feature, mask = getattr(bundle, feature_name), getattr(bundle, mask_name)
        if feature is None:
            if bool(active[:, index].any()):
                raise ValueError("Selected modality requires continuous " + feature_name)
            feature = torch.zeros(len(active), 1, width, device=active.device)
            mask = torch.zeros(len(active), 1, dtype=torch.bool, device=active.device)
        if (not torch.is_tensor(feature) or not feature.is_floating_point()
                or feature.ndim != 3 or feature.shape[0] != len(active)
                or feature.shape[1] < 1 or feature.shape[2] != width
                or feature.device != active.device):
            raise ValueError(feature_name + " must be floating [B,L,%d] on the condition device" % width)
        if (not torch.is_tensor(mask) or mask.dtype != torch.bool
                or mask.shape != feature.shape[:2] or mask.device != active.device):
            raise ValueError(mask_name + " must be bool [B,L] on the condition device")
        selected_valid = mask & active[:, index:index+1]
        if bool((active[:, index] & ~selected_valid.any(-1)).any()):
            raise ValueError("Selected modality has no valid condition tokens")
        sanitized = feature.masked_fill(~selected_valid[..., None], 0.)
        if not bool(torch.isfinite(sanitized).all()):
            raise ValueError("Nonfinite active condition features")
        values[feature_name], values[mask_name] = sanitized, selected_valid
    # The continuous feature path does not use legacy token IDs. Supply harmless
    # correctly sized placeholders so only the public continuous contract matters.
    text_shape = values['text_features'].shape[:2]
    audio_shape = values['audio_features'].shape[:2]
    values.update(text_ids=torch.zeros(text_shape, dtype=torch.long, device=active.device),
                  text_mask=values['text_feature_mask'],
                  audio_ids=torch.full(audio_shape, -1, dtype=torch.long, device=active.device),
                  audio_levels=torch.zeros(audio_shape, dtype=torch.long, device=active.device))
    return replace(bundle, **values), active.clone()


def validate_single_condition(bundle):
    """Return the validated one-hot modality selection [B,3]."""
    return sanitize_single_condition(bundle)[1]
