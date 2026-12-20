"""Raw-only motion windows and actual-observation history buffers.

The caller owns RNG isolation. Window sampling must run after the original VQ
loss, inside its raw_randomness context, without changing VQ records or codes.
All frame indices refer to the original motion at its native 30 Hz.
"""
import torch


HISTORY_LENGTH = 30
PREDICTION_LENGTH = 60


def _positive_length(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(name + ' must be a positive integer')


def sample_windows(raw, lengths, history_length=HISTORY_LENGTH,
                   prediction_length=PREDICTION_LENGTH, anchors=None):
    """Draw one window per full-motion row, including short motions.

    An anchor is the final observed frame: history ends at anchor, and future
    starts at anchor + 1. Uniform random anchors include every position with at
    least one real future frame. Explicit anchors consume no random numbers.
    Short history repeats frame zero; future padding is zero and excluded by
    future_mask/frame_lengths. Padded global positions are zero, so a position
    embedding never receives an out-of-range index for a nonexistent frame.
    """
    _positive_length(history_length, 'history_length')
    _positive_length(prediction_length, 'prediction_length')
    if (not torch.is_tensor(raw) or raw.ndim != 3 or raw.shape[-1] != 358
            or not raw.is_floating_point() or not len(raw)):
        raise ValueError('raw must be a nonempty floating tensor [B,T,358]')
    if (not torch.is_tensor(lengths) or lengths.shape != (len(raw),)
            or lengths.dtype != torch.long or lengths.device != raw.device):
        raise ValueError('lengths must be int64 [B] on the raw device')
    if bool(((lengths < 2) | (lengths > raw.shape[1])).any()):
        raise ValueError('Every raw motion needs at least two frames within its padded tensor')
    if anchors is None:
        anchors = (torch.rand(len(raw), device=raw.device) * (lengths - 1)).long()
    else:
        anchors = torch.as_tensor(anchors, device=raw.device)
        if anchors.shape != lengths.shape or anchors.dtype != torch.long:
            raise ValueError('anchors must contain one int64 final-observed-frame index per motion')
        if bool(((anchors < 0) | (anchors >= lengths - 1)).any()):
            raise ValueError('Each anchor must leave at least one real future frame')

    rows = torch.arange(len(raw), device=raw.device)[:, None]
    history_indices = (anchors[:, None] +
                       torch.arange(1 - history_length, 1, device=raw.device)[None]).clamp_min(0)
    history = raw[rows, history_indices]
    positions = anchors[:, None] + 1 + torch.arange(prediction_length, device=raw.device)[None]
    future_mask = positions < lengths[:, None]
    # Gather only real frames; masked padded source values are never read.
    future = raw[rows, torch.minimum(positions, lengths[:, None] - 1)]
    future = future.masked_fill(~future_mask[..., None], 0.)
    return dict(history=history, raw_future=future,
                frame_lengths=(lengths - 1 - anchors).clamp_max(prediction_length),
                anchor=anchors.clone(),
                global_future_positions=positions.masked_fill(~future_mask, 0),
                future_mask=future_mask,
                history_valid_lengths=(anchors + 1).clamp_max(history_length))


def initial_history(current, history_length=HISTORY_LENGTH):
    """Initialize a standing/startup buffer using the actual current observation."""
    _positive_length(history_length, 'history_length')
    if (not torch.is_tensor(current) or current.ndim != 2 or current.shape[-1] != 358
            or not current.is_floating_point() or not len(current)):
        raise ValueError('current must be a nonempty floating tensor [B,358]')
    return current[:, None].repeat(1, history_length, 1)


def append_history(history, current):
    """Append one actual post-step observation, retaining the previous capacity."""
    if (not torch.is_tensor(history) or history.ndim != 3 or history.shape[-1] != 358
            or not history.is_floating_point() or not len(history) or history.shape[1] < 1):
        raise ValueError('history must be a nonempty floating tensor [B,H,358]')
    if (not torch.is_tensor(current) or current.shape != (len(history), 358)
            or current.dtype != history.dtype or current.device != history.device):
        raise ValueError('current must match history batch, State358 shape, dtype and device')
    return torch.cat((history[:, 1:], current[:, None]), dim=1)
