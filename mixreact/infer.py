"""Offline autoregressive State358 generation from an observed 30-frame history.

The CLI has no simulator: later segments extend history with generated states.
Use controller.RollingReferences for actual execution feedback instead.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import common as C
import numpy as np
import torch
from data import condition_bundle
from model import load_model, move_bundle
from rolling import HISTORY_LENGTH


def load_history(path, device):
    """Read physical, unnormalized State358 history in chronological order."""
    value = np.load(path, allow_pickle=False)
    if not isinstance(value, np.ndarray):
        value.close()
        raise ValueError('History must be a .npy array [30,358]')
    if (value.shape != (HISTORY_LENGTH, 358) or not np.issubdtype(value.dtype, np.floating)
            or not np.isfinite(value).all()):
        raise ValueError('History must contain finite floating State358 values with shape [30,358]')
    result = torch.from_numpy(np.array(value, dtype=np.float32, copy=True))[None].to(device)
    if not torch.isfinite(result).all():
        raise ValueError('History values exceed the State358 float32 range')
    return result


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="See docs/data.md for frozen feature formats. Raw prompts and media are not accepted.",
    )
    p.add_argument("--checkpoint", required=True, help="Trusted DisCo-MoT training checkpoint")
    p.add_argument("--raw-weights", choices=("online", "ema"), help="Continuous branch weights (infer.sh: online; direct: checkpoint settings)")
    p.add_argument("--hat", type=Path, help="Optional HAT checkpoint for the first action only")
    p.add_argument("--history", type=Path, required=True,
                   help="Actual unnormalized State358 history .npy [30,358], oldest to current")
    conditions = p.add_mutually_exclusive_group(required=True)
    for mode in ("text", "audio", "video"):
        conditions.add_argument("--"+mode+"-features", type=Path,
                                help=f"Frozen {mode} features (.npy or .npz)")
    p.add_argument("--frames", type=int, required=True, help="Future frames, from 1 to 4095")
    p.add_argument("--output", type=Path, required=True, help="Destination .npz with a JSON provenance sidecar")
    p.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0; use cpu for offline CPU runs)")
    p.add_argument("--seed", type=int, default=10107, help="Sampling seed (default: 10107)")
    p.add_argument("--steps", type=int, default=8, help="Discrete reveal rounds (default: 8); diffusion uses 10 steps")
    p.add_argument("--temperature", type=float, default=1., help="Discrete sampling temperature (default: 1)")
    p.add_argument("--cfg-scale", type=float, default=1., help="Discrete guidance scale (default: 1)")
    p.add_argument("--raw-cfg-scale", type=float, default=7.5, help="Continuous guidance scale (infer.sh: 2.5; direct: 7.5)")
    a = p.parse_args()
    if not 1 <= a.frames <= 4095:
        p.error("future frames must be between 1 and 4095 (plus current frame for the VQ plan)")
    history = load_history(a.history, a.device)
    row = dict(dataset="custom")
    for mode in ("text", "audio", "video"):
        path = getattr(a, mode+"_features")
        if path is not None:
            row[mode+("_features_path" if mode=="video" else "_feature_path")] = str(path.resolve())
    bundle = move_bundle(condition_bundle([row]), a.device)
    torch.manual_seed(a.seed)
    model, payload = load_model(a.checkpoint, a.device)
    if a.raw_weights:
        from evaluation_settings import select_raw_weights
        select_raw_weights(model, a.raw_weights)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        generated = model.generate(torch.tensor([a.frames], device=a.device), bundle,
            history=history, steps=a.steps, temperature=a.temperature, cfg_scale=a.cfg_scale,
            raw_cfg_scale=a.raw_cfg_scale, raw_seed=a.seed+1900003)
        obs = generated['raw_state'][0, :a.frames]
        if not torch.isfinite(obs).all():
            raise FloatingPointError("Nonfinite generated states")
    selected_modality = ("text", "audio", "video")[int(bundle.modality_mask[0].long().argmax())]
    extra = {}
    if a.hat:
        from controller import load_student
        policy = load_student(a.hat, a.device)
        with torch.no_grad():
            action = policy(history[:, -16:], obs[None, :1])[0, 0]
        if not torch.isfinite(action).all():
            raise FloatingPointError('Nonfinite HAT action')
        extra['first_action'] = action.cpu().numpy()
    C.atomic_npz(a.output, **extra, state358=obs.cpu().numpy(), tokens=generated['codes'][0].cpu().numpy(),
        selected_modality=np.asarray(selected_modality), availability=bundle.modality_mask.cpu().numpy())
    C.write_json(a.output.with_suffix(".json"), dict(checkpoint=str(Path(a.checkpoint).resolve()),
        hat_sha256=C.sha256(a.hat) if a.hat else None,
        checkpoint_sha256=C.sha256(a.checkpoint), epoch=payload["epoch"], frames=a.frames, seed=a.seed,
        generator_protocol=payload['protocol'], raw_prediction_type=model.raw_prediction_type,
        conditions=row, selected_modality=selected_modality, steps=a.steps, ddpm_steps=model.diffusion.steps,
        history_frames=model.history_frames, prediction_frames=model.prediction_frames,
        history_path=str(a.history.resolve()), history_sha256=C.sha256(a.history),
        temperature=a.temperature, cfg_scale=a.cfg_scale, raw_cfg_scale=a.raw_cfg_scale,
        raw_ema=model.use_raw_ema, sampling_mode="offline autoregressive; no simulator feedback",
        history_update="supplied observed history for the first segment; generated states for later segments",
        target_index="state358[0] is the next future frame after history[-1]",
        state358="Denormalized generated future reference; not an executed physical trajectory."))
    C.log("Saved " + str(a.output))


if __name__ == "__main__":
    main()
