"""Prepare aligned training records and train MixReact DisCo-MoT without a simulator."""
import argparse
import json
from pathlib import Path
import random
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

import common as C
from configuration import defaults, validate
from training_loop import train
from vq_data import TokenDataset, condition_bundle, feature_path, obs_key


def prepare(manifest, directory, tokenizer=None, destination=None):
    destination = destination or directory
    records = TokenDataset(manifest).rows
    motions, inputs = {}, {}
    sums, squares = np.zeros(358), np.zeros(358)
    count = 0

    def resolve(name):
        path = (manifest.parent / name).resolve(strict=True)
        if str(path) not in inputs:
            inputs[str(path)] = C.sha256(path)
        return str(path)

    directory.mkdir(parents=True, exist_ok=True)
    adapter = None
    if tokenizer:
        from models.multimodal_obs import State358VQVAEAdapter
        adapter = State358VQVAEAdapter.from_checkpoint(resolve(tokenizer.resolve()), str(C.ROOT/'vendor/state_vqvae.py'))
        for name in ('mean.npy', 'std.npy'):
            resolve(tokenizer.resolve().with_name(name))
        if adapter.codebook_size != 512 or not torch.isfinite(adapter.mean).all() or not (
                torch.isfinite(adapter.std) & (adapter.std > 0)).all():
            raise ValueError('Expected a 512-code tokenizer with valid normalization')
    for row in records:
        key = obs_key(row)
        modes = {'reactmotion': ('text', 'audio'), 'vimo': ('video',)}.get(row['dataset'])
        if not modes:
            raise ValueError('Unknown training dataset: ' + key)
        for mode in modes:
            field = 'video_features_path' if mode == 'video' else mode + '_feature_path'
            if not feature_path(row, mode):
                raise ValueError(f'{key}: missing {field}')
            row[field] = resolve(feature_path(row, mode))
            condition_bundle([row], [mode])
        state_path = resolve(row['state_path'])
        token_path = resolve(row['target_tokens_path']) if 'target_tokens_path' in row else None
        if key in motions:
            cached = motions[key]
            if (state_path, token_path) != (cached['file'], cached['source_tokens']):
                raise ValueError('Inconsistent motion identity: ' + key)
            row['target_tokens_path'] = cached['token_path']
            continue
        states = np.load(state_path, allow_pickle=False)
        if (states.ndim != 2 or states.shape[1] != 358 or len(states) < 4 or states.dtype.kind != 'f'
                or not np.isfinite(states.astype(np.float32)).all()):
            raise ValueError(f'{key}: expected finite floating State358 [T,358], T >= 4')
        target = token_path
        if token_path:
            tokens = np.load(token_path, allow_pickle=False)
        elif adapter:
            x = torch.from_numpy(states.astype(np.float32))
            tokens = adapter.encode_normalized(((x - adapter.mean) / adapter.std)[None])[0].numpy()
        else:
            raise ValueError(f'{key}: supply target_tokens_path or --tokenizer')
        if (tokens.shape != (len(states)//4,) or tokens.dtype.kind not in 'iu'
                or tokens.min() < 0 or tokens.max() >= 512):
            raise ValueError(f'{key}: expected floor(T/4) token IDs in [0,511]')
        if not token_path:
            name = f'{len(motions):06d}.npy'
            target = str(destination / name)
            np.save(directory/name, tokens)
            inputs[target] = C.sha256(directory/name)
        row['target_tokens_path'] = target
        motions[key] = dict(file=state_path, frames=len(states), tokens=len(tokens),
                            source_tokens=token_path, token_path=row['target_tokens_path'])
        x = states.astype(np.float64)
        sums += x.sum(0)
        squares += (x*x).sum(0)
        count += len(x)
    if max(m['frames'] for m in motions.values()) < 31:
        raise ValueError('At least one motion must have 31 frames for every stride-30 offset')
    mean = sums / count
    std = np.sqrt(np.maximum(squares/count - mean**2, 0)).clip(1e-4)
    C.write_json(directory/'normalization.json', dict(state_mean=mean.tolist(), state_std=std.tolist(), frames=count))
    C.write_json(directory/'motions.json', motions)
    path = directory/'train.jsonl'
    path.write_text(''.join(json.dumps(row, sort_keys=True)+'\n' for row in records))
    C.write_json(directory/'complete.json', dict(protocol='v19_original_v4_tokens_aligned_raw_v1',
                                                manifest_sha256=C.sha256(path)))
    return path, C.signature(inputs)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Example: ./train.sh --gpus 0,1,2 --batch-size 1024 --epochs 150",
    )
    parser.add_argument('--manifest', type=Path, default=Path('data/train.jsonl'), help="Training JSONL with paths relative to the manifest")
    parser.add_argument('--run', type=Path, default=Path('runs/mixreact'), help="Output directory; reuse unchanged settings to resume")
    parser.add_argument('--tokenizer', type=Path, help='Frozen State358 VQ-VAE for records without token IDs')
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument('--gpus', help='Comma-separated physical GPU IDs for NCCL training')
    devices.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu', help="Single device, e.g. cpu or cuda:0")
    parser.add_argument('--epochs', type=int, default=150, help="Total number of training epochs")
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size per device for each branch')
    parser.add_argument('--tiny', action='store_true', help='Small smoke-test architecture, not paper weights')
    args = parser.parse_args()
    if args.gpus:
        if not all(v.isdecimal() for v in args.gpus.split(',')):
            parser.error('Expected --gpus 0,1,2')
        gpus = [int(v) for v in args.gpus.split(',')]
        device = torch.device('cuda', 0)
    else:
        device = torch.device(args.device)
        gpus = [device.index or 0]
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            parser.error('CUDA unavailable; use --device cpu')
        if not args.gpus:
            torch.cuda.set_device(device.index or 0)
    elif device.type != 'cpu':
        parser.error('Use cpu or cuda:N')
    torch.set_num_threads(2)
    run = args.run.resolve()
    cfg = defaults()
    base = dict(codebook_size=512, code_dim=512, latent_dim=384, layers=6, heads=6, cond_dim=512, dropout=.2)
    if args.tiny:
        base.update(code_dim=32, latent_dim=32, layers=2, heads=4, cond_dim=32, text_vocab_size=10, audio_vocab_size=10)
    cfg.update(base_config=base, epochs=args.epochs, batch_size=args.batch_size, raw_batch_size=args.batch_size,
               gpu=gpus[0], train_gpus=gpus, raw_cfg_scale=2.5,
               model='DisCo-MoT', data_dir=str(run/'inputs'), device=str(device))
    validate(cfg)
    if cfg['max_tokens'] < 8 or cfg['window_stride'] != 30:
        parser.error('Require MAX_TOKENS >= 8 and WINDOW_STRIDE=30')
    config = run/'config.json'
    if run.exists() and any(run.iterdir()) and not config.is_file():
        parser.error('Use a new run directory or a matching MixReact run')
    run.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run) as tmp:
        stage = Path(tmp)/'inputs'
        manifest, digest = prepare(args.manifest.resolve(), stage, args.tokenizer, run/'inputs')
        cfg.update(manifest=str(run/'inputs/train.jsonl'), inputs_sha256=digest, manifest_sha256=C.sha256(manifest))
        saved = C.read_json(config) if config.exists() else None
        if saved is not None:
            # Older portable runs fingerprinted unused external asset settings.
            for key in ('initial', 'vq', 'student', 'evaluator', 'eval_gpu', 'num_envs',
                        'infer_batch_size', 'seeds', 'visualizations', 'eval_limit', 'eval_max_frames',
                        'diagnostic_limit', 'initialization', 'target_offset', 'sample_selection'):
                if key in saved:
                    cfg[key] = saved[key]
        cfg['fingerprint'] = C.signature(cfg)
        if saved is not None:
            if saved != cfg or any(C.sha256(p) != C.sha256(run/'inputs'/p.name) for p in stage.iterdir()):
                parser.error('Inputs or configuration changed; use a new --run')
        else:
            stage.rename(run/'inputs')
            C.write_json(config, cfg)
    if args.gpus:
        subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                        '--nproc-per-node', str(len(gpus)), str(C.ROOT/'train.py'), '--run', str(run)],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus), check=True)
        return
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    train(run, cfg, 0, 1, device)


if __name__ == '__main__':
    main()
