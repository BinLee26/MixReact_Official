#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class ResBlock1D(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation),
            nn.ReLU(),
            nn.Conv1d(width, width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class Encoder(nn.Module):
    def __init__(self, input_dim: int, emb_dim: int, down_t: int, stride_t: int, width: int, depth: int):
        super().__init__()
        blocks: list[nn.Module] = [nn.Conv1d(input_dim, width, 3, padding=1), nn.ReLU()]
        filt, pad = stride_t * 2, stride_t // 2
        for _ in range(down_t):
            blocks.append(nn.Conv1d(width, width, filt, stride=stride_t, padding=pad))
            for d in range(depth):
                blocks.append(ResBlock1D(width, dilation=3**d))
        blocks.append(nn.Conv1d(width, emb_dim, 3, padding=1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, output_dim: int, emb_dim: int, down_t: int, width: int, depth: int):
        super().__init__()
        blocks: list[nn.Module] = [nn.Conv1d(emb_dim, width, 3, padding=1), nn.ReLU()]
        for _ in range(down_t):
            for d in reversed(range(depth)):
                blocks.append(ResBlock1D(width, dilation=3**d))
            blocks.append(nn.Upsample(scale_factor=2, mode="nearest"))
            blocks.append(nn.Conv1d(width, width, 3, padding=1))
        blocks.extend([nn.ReLU(), nn.Conv1d(width, output_dim, 3, padding=1)])
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class QuantizeEMAReset(nn.Module):
    def __init__(self, nb_code: int, code_dim: int, mu: float = 0.99):
        super().__init__()
        self.nb_code = nb_code
        self.code_dim = code_dim
        self.mu = mu
        self.init = False
        self.code_sum = None
        self.code_count = None
        self.register_buffer("codebook", torch.zeros(nb_code, code_dim))

    def _tile(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] < self.nb_code:
            rep = math.ceil(self.nb_code / x.shape[0])
            x = x.repeat(rep, 1)
            x = x + torch.randn_like(x) * (0.01 / math.sqrt(x.shape[1]))
        return x

    @torch.no_grad()
    def init_codebook(self, x: torch.Tensor) -> None:
        out = self._tile(x)
        self.codebook.copy_(out[: self.nb_code])
        self.code_sum = self.codebook.clone()
        self.code_count = torch.ones(self.nb_code, device=x.device)
        self.init = True

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        codebook_t = self.codebook.t()
        dist = x.pow(2).sum(dim=-1, keepdim=True) - 2 * x @ codebook_t + codebook_t.pow(2).sum(dim=0, keepdim=True)
        return torch.argmin(dist, dim=-1)

    def dequantize(self, code_idx: torch.Tensor) -> torch.Tensor:
        return F.embedding(code_idx, self.codebook)

    @torch.no_grad()
    def update_codebook(self, x: torch.Tensor, code_idx: torch.Tensor) -> torch.Tensor:
        onehot = torch.zeros(self.nb_code, x.shape[0], device=x.device)
        onehot.scatter_(0, code_idx.view(1, -1), 1)
        code_sum = onehot @ x
        code_count = onehot.sum(dim=-1)
        rand = self._tile(x)[: self.nb_code]
        self.code_sum = self.mu * self.code_sum + (1.0 - self.mu) * code_sum
        self.code_count = self.mu * self.code_count + (1.0 - self.mu) * code_count
        usage = (self.code_count.view(self.nb_code, 1) >= 1.0).float()
        update = self.code_sum / self.code_count.clamp_min(1e-6).view(self.nb_code, 1)
        self.codebook.copy_(usage * update + (1.0 - usage) * rand)
        prob = code_count / code_count.sum().clamp_min(1.0)
        return torch.exp(-(prob * torch.log(prob + 1e-7)).sum())

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, t = z.shape
        flat = z.permute(0, 2, 1).reshape(-1, c)
        if self.training and not self.init:
            self.init_codebook(flat)
        idx = self.quantize(flat)
        z_q = self.dequantize(idx)
        perplexity = self.update_codebook(flat, idx) if self.training else self.perplexity(idx)
        commit = F.mse_loss(flat, z_q.detach())
        z_q = flat + (z_q - flat).detach()
        z_q = z_q.view(b, t, c).permute(0, 2, 1).contiguous()
        return z_q, commit, perplexity, idx.view(b, t)

    @torch.no_grad()
    def perplexity(self, idx: torch.Tensor) -> torch.Tensor:
        onehot = torch.zeros(self.nb_code, idx.numel(), device=idx.device)
        onehot.scatter_(0, idx.view(1, -1), 1)
        count = onehot.sum(dim=-1)
        prob = count / count.sum().clamp_min(1.0)
        return torch.exp(-(prob * torch.log(prob + 1e-7)).sum())


class StateVQVAE(nn.Module):
    def __init__(self, state_dim: int = 358, nb_code: int = 512, code_dim: int = 512, down_t: int = 2, stride_t: int = 2, width: int = 512, depth: int = 3, mu: float = 0.99):
        super().__init__()
        self.state_dim = state_dim
        self.code_dim = code_dim
        self.encoder = Encoder(state_dim, code_dim, down_t, stride_t, width, depth)
        self.quantizer = QuantizeEMAReset(nb_code, code_dim, mu=mu)
        self.decoder = Decoder(state_dim, code_dim, down_t, width, depth)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x.permute(0, 2, 1).contiguous())
        z_q, commit, perplexity, idx = self.quantizer(z)
        out = self.decoder(z_q).permute(0, 2, 1).contiguous()
        if out.shape[1] > x.shape[1]:
            out = out[:, : x.shape[1]]
        elif out.shape[1] < x.shape[1]:
            out = F.pad(out, (0, 0, 0, x.shape[1] - out.shape[1]))
        return out, commit, perplexity, idx

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x.permute(0, 2, 1).contiguous())
        flat = z.permute(0, 2, 1).reshape(-1, z.shape[1])
        idx = self.quantizer.quantize(flat)
        return idx.view(x.shape[0], -1)

    @torch.no_grad()
    def decode(self, idx: torch.Tensor, seq_len: int | None = None) -> torch.Tensor:
        z = self.quantizer.dequantize(idx).permute(0, 2, 1).contiguous()
        out = self.decoder(z).permute(0, 2, 1).contiguous()
        if seq_len is not None:
            if out.shape[1] > seq_len:
                out = out[:, :seq_len]
            elif out.shape[1] < seq_len:
                out = F.pad(out, (0, 0, 0, seq_len - out.shape[1]))
        return out


class StateDataset(Dataset):
    def __init__(self, data_dir: str, window_size: int = 300):
        self.data = np.load(os.path.join(data_dir, "states_state358.npy"), mmap_mode="r")
        self.mean = np.load(os.path.join(data_dir, "mean.npy")).astype(np.float32)
        self.std = np.load(os.path.join(data_dir, "std.npy")).astype(np.float32)
        self.window_size = int(window_size)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        x = np.asarray(self.data[idx], dtype=np.float32)
        if self.window_size > 0 and self.window_size < x.shape[0]:
            start = np.random.randint(0, x.shape[0] - self.window_size + 1)
            x = x[start : start + self.window_size]
        x = (x - self.mean) / self.std
        return torch.from_numpy(x)


def save_ckpt(path: Path, model: StateVQVAE, opt: torch.optim.Optimizer, step: int, args, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "args": vars(args),
            "metrics": metrics,
        },
        path,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--state_dim", type=int, default=358)
    ap.add_argument("--seq_len", type=int, default=300)
    ap.add_argument("--window_size", type=int, default=300)
    ap.add_argument("--nb_code", type=int, default=512)
    ap.add_argument("--code_dim", type=int, default=512)
    ap.add_argument("--down_t", type=int, default=2)
    ap.add_argument("--stride_t", type=int, default=2)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--mu", type=float, default=0.99)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_steps", type=int, default=100000)
    ap.add_argument("--save_steps", type=int, default=5000)
    ap.add_argument("--log_steps", type=int, default=100)
    ap.add_argument("--commit_weight", type=float, default=1.0)
    ap.add_argument("--vel_weight", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ds = StateDataset(args.data_dir, window_size=args.window_size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers, pin_memory=True)
    if not len(dl):
        ap.error("Need at least one full training batch; reduce --batch_size")
    model = StateVQVAE(args.state_dim, args.nb_code, args.code_dim, args.down_t, args.stride_t, args.width, args.depth, args.mu).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        step = int(ckpt.get("step", 0))

    log_path = out_dir / "train_log.jsonl"
    t0 = time.time()
    while step < args.max_steps:
        for batch in dl:
            step += 1
            batch = batch.to(device, non_blocking=True)
            pred, commit, perplexity, _ = model(batch)
            recon = F.smooth_l1_loss(pred, batch)
            vel = F.smooth_l1_loss(pred[:, 1:] - pred[:, :-1], batch[:, 1:] - batch[:, :-1])
            loss = recon + args.commit_weight * commit + args.vel_weight * vel
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % args.log_steps == 0 or step == 1:
                rec = {
                    "step": step,
                    "loss": float(loss.item()),
                    "recon": float(recon.item()),
                    "commit": float(commit.item()),
                    "vel": float(vel.item()),
                    "perplexity": float(perplexity.item()),
                    "elapsed_sec": round(time.time() - t0, 3),
                }
                print(json.dumps(rec), flush=True)
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

            if step % args.save_steps == 0:
                save_ckpt(out_dir / f"ckpt_step_{step}.pt", model, opt, step, args, {"loss": float(loss.item())})
                save_ckpt(out_dir / "last.pt", model, opt, step, args, {"loss": float(loss.item())})
            if step >= args.max_steps:
                break

    save_ckpt(out_dir / "last.pt", model, opt, step, args, {"final": True})


if __name__ == "__main__":
    main()
