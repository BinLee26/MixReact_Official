#!/usr/bin/env python3
"""Distill a 69D HAT policy online from a frozen PHC PNN and composer."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import deque
from pathlib import Path


CONFIG = Path(__file__).resolve().with_name("phc_config.yaml")
OFFICIAL_PHC_COMMIT = "846988d433ce1f341e85ac6fbd2cd51911bb3341"
TEACHER_OBS_DIM = 934
STUDENT_OBS_DIM = 358
ACTION_DIM = 69
NUM_PRIMITIVES = 3
HISTORY_LENGTH = 16
NEXT_OBS_LENGTH = 1
REWARD_RAW_NAMES = ("body_pos", "body_rot", "lin_vel", "ang_vel", "power")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Use HAT_NPROC for ranks per node. See docs/hat-training.md for teacher setup and launch examples.",
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Empty output directory, including when resuming")
    parser.add_argument("--phc-root", type=Path, required=True, help="Compatible PHC repository")
    parser.add_argument("--config", type=Path, default=CONFIG, help="Resolved PHC YAML; defaults to the paper snapshot")
    parser.add_argument("--teacher-ckpt", type=Path, required=True, help="Frozen PHC PNN checkpoint")
    parser.add_argument("--composer-ckpt", type=Path, required=True, help="Frozen PHC MCP composer checkpoint")
    parser.add_argument("--motion-file", type=Path, required=True, help="Trusted PHC motion-library pickle processed from AMASS")
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Simulator environments per rank; the paper run used 6912.",
    )
    parser.add_argument("--max-steps", type=int, default=1_000_000, help="Total optimizer update limit")
    parser.add_argument("--resume", type=Path, help="Restore HAT weights, optimizer and step, not simulator state")
    parser.add_argument("--log-every", type=int, default=20, help="Updates per metrics report")
    parser.add_argument("--save-every", type=int, default=2_000, help="Updates per checkpoint")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Constant AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=2e-5, help="AdamW decay on eligible weights")
    parser.add_argument("--seed", type=int, default=2026, help="Base random seed")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm limit")
    parser.add_argument("--dim", type=int, default=512, help="HAT hidden width")
    parser.add_argument("--layers", type=int, default=4, help="HAT transformer depth")
    parser.add_argument("--heads", type=int, default=8, help="Attention heads per block")
    parser.add_argument("--dropout", type=float, default=0.1, help="HAT dropout probability")
    parser.add_argument("--smoke", action="store_true", help="Run at most three real simulator updates")
    args = parser.parse_args()
    for name in ("num_envs", "max_steps", "log_every", "save_every", "dim", "layers", "heads"):
        if getattr(args, name) < 1:
            parser.error(name.replace("_", "-") + " must be positive")
    if args.dim % args.heads:
        parser.error("--dim must be divisible by --heads")
    if args.smoke:
        if args.resume:
            parser.error("--smoke cannot be combined with --resume")
        args.max_steps = min(3, args.max_steps)
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def set_phc_flags(flags, cfg) -> None:
    flags.debug = cfg.debug
    flags.follow = cfg.follow
    flags.fixed = False
    flags.divide_group = False
    flags.no_collision_check = False
    flags.fixed_path = False
    flags.real_path = False
    flags.show_traj = True
    flags.server_mode = cfg.server_mode
    flags.slow = False
    flags.real_traj = False
    flags.im_eval = cfg.im_eval
    flags.no_virtual_display = cfg.no_virtual_display
    flags.render_o3d = cfg.render_o3d
    flags.test = cfg.test
    flags.add_proj = cfg.add_proj
    flags.has_eval = cfg.has_eval
    flags.trigger_input = False


def prepare_cuda(local_rank: int):
    from isaacgym import gymapi  # noqa: F401
    from isaacgym import gymtorch  # noqa: F401
    import torch

    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def initialize_distributed(world_size: int):
    import torch.distributed as dist
    from datetime import timedelta

    if world_size > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    return dist


def build_official_env(phc_root, config, local_rank, num_envs, seed, motion_file):
    from easydict import EasyDict
    from omegaconf import OmegaConf

    os.chdir(phc_root)
    sys.path[:0] = [str(phc_root), str(phc_root / "phc")]
    import phc.run_hydra as run_hydra
    from phc.utils.flags import flags

    cfg_hydra = OmegaConf.load(config)
    cfg_hydra.env.motion_file = str(motion_file)
    cfg_hydra.env.num_envs = num_envs
    cfg_hydra.seed = seed
    cfg_hydra.device_id = cfg_hydra.sim.graphics_device_id = local_rank
    cfg_hydra.rl_device = cfg_hydra.sim.sim_device = f"cuda:{local_rank}"
    cfg = EasyDict(OmegaConf.to_container(cfg_hydra, resolve=True))
    cfg.train = True
    cfg_train = cfg.learning
    cfg_train["params"]["config"]["network_path"] = cfg.output_path
    cfg_train["params"]["config"]["train_dir"] = cfg.output_path
    cfg_train["params"]["config"]["num_actors"] = cfg.env.num_envs
    run_hydra.cfg = cfg
    run_hydra.cfg_train = cfg_train
    run_hydra.args = EasyDict()
    set_phc_flags(flags, cfg)
    env = run_hydra.create_rlgpu_env()
    env.reset()
    return env, env.task, cfg_hydra, cfg


def reduce_mean(value, dist, world_size, device):
    import torch

    if world_size == 1:
        return value
    pair = (torch.zeros(2, device=device) if value is None else
            torch.stack((value.detach(), torch.ones_like(value))))
    dist.all_reduce(pair, op=dist.ReduceOp.SUM)
    return pair[0] / pair[1] if pair[1].item() else None


def scalar_tensor(value, device):
    import torch

    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().float().mean().to(device)
    return torch.tensor(float(value), dtype=torch.float32, device=device)


class MeanMeter:
    def __init__(self, max_size: int = 4096):
        self.values = deque(maxlen=max_size)

    def update(self, tensor) -> None:
        if tensor is None:
            return
        self.values.extend(
            float(value)
            for value in tensor.detach().float().reshape(-1).cpu().tolist()
        )

    def mean_tensor(self, device):
        import torch

        if not self.values:
            return None
        return torch.tensor(sum(self.values) / len(self.values), device=device)


def write_run_metadata(
    run_dir: Path,
    cfg_hydra,
    cfg,
    args,
    pnn_ckpt: Path,
    composer_ckpt: Path,
    motion_file: Path,
    rank: int,
) -> None:
    if rank != 0:
        return
    from omegaconf import OmegaConf

    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "arguments.json", vars(args))
    (run_dir / "command.txt").write_text(
        " ".join([sys.executable, *sys.argv]) + "\n", encoding="utf-8"
    )
    (run_dir / "environment.txt").write_text(
        "\n".join(
            [
                f"python={sys.version}",
                f"cwd={Path.cwd()}",
                f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '')}",
                f"world_size={os.environ.get('WORLD_SIZE', '1')}",
                f"phc_root={args.phc_root}",
                f"reference_phc_commit={OFFICIAL_PHC_COMMIT}",
                f"pnn_checkpoint={pnn_ckpt}",
                f"pnn_sha256={sha256_file(pnn_ckpt)}",
                f"composer_checkpoint={composer_ckpt}",
                f"composer_sha256={sha256_file(composer_ckpt)}",
                f"motion_file={motion_file}",
                f"num_envs_per_rank={args.num_envs}",
                f"student_dim={args.dim}",
                f"student_layers={args.layers}",
                f"student_action_dim={ACTION_DIM}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    OmegaConf.save(cfg_hydra, run_dir / "official_hydra_config.yaml", resolve=True)
    write_json(
        run_dir / "config_manifest.json",
        {
            "official_env": {
                "task": cfg.env.task,
                "num_envs_per_rank": cfg.env.num_envs,
                "episode_length": cfg.env.episode_length,
                "obs_v": cfg.env.obs_v,
                "num_prim": cfg.env.num_prim,
                "training_prim": cfg.env.training_prim,
                "has_lateral": cfg.env.has_lateral,
                "stateInit": cfg.env.stateInit,
                "enableEarlyTermination": cfg.env.enableEarlyTermination,
            },
            "student": {
                "history_obs": [HISTORY_LENGTH, STUDENT_OBS_DIM],
                "next_gt_obs": [NEXT_OBS_LENGTH, STUDENT_OBS_DIM],
                "action_dim": ACTION_DIM,
                "dim": args.dim,
                "layers": args.layers,
                "heads": args.heads,
            },
        },
    )


def build_next_gt_obs(task, device):
    """Build the next-frame 358D self observation from the reference motion."""
    import torch
    from phc.env.tasks.humanoid import compute_humanoid_observations_smpl_max

    motion_times = (
        (task.progress_buf + 1) * task.dt
        + task._motion_start_times
        + task._motion_start_times_offset
    )
    motion_res = task._get_state_from_motionlib_cache(
        task._sampled_motion_ids,
        motion_times,
        task._global_offset,
    )
    if task.humanoid_type in ("smpl", "smplh", "smplx"):
        body_shape_params = task.humanoid_shapes[:, :-6]
    else:
        body_shape_params = task.humanoid_shapes
    gt_obs = compute_humanoid_observations_smpl_max(
        motion_res["rg_pos"],
        motion_res["rb_rot"],
        motion_res["body_vel"],
        motion_res["body_ang_vel"],
        body_shape_params,
        task.humanoid_limb_and_weights,
        task._local_root_obs,
        task._root_height_obs,
        task._has_upright_start,
        task._has_shape_obs,
        task._has_limb_weight_obs,
    )
    if gt_obs.shape != (task.num_envs, STUDENT_OBS_DIM):
        raise RuntimeError(
            f"next GT obs must be [{task.num_envs},{STUDENT_OBS_DIM}], "
            f"got {tuple(gt_obs.shape)}"
        )
    return gt_obs.to(device=device, dtype=torch.float32)


def compute_teacher_action(
    raw_obs,
    teacher,
    composer,
    teacher_norm,
    composer_norm,
):
    import torch

    with torch.no_grad():
        teacher_obs = teacher_norm(raw_obs)
        composer_obs = composer_norm(raw_obs)
        teacher_forward, teacher_columns = teacher(teacher_obs, idx=-1)
        if isinstance(teacher_forward, list):
            teacher_columns = teacher_forward
        primitive_actions = torch.stack(
            [column.float() for column in teacher_columns], dim=1
        )
        weights = composer(composer_obs).float()
        teacher_action = torch.sum(
            weights.unsqueeze(-1) * primitive_actions, dim=1
        )
    if primitive_actions.shape[-2:] != (NUM_PRIMITIVES, ACTION_DIM):
        raise RuntimeError(
            f"teacher primitive shape must be [B,3,69], got {tuple(primitive_actions.shape)}"
        )
    if weights.shape[-1] != NUM_PRIMITIVES:
        raise RuntimeError(
            f"composer shape must be [B,3], got {tuple(weights.shape)}"
        )
    if teacher_action.shape[-1] != ACTION_DIM:
        raise RuntimeError(
            f"teacher action must be [B,69], got {tuple(teacher_action.shape)}"
        )
    return teacher_action, primitive_actions, weights


def assert_finite(name: str, tensor) -> None:
    import torch

    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{name} contains non-finite values")


def main() -> None:
    args = parse_args()
    for name in ("teacher_ckpt", "composer_ckpt", "motion_file", "config", "phc_root", "run_dir", "resume"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    if not (args.phc_root / "phc" / "run_hydra.py").is_file():
        raise SystemExit("--phc-root must contain phc/run_hydra.py")
    if not args.config.is_file():
        raise FileNotFoundError(args.config)
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(args.resume)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    pnn_ckpt = Path(args.teacher_ckpt)
    composer_ckpt = Path(args.composer_ckpt)
    motion_file = Path(args.motion_file)
    if not pnn_ckpt.is_file():
        raise FileNotFoundError(pnn_ckpt)
    if not composer_ckpt.is_file():
        raise FileNotFoundError(composer_ckpt)
    if not motion_file.is_file():
        raise FileNotFoundError(motion_file)

    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise SystemExit("Use an empty --run-dir, including for a resumed run")
    device = prepare_cuda(local_rank)
    import torch

    dist = initialize_distributed(world_size)

    source_root = str(Path(__file__).resolve().parents[1])
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from vendor.student import HAT, RunningMeanStdNormalizer

    import numpy as np

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    env, task, cfg_hydra, cfg = build_official_env(
        phc_root=args.phc_root,
        config=args.config,
        local_rank=local_rank,
        num_envs=args.num_envs,
        seed=args.seed + rank,
        motion_file=motion_file,
    )

    from phc.learning.network_loader import load_mcp_mlp, load_pnn
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.tensorboard import SummaryWriter

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    write_run_metadata(
        run_dir,
        cfg_hydra,
        cfg,
        args,
        pnn_ckpt,
        composer_ckpt,
        motion_file,
        rank,
    )

    pnn_payload = torch.load(pnn_ckpt, map_location="cpu")
    composer_payload = torch.load(composer_ckpt, map_location="cpu")
    teacher = load_pnn(
        pnn_payload,
        num_prim=NUM_PRIMITIVES,
        has_lateral=False,
        activation="silu",
        device=device,
    )
    composer = load_mcp_mlp(
        composer_payload,
        activation="silu",
        device=device,
        mlp_name="composer",
    )
    teacher.eval()
    composer.eval()
    for parameter in list(teacher.parameters()) + list(composer.parameters()):
        parameter.requires_grad_(False)

    teacher_norm = RunningMeanStdNormalizer(
        pnn_payload["running_mean_std"]["running_mean"],
        pnn_payload["running_mean_std"]["running_var"],
    ).to(device)
    composer_norm = RunningMeanStdNormalizer(
        composer_payload["running_mean_std"]["running_mean"],
        composer_payload["running_mean_std"]["running_var"],
    ).to(device)
    norm_diff = (
        teacher_norm.mean - composer_norm.mean
    ).abs().max().item()
    if norm_diff > 1e-6:
        raise RuntimeError(
            f"PNN/composer running_mean mismatch: max_abs_diff={norm_diff}"
        )

    student_core = HAT(
        action_dim=ACTION_DIM,
        obs_dim=STUDENT_OBS_DIM,
        history_length=HISTORY_LENGTH,
        next_obs_length=NEXT_OBS_LENGTH,
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)
    student = (
        DistributedDataParallel(
            student_core,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )
        if world_size > 1
        else student_core
    )
    optimizer = torch.optim.AdamW(
        student_core.get_optim_groups(args.weight_decay),
        lr=args.learning_rate,
    )
    start_step = 0
    if args.resume:
        resume_payload = torch.load(args.resume, map_location=device)
        checkpoint_args = resume_payload.get("args")
        if checkpoint_args is not None:
            current_args = student_core.model_args()
            mismatched = {
                key: (checkpoint_args.get(key), current_args.get(key))
                for key in current_args
                if checkpoint_args.get(key) != current_args.get(key)
            }
            if mismatched:
                raise ValueError(
                    f"resume student args do not match: {mismatched}"
                )
        student_core.load_state_dict(resume_payload["model"], strict=True)
        optimizer.load_state_dict(resume_payload["optimizer"])
        start_step = int(resume_payload["step"]) + 1
        if start_step >= args.max_steps:
            raise ValueError("--max-steps must exceed completed updates")
        del resume_payload

    raw_obs = task.obs_buf.float().to(device)
    if abs(float(task.dt) - 1/30) > 1e-6:
        raise ValueError("HAT distillation expects 30 Hz simulation control")
    if raw_obs.shape != (args.num_envs, TEACHER_OBS_DIM):
        raise RuntimeError(
            f"teacher raw obs must be [B,{TEACHER_OBS_DIM}], "
            f"got {tuple(raw_obs.shape)}"
        )
    history_obs = (
        raw_obs[:, :STUDENT_OBS_DIM]
        .unsqueeze(1)
        .repeat(1, HISTORY_LENGTH, 1)
    )

    if rank == 0:
        (run_dir / "checkpoints").mkdir(exist_ok=True)
        write_json(
            run_dir / "teacher_manifest.json",
            {
                "pnn_checkpoint": str(pnn_ckpt),
                "pnn_sha256": sha256_file(pnn_ckpt),
                "composer_checkpoint": str(composer_ckpt),
                "composer_sha256": sha256_file(composer_ckpt),
                "pnn_loader": "phc.learning.network_loader.load_pnn",
                "composer_loader": "phc.learning.network_loader.load_mcp_mlp",
                "num_prim": NUM_PRIMITIVES,
                "primitive_action_dim": ACTION_DIM,
                "composed_action_dim": ACTION_DIM,
                "teacher_obs_dim": TEACHER_OBS_DIM,
                "composer_has_softmax": False,
                "composer_ending_activation": "silu",
                "normalizer_max_mean_diff": norm_diff,
            },
        )
        write_json(
            run_dir / "student_manifest.json",
            {
                "architecture": "HistoryAwareActionTransformer",
                "args": student_core.model_args(),
                "history_obs": [HISTORY_LENGTH, STUDENT_OBS_DIM],
                "next_gt_obs": [NEXT_OBS_LENGTH, STUDENT_OBS_DIM],
                "action": [ACTION_DIM],
                "loss": "MSE(student_action[69], teacher_composed_action[69])",
                "token_condition": False,
                "initialization": "resume" if args.resume else "random",
            },
        )
    del pnn_payload, composer_payload

    writer = SummaryWriter(str(run_dir / "tensorboard")) if rank == 0 else None
    start_time = time.time()
    last_log_time = start_time
    last_log_step = start_step - 1
    done_indices = torch.empty(0, dtype=torch.long, device=device)
    current_lengths = torch.zeros(args.num_envs, device=device)
    current_rewards = torch.zeros(args.num_envs, device=device)
    game_lengths = MeanMeter()
    game_rewards = MeanMeter()
    reward_raw_window = None
    reward_raw_window_count = 0

    for step in range(start_step, args.max_steps):
        if done_indices.numel() > 0:
            with torch.no_grad():
                env.reset(done_indices)
            raw_obs = task.obs_buf.float().to(device)
            reset_frame = raw_obs[:, :STUDENT_OBS_DIM]
            history_obs[done_indices] = reset_frame[done_indices].unsqueeze(1).repeat(
                1, HISTORY_LENGTH, 1
            )

        if history_obs.shape != (args.num_envs, HISTORY_LENGTH, STUDENT_OBS_DIM):
            raise RuntimeError(f"invalid history shape: {tuple(history_obs.shape)}")
        if not torch.allclose(
            history_obs[:, -1, :],
            raw_obs[:, :STUDENT_OBS_DIM],
            atol=1e-5,
            rtol=1e-5,
        ):
            raise RuntimeError("history last frame is not current actual student obs")

        teacher_action, primitive_actions, composer_weights = compute_teacher_action(
            raw_obs,
            teacher,
            composer,
            teacher_norm,
            composer_norm,
        )
        next_gt_obs = build_next_gt_obs(task, device)
        if next_gt_obs.shape != (args.num_envs, STUDENT_OBS_DIM):
            raise RuntimeError(f"invalid next GT shape: {tuple(next_gt_obs.shape)}")

        student_output = student(
            history_obs,
            next_gt_obs.unsqueeze(1),
        )
        if student_output.shape != (args.num_envs, 1, ACTION_DIM):
            raise RuntimeError(
                f"student output must be [B,1,69], got {tuple(student_output.shape)}"
            )
        student_action = student_output[:, 0, :]
        loss = torch.mean((student_action - teacher_action.detach()) ** 2)
        action_mae = torch.mean(
            torch.abs(student_action - teacher_action.detach())
        )
        for name, tensor in (
            ("raw_obs", raw_obs),
            ("history_obs", history_obs),
            ("next_gt_obs", next_gt_obs),
            ("teacher_action", teacher_action),
            ("student_action", student_action),
            ("loss", loss),
        ):
            assert_finite(name, tensor)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            student_core.parameters(), args.grad_clip
        )
        optimizer.step()

        _, reward, done, _ = env.step(student_action.detach())
        done_mask = done.bool().flatten()
        done_indices = done_mask.nonzero(as_tuple=False).flatten()
        reward_per_env = reward.float().reshape(args.num_envs, -1).mean(dim=-1)
        current_rewards += reward_per_env
        current_lengths += 1.0
        if done_indices.numel() > 0:
            game_lengths.update(current_lengths[done_indices])
            game_rewards.update(current_rewards[done_indices])
        not_done = (~done_mask).float()
        current_lengths *= not_done
        current_rewards *= not_done

        step_reward_raw = getattr(task, "reward_raw", None)
        if step_reward_raw is not None and step_reward_raw.ndim == 2:
            step_reward_raw = step_reward_raw.float().mean(dim=0).detach()
            reward_raw_window = (
                step_reward_raw.clone()
                if reward_raw_window is None
                else reward_raw_window + step_reward_raw
            )
            reward_raw_window_count += 1

        raw_next_obs = task.obs_buf.float().to(device)
        next_frame = raw_next_obs[:, :STUDENT_OBS_DIM]
        history_obs = torch.cat(
            [history_obs[:, 1:], next_frame.unsqueeze(1)],
            dim=1,
        )
        raw_obs = raw_next_obs

        if step % args.log_every == 0 or step == start_step:
            frame = (step + 1) * args.num_envs * world_size
            now = time.time()
            total_time = now - start_time
            step_time = max(now - last_log_time, 1e-9)
            last_log_time = now
            scalars = {
                "distill/loss": loss.detach(),
                "distill/action_mae_69d": action_mae.detach(),
                "distill/grad_norm": torch.as_tensor(grad_norm, device=device),
                "teacher/composed_action_abs_mean": teacher_action.abs().mean(),
                "student/action_abs_mean": student_action.abs().mean(),
                "condition/history_obs_abs_mean": history_obs.abs().mean(),
                "condition/next_gt_obs_abs_mean": next_gt_obs.abs().mean(),
                "performance/total_fps": torch.tensor(
                    (step + 1 - start_step) * args.num_envs * world_size / max(total_time, 1e-9), device=device
                ),
                "performance/step_fps": torch.tensor(
                    (step - last_log_step) * args.num_envs * world_size / step_time, device=device
                ),
                "rollout/done_fraction": done.float().mean(),
                "rollout/done_count": torch.tensor(
                    float(done_indices.numel()), device=device
                ),
                "rollout/live_episode_length": current_lengths.mean(),
                "episode_lengths/iter": game_lengths.mean_tensor(device),
                "rewards0/iter": game_rewards.mean_tensor(device),
            }
            last_log_step = step
            for index in range(NUM_PRIMITIVES):
                scalars[
                    f"teacher/primitive_{index}_abs_mean"
                ] = primitive_actions[:, index, :].abs().mean()
                scalars[
                    f"teacher/composer_weight_{index}_mean"
                ] = composer_weights[:, index].mean()
            reward_raw_mean = (reward_raw_window / reward_raw_window_count
                               if reward_raw_window_count else [])
            for index, name in enumerate(REWARD_RAW_NAMES):
                scalars[f"rewards/{name}"] = reward_raw_mean[index] if index < len(reward_raw_mean) else None

            for tag, value in scalars.items():
                reduced = reduce_mean(scalar_tensor(value, device), dist, world_size, device)
                if writer is not None and reduced is not None:
                    writer.add_scalar(tag, float(reduced.item()), frame)
            if writer is not None:
                writer.flush()
            reward_raw_window = None
            reward_raw_window_count = 0

        save_due = (step + 1) % args.save_every == 0 or step == args.max_steps - 1
        if save_due and world_size > 1:
            dist.barrier()
        if rank == 0 and save_due:
            checkpoint = run_dir / "checkpoints" / f"student_step_{step:08d}.pt"
            if checkpoint.exists():
                raise FileExistsError(checkpoint)
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "model": student_core.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "frame": (step + 1) * args.num_envs * world_size,
                    "args": student_core.model_args(),
                    "reference_phc_commit": OFFICIAL_PHC_COMMIT,
                },
                temporary,
            )
            os.replace(temporary, checkpoint)
        if save_due and world_size > 1:
            dist.barrier()

        if args.smoke and step == args.max_steps - 1:
            if rank == 0:
                print(
                    json.dumps(
                        {
                            "smoke": "ok",
                            "step": step,
                            "teacher_raw_obs": list(raw_obs.shape),
                            "history_obs": list(history_obs.shape),
                            "next_gt_obs": list(next_gt_obs.shape),
                            "primitive_actions": list(primitive_actions.shape),
                            "composer_weights": list(composer_weights.shape),
                            "teacher_action": list(teacher_action.shape),
                            "student_action": list(student_action.shape),
                            "env_action": list(student_action.shape),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            break

    if writer is not None:
        writer.close()
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
