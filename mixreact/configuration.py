"""Recorded, validated run settings; resume never silently changes an experiment."""
import math
import os
import common as C


REMOVED_ROUTER_FIELDS = ('slots', 'conflict_tau', 'single_prob', 'corrupt_prob',
                         'anchor_weight', 'pair_weight', 'quality_weight', 'distill_weight', 'ablation')


def defaults(smoke=False):
    obsolete = [key.upper() for key in REMOVED_ROUTER_FIELDS if key.upper() in os.environ]
    if obsolete:
        raise ValueError('HERO single-condition training has no router settings; remove environment variables: '
                         + ', '.join(obsolete))
    if 'BACKBONE_LR' in os.environ or 'WARMUP_EPOCHS' in os.environ:
        raise ValueError('HERO uses one constant LR for all VQ parameters; remove BACKBONE_LR/WARMUP_EPOCHS')
    def get(name, value, cast):
        return cast(os.environ.get(name, value))
    train_gpus = [int(x) for x in get('TRAIN_GPUS',
        os.environ.get('GPU', '1') if smoke or 'GPU' in os.environ else '1,2,3', str).replace(',', ' ').split()]
    return dict(
        epochs=get("EPOCHS", 1 if smoke else 500, int),
        eval_every=get("EVAL_EVERY", 1 if smoke else 50, int),
        batch_size=get("BATCH_SIZE", 8 if smoke else 1024, int),
        learning_rate=get("LR", 2e-4, float), save_every=get("SAVE_EVERY", 50, int),
        vq_training='method_hero_from_scratch_v1', vq_lr_schedule='constant',
        vq_weight_decay=.01, vq_betas=[.9, .999], vq_eps=1e-8, vq_grad_clip=None,
        vq_mask_prob=.5, vq_loss_reduction='masked_token_mean',
        conditioning='hero_single_shared', cond_drop_prob=get("COND_DROP_PROB", 0., float),
        steps=get("STEPS", 2 if smoke else 8, int), temperature=get("TEMPERATURE", 1., float),
        cfg_scale=get("CFG_SCALE", 1., float), max_tokens=get("MAX_TOKENS", 128, int),
        seed=get("TRAIN_SEED", 20260906, int), amp=get("AMP", "0", str) != "0",
        pretrained=get("PRETRAINED", "0", str) != "0",
        gpu=train_gpus[0] if train_gpus else -1, train_gpus=train_gpus,
        num_workers=get('NUM_WORKERS', 0, int),
        window_stride=get('WINDOW_STRIDE', 30, int), window_offset_schedule='shuffled_residue_cycle',
        joint_eval=get("JOINT_EVAL", "0", str) != "0",
        max_train_steps=get("MAX_TRAIN_STEPS", 3 if smoke else 0, int),
        log_every=get("LOG_EVERY", 20, int),
        model="HERO-SINGLE-SHARED-RAW-DIP10", protocol_version=19,
        raw_lr=get("RAW_LR", 1e-4, float), raw_dropout=get("RAW_DROPOUT", .1, float),
        raw_batch_size=get("RAW_BATCH_SIZE", 8 if smoke else 1024, int), raw_weight_decay=0., raw_betas=[.9, .999],
        raw_amp=False, raw_grad_clip=None, raw_lr_schedule="constant", raw_ema_decay=.9999,
        raw_cfg_scale=get("RAW_CFG_SCALE", 7.5, float), raw_training_budget="exhaustive_offset_windows",
        raw_cond_drop_prob=get("RAW_COND_DROP_PROB", .1, float),
        raw_prediction_type="x0", raw_cfg_cache="recompute_null_context",
        warmstart_checkpoint=get("WARMSTART_CHECKPOINT", "", str),
        ddpm_steps=10, data_dir=get("DATA_DIR", str(C.ROOT/"data/full_motion_v1"), str),
        generator_history=30,
        prediction_horizon=60, replan_interval=60, fps=30)


def validate(cfg):
    if cfg.get('conditioning') != 'hero_single_shared':
        raise ValueError('v19 requires conditioning=hero_single_shared; old routed runs require a new RUN_DIR')
    obsolete = sorted(set(cfg).intersection(REMOVED_ROUTER_FIELDS))
    if obsolete:
        raise ValueError('HERO single-condition config cannot contain removed router settings: '
                         + ', '.join(obsolete) + '; use a new RUN_DIR')
    if cfg.get('joint_eval') is not False:
        raise ValueError('HERO accepts exactly one condition per sample; JOINT_EVAL must be 0')
    if cfg.get('warmstart_checkpoint'):
        raise ValueError('This HERO single-condition architecture does not support old router warm starts; '
                         'use INIT_CHECKPOINT with a base HERO checkpoint and a new RUN_DIR')
    if cfg.get('raw_prediction_type') != 'x0' or cfg.get('raw_cfg_cache') != 'recompute_null_context':
        raise ValueError('v19 now requires x0 prediction and recomputed null-context CFG caches; use a new RUN_DIR')
    fixed = dict(ddpm_steps=10, generator_history=30, prediction_horizon=60, replan_interval=60, fps=30,
                 raw_amp=False, raw_grad_clip=None, raw_weight_decay=0., raw_betas=[.9, .999],
                 raw_lr_schedule='constant', raw_ema_decay=.9999, raw_training_budget='exhaustive_offset_windows',
                 window_offset_schedule='shuffled_residue_cycle')
    fixed.update(vq_training='method_hero_from_scratch_v1', vq_lr_schedule='constant',
                 vq_weight_decay=.01, vq_betas=[.9, .999], vq_eps=1e-8,
                 vq_grad_clip=None, vq_mask_prob=.5, vq_loss_reduction='masked_token_mean',
                 amp=False, pretrained=False, cond_drop_prob=0.)
    if 'backbone_lr' in cfg or 'warmup_epochs' in cfg:
        raise ValueError('Old VQ fine-tuning configuration requires a new RUN_DIR')
    for key, expected in fixed.items():
        if key not in cfg or cfg[key] != expected:
            raise ValueError('v19 DiP rolling protocol requires %s=%r; use a new RUN_DIR' % (key, expected))
    if cfg.get('protocol_version') != 19:
        raise ValueError('Invalid v19 protocol version')
    if not isinstance(cfg.get('raw_batch_size'), int) or isinstance(cfg['raw_batch_size'], bool) or cfg['raw_batch_size'] < 1:
        raise ValueError('raw_batch_size must be a positive integer')
    gpus=cfg.get('train_gpus', [])
    if not gpus or len(gpus)!=len(set(gpus)) or any(not isinstance(x,int) or x<0 for x in gpus):
        raise ValueError('TRAIN_GPUS must contain distinct nonnegative GPU IDs')
    if cfg['gpu'] != gpus[0]:
        raise ValueError('GPU must match the first training device')
    if not isinstance(cfg.get('window_stride'),int) or cfg['window_stride']<1 or cfg.get('num_workers',-1)<0:
        raise ValueError('Invalid window stride/worker count')
    for key in ("epochs", "eval_every", "batch_size", "save_every", "steps", "max_tokens", "log_every"):
        if cfg[key] < 1:
            raise ValueError(key + " must be positive")
    for key in ("learning_rate", "raw_lr", "temperature"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError("Invalid " + key)
    for key in ("cfg_scale", "raw_cfg_scale"):
        if not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError("Invalid " + key)
    for key in ("cond_drop_prob", "raw_cond_drop_prob", "raw_dropout"):
        if not 0 <= cfg[key] < 1:
            raise ValueError("Invalid " + key)
    if min(cfg[k] for k in ("gpu", "max_train_steps")) < 0:
        raise ValueError("Negative count")
    if cfg["cfg_scale"] != 1 and cfg["cond_drop_prob"] == 0:
        raise ValueError("VQ CFG requires condition dropout")
    if cfg['raw_cfg_scale'] != 1 and cfg['raw_cond_drop_prob'] == 0:
        raise ValueError("Raw CFG requires condition dropout")
    if cfg["max_tokens"] > 1024:
        raise ValueError('max_tokens must not exceed 1024')
