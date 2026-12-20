# Reproduction notes

[Back to MixReact](../README.md) · [HAT training](hat-training.md)

## DisCo-MoT settings and continuation

From the repository root, run `./train.sh`. This validates the manifest, fits normalization over unique training motions, initializes from scratch and trains both branches. Defaults: `data/train.jsonl`, `runs/mixreact`, 150 epochs, batch 16 per branch, CUDA if available or CPU. Each ReactMotionNet row samples text or audio with equal probability. Both branches use six 384-wide layers and six heads. The discrete pass uses masked-token cross-entropy; the continuous pass uses clean-state MSE on windows with 30 observed frames and up to 60 future frames.

```bash
# Paper batch and budget: three GPUs, 1,024 per GPU per branch
./train.sh --gpus 0,1,2 --batch-size 1024 --epochs 150 --run runs/paper
# Small local experiment; use a different run directory for different settings
./train.sh --device cpu --tiny --epochs 1 --batch-size 2 --run runs/check
```

Run the same command to resume with unchanged files, settings and device layout. See `training/loss.csv`, the latest checkpoint and epoch snapshots inside the run. No pretrained HERO, evaluator or HAT weights are required. `--tiny` is for plumbing checks only. Unset `MAX_TRAIN_STEPS` for full epochs.

## HAT training settings

The [online trainer](hat-training.md) uses four 512-wide blocks, eight heads and dropout 0.1. AdamW uses a constant learning rate of `1e-4`, betas `(0.9, 0.999)`, epsilon `1e-8` and weight decay `2e-5` except for biases, norms, positions and queries. The trainer clips gradient norm at 1.0. Use `--max-steps` to set the total update budget.

## Validation scope

Run `(cd mixreact && python -m unittest discover -s tests)` with the test dependencies installed. The HAT tests use synthetic teachers and a simulated environment. They exercise optimization, checkpoint continuation and inference loading, not real tracking, CUDA or multi-GPU execution.
