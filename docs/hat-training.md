# HAT online distillation

[Back to MixReact](../README.md) · [Data preparation](data.md) · [Training settings](reproduction.md)

This is a separate training stage, not a loss added to DisCo-MoT. The [trainer](../mixreact/hat/distill.py) uses the same [HAT class](../mixreact/vendor/student.py) as inference and a [resolved PHC configuration](../mixreact/hat/phc_config.yaml). No DisCo-MoT weights, cue features or VQ tokens are needed.

At each 30 Hz control step, a frozen PHC teacher normalizes a 934-D observation, predicts three 69-D primitive actions, and combines them with the MCP composer's weights **without an extra softmax**. HAT receives 16 actual State358 observations and the **next ground-truth reference** from the motion library. The student minimizes mean squared error against the composed 69-D action. After the optimizer step, the simulator executes the student's detached prediction, not the teacher's. The resulting state enters the next history; resets refill history from the reset observation. Rewards are diagnostics only. This is DAgger-style online supervision, not PPO or regression on saved action pairs.

## External prerequisites

Use a **separate Linux/NVIDIA environment** for HAT. Do not install its NumPy pin into the offline generator environment. Use Python 3.8.20, PyTorch 2.4.1+cu121 and NumPy 1.24.3. The commands below assume Bash at the MixReact root and `python` from the HAT environment.

1. Set up [PHC at the reference revision](https://github.com/ZhengyiLuo/PHC/tree/846988d433ce1f341e85ac6fbd2cd51911bb3341) following its installation instructions, including [Isaac Gym](https://developer.nvidia.com/isaac-gym), CUDA PyTorch, `rl-games==1.1.4`, [SMPLSim](https://github.com/ZhengyiLuo/SMPLSim/tree/b5c08720503ad5fff64050c4d289c42d947fcf8d) and [smplx](https://github.com/ZhengyiLuo/smplx/tree/a5b8e4ac14f79f3f33fd2cf2a16e6f507146b813). Obtain licensed [SMPL](https://smpl.is.tue.mpg.de/) and [SMPL-X](https://smpl-x.is.tue.mpg.de/) assets per PHC instructions, including `data/smpl/SMPL_NEUTRAL.pkl` in PHC. Install `python -m pip install -r mixreact/hat/requirements.txt` **in addition** to PHC, not as a replacement. The simulator must load before torch in the worker; use the standalone launcher.
2. Obtain **both** teachers via [PHC's download script](https://github.com/ZhengyiLuo/PHC/blob/846988d433ce1f341e85ac6fbd2cd51911bb3341/download_data.sh). Use the PNN and MCP composer checkpoints as `<PHC_TEACHER_CKPT>` and `<PHC_COMPOSER_CKPT>`, respectively.
3. Obtain [AMASS](https://amass.is.tue.mpg.de/) under its licenses and follow [PHC's AMASS processing instructions](https://github.com/ZhengyiLuo/PHC/tree/846988d433ce1f341e85ac6fbd2cd51911bb3341#data-processing-amass). Supply a PHC motion-library pickle, **not** raw AMASS files or a State358 feature matrix. The reference subset contains 20,188 motions, 4,352,264 frames at 30 Hz, 33–300 frames per motion. PHC's default cleaned subset differs from this split.

## Launch, save and use a policy

```bash
# Set PHC_ROOT to your prepared PHC checkout, and MOTIONS to your trusted motion pickle.
: "${PHC_ROOT:?Set PHC_ROOT}" "${MOTIONS:?Set MOTIONS}"
hat_args=(--phc-root "$PHC_ROOT" --motion-file "$MOTIONS"
  --teacher-ckpt "<PHC_TEACHER_CKPT>"
  --composer-ckpt "<PHC_COMPOSER_CKPT>")

# One GPU, three real simulator updates, with a final smoke checkpoint.
./train_hat.sh "${hat_args[@]}" --run-dir runs/hat-smoke --num-envs 8 --smoke

# Eight GPUs. Replace <NUM_UPDATES> with your total update budget.
HAT_NPROC=8 ./train_hat.sh "${hat_args[@]}" --run-dir runs/hat --num-envs 6912 \
  --dim 512 --layers 4 --heads 8 --learning-rate 1e-4 --weight-decay 2e-5 \
  --max-steps "<NUM_UPDATES>" --log-every 20 --save-every 2000
```

Use `HAT_PYTHON` to select the simulator interpreter. `HAT_NPROC` defaults to one process and the portable CLI defaults to one environment per process; set both explicitly for a substantial run. Reduce `--num-envs` for available GPU memory. The script resolves paths before switching to PHC's working directory. Use an empty run directory. It writes argument and environment records, the resolved config, teacher/student manifests, TensorBoard events and policy snapshots under `checkpoints/`. For continuation, supply `--resume` with a checkpoint, a **new** run directory, matching architecture/teacher/data, and `--max-steps` as the total update budget. Optimizer state and step are restored; simulator state, histories and RNG are not.

Switch back to the generator environment and supply your own DisCo-MoT and HAT checkpoints:

```bash
./infer.sh --checkpoint "<PATH_TO_CHECKPOINT>" --hat "<PATH_TO_HAT_CKPT>" \
  --history data/history.npy --text-features data/text.npz --frames 120 --output runs/with_hat.npz
```
