<div align="center">

# MixReact: Physics-Based Reactive Humanoid Control from Multimodal Cues via a Discrete-Continuous Mixture of Transformers

<p align="center">
  <a href="https://arxiv.org/abs/2611.26218"><img alt="arXiv 2611.26218" src="https://img.shields.io/badge/arXiv-2611.26218-B31B1B"></a>
  <a href="https://binlee26.github.io/MixReact_Page/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-087F8C"></a>
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-3776AB"></a>
  <a href="https://pytorch.org/get-started/previous-versions/"><img alt="PyTorch 2.4.1" src="https://img.shields.io/badge/PyTorch-2.4.1-EE4C2C"></a>
</p>

<h3 align="center">
  <a href="https://github.com/BinLee26">Bin Li</a><sup>*1</sup> &nbsp;·&nbsp;
  <a href="https://arxiv.org/search/cs?searchtype=author&amp;query=Zhu,+X" title="Author search on arXiv">Xing Zhu</a><sup>*1</sup> &nbsp;·&nbsp;
  <a href="https://faculty.sist.shanghaitech.edu.cn/faculty/wangjingya/">Jingya Wang</a><sup>&dagger;1,2</sup>
</h3>

<p align="center">
  <sup>1</sup> <a href="https://www.shanghaitech.edu.cn/eng/">ShanghaiTech University</a> &nbsp; <sup>2</sup> <a href="https://instadapt.com/">InstAdapt</a>
</p>

<p align="center">
  <sub><sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding author</sub>
</p>

<a href="https://binlee26.github.io/MixReact_Page/#demo"><img width="100%" src="https://binlee26.github.io/MixReact_Page/assets/images/paper-teaser.webp" alt="MixReact humanoids demonstrate different physical reactions to multimodal cues"></a>

</div>

## Overview

MixReact turns a text, audio or video cue into a physical humanoid reaction. **DisCo-MoT** combines discrete motion planning with continuous state generation, and the **History-aware Action Transformer (HAT)** tracks the generated states in simulation.

<a href="https://binlee26.github.io/MixReact_Page/#method"><img width="100%" src="https://binlee26.github.io/MixReact_Page/assets/images/paper-overview.webp" alt="MixReact architecture linking multimodal conditioning, discrete planning, continuous state generation and HAT control"></a>

## Installation

### DisCo-MoT training and inference

Use Python 3.10 and PyTorch 2.4.1. Multi-GPU training requires Linux and NCCL.

```bash
python3.10 -m venv .venv/generator
source .venv/generator/bin/activate
pip install -r requirements.txt
```

### HAT distillation

Use a separate Linux environment with an NVIDIA GPU, Python 3.8 and PyTorch 2.4.1+cu121 (CUDA 12.1).

```bash
python3.8 -m venv .venv/hat
source .venv/hat/bin/activate
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
# Install PHC, Isaac Gym, SMPLSim and smplx as described in the HAT guide.
pip install -r mixreact/hat/requirements.txt
```

See the [HAT guide](docs/hat-training.md) for simulator setup, body models and teacher weights. Run `source .venv/generator/bin/activate` to switch back to DisCo-MoT.

## Data Preparation

| Dataset | Inputs | Training stage |
|---|---|---|
| [ReactMotionNet](https://github.com/awakening-ai/ReactMotion) | Speaker text or audio and listener motion | DisCo-MoT |
| [ViMo / HERO](https://github.com/JackYu6/HERO_release) | Video and paired motion | DisCo-MoT |
| [AMASS](https://amass.is.tue.mpg.de/) | Motion trajectories | State358 tokenizer and HAT distillation |

Follow the [data guide](docs/data.md) to track states at 30 Hz, encode motion tokens and extract frozen features with CLIP (text), AudioCLIP (audio) or TC-CLIP (video). Write one record per line in `data/train.jsonl`, with paths relative to the manifest:

```jsonl
{"dataset":"reactmotion","split":"train","motion_id":"r1","state_path":"r1.npy","target_tokens_path":"r1_ids.npy","text_feature_path":"text.npz","audio_feature_path":"audio.npy"}
{"dataset":"vimo","split":"train","motion_id":"v1","state_path":"v1.npy","target_tokens_path":"v1_ids.npy","video_features_path":"video.npy"}
```

<details>
<summary>Data splits</summary>

ReactMotionNet contributes 29,615 Gold and Silver records (6,624 groups, 877 motions). ViMo adds 2,800 pairs (1,600 motions). Together: **32,415 records, 2,477 trajectories, 421,957 frames**. The 20,188 AMASS trajectories are separate.

</details>

## Training

### DisCo-MoT

Choose one command to train on `data/train.jsonl`. The default run saves checkpoints in `runs/mixreact/training/`; use your own checkpoints for inference.

```bash
# Default
./train.sh

# Paper settings: 3 GPUs
./train.sh --gpus 0,1,2 --batch-size 1024 --epochs 150 --run runs/paper
```

See [training settings and resume instructions](docs/reproduction.md).

### HAT Distillation

In the [HAT environment](docs/hat-training.md), set `PHC_ROOT` to the PHC checkout and `MOTIONS` to the processed AMASS library. Replace the placeholders with the PHC teacher and composer paths and your update budget.

```bash
HAT_NPROC=8 ./train_hat.sh --phc-root "$PHC_ROOT" --motion-file "$MOTIONS" \
  --teacher-ckpt "<PHC_TEACHER_CKPT>" \
  --composer-ckpt "<PHC_COMPOSER_CKPT>" \
  --run-dir runs/hat --num-envs 6912 --max-steps "<NUM_UPDATES>"
```

## Inference

In the generator environment, pass one cue (`--text-features`, `--audio-features` or `--video-features`) and an unnormalized `[30,358]` history to generate future states; add `--hat` for the first action.

```bash
./infer.sh --checkpoint "<PATH_TO_CHECKPOINT>" \
  --history data/history.npy --text-features data/text.npz \
  --frames 120 --output runs/reaction.npz \
  --hat "<PATH_TO_HAT_CKPT>"  # optional
```

## Repository Structure

```text
MixReact/
├── mixreact/          # DisCo-MoT, HAT and inference
│   ├── hat/           # Online distillation and PHC configuration
│   ├── vendor/        # Policy, tokenizer and HERO components
│   └── tests/         # Regression tests
├── docs/              # Data formats and training recipes
├── train.sh
├── train_hat.sh
├── infer.sh
├── requirements.txt
└── LICENSE
```

## Citation

```bibtex
@article{li2026mixreact,
  title={MixReact: Physics-Based Reactive Humanoid Control from Multimodal Cues via a Discrete-Continuous Mixture of Transformers},
  author={Li, Bin and Zhu, Xing and Wang, Jingya},
  journal={arXiv preprint arXiv:2611.26218},
  year={2026}
}
```

## License

MixReact is released under the [MIT License](LICENSE). Third-party code, datasets, body models and pretrained weights retain their respective licenses.

## Acknowledgements

We thank the [ReactMotion](https://github.com/awakening-ai/ReactMotion), [HERO](https://github.com/JackYu6/HERO_release), [PHC](https://github.com/ZhengyiLuo/PHC) and NVIDIA IsaacGymEnvs teams for their work. See the [HERO](mixreact/LICENSE) and [PHC / IsaacGymEnvs](mixreact/hat/LICENSE-PHC) notices.
