# Data and input formats

[Back to MixReact](../README.md) · [HAT training](hat-training.md)

## Training data and weights

| Source | What to obtain and prepare | Paper training subset |
|---|---|---|
| [ReactMotionNet / ReactMotion](https://github.com/awakening-ai/ReactMotion) · [paper](https://arxiv.org/abs/2603.15083) | Original train annotations (Gold and Silver), speaker text and waveform, corresponding listener motions. Use the authors' dataset instructions and linked HumanML3D resources. | 29,615 records, 6,624 cue groups, 877 motions. Text and audio share records; do not double-count. |
| [ViMo / HERO](https://github.com/JackYu6/HERO_release) · [dataset link from HERO](https://drive.google.com/file/d/182yLuEVtESIrVXshrJeNS8dbx6sxGB13/view?usp=sharing) | Follow the original video–motion train split and preserve motion IDs. | 2,800 pairs, 1,600 motions. |
| [AMASS](https://amass.is.tue.mpg.de/) | Register and accept applicable dataset terms. Used separately for State358 VQ-VAE pretraining and HAT online distillation with a frozen [PHC](https://github.com/ZhengyiLuo/PHC) teacher. | 20,188 training trajectories, not extra cue pairs. |

<details>
<summary>Reference corpus counts and split conventions</summary>

Keep original splits. The reference generator corpus has 32,415 rows (including 100 repeated ReactMotionNet associations), 2,477 distinct trajectories and 421,957 frames.

</details>

## Prepare aligned records

Run commands from the repository root.

1. **Track motions.** Use licensed [SMPL](https://smpl.is.tue.mpg.de/) assets and a compatible PHC/Isaac Gym setup to track reference motions at 30 Hz. Join successful tracks to cues by motion ID. Save the actual unnormalized humanoid observation `obs[:, :358]` as float32 `[T,358]`, not joint positions, task features or actions. Use the same order and convention for training and history. Exclude motions shorter than 32 frames before tokenization.
2. **Freeze cue features.** Follow the [supplement](https://arxiv.org/html/2611.26218). Save `.npy` arrays or `.npz` with `features` and optional Boolean `mask` of length equal to the token count (`True` means valid). Preserve the text padding mask.

   | Input | Extractor | Shape |
   |---|---|---|
   | Text | [CLIP ViT-L/14@336px](https://github.com/openai/CLIP), normalized text tokens before EOT pooling and projection | `[77,768]` |
   | Audio | [AudioCLIP](https://github.com/AndreyGuzhov/AudioCLIP), partial-training checkpoint, mono 44.1 kHz, center-crop or pad to 5 seconds | `[1,1024]` |
   | Video | [TC-CLIP](https://github.com/naver-ai/tc-clip), ViT-B/16, 16 uniform 224×224 frames, projected frame CLS features | `[16,512]` |

3. **Supply discrete labels** from one frozen State358 VQ-VAE: integer `.npy` arrays with `T // 4` entries in `[0,511]`, aligned from frame zero (the MixReact implementation drops a partial final token). Alternatively omit `target_tokens_path` and pass `--tokenizer "<PATH_TO_VQ_CKPT>"` with adjacent `mean.npy` and `std.npy`. For pretraining from your own tracked AMASS states, prepare `data/amass/states_state358.npy` as stride-one `[N,32,358]` windows within trajectories, plus per-channel `mean.npy` and `std.npy` over retained training frames. Example (replace `<NUM_UPDATES>` with your update budget):

   ```bash
   python mixreact/vendor/state_vqvae.py --data_dir data/amass --out_dir assets/vq --window_size 32 --batch_size 512 --max_steps "<NUM_UPDATES>"
   cp data/amass/{mean,std}.npy assets/vq/
   ```

4. **Create `data/train.jsonl`**, one JSON object per training record. Paths are relative to the manifest. Repeated IDs within a dataset must point to the same states and labels. No validation or test rows. Example:

```jsonl
{"dataset":"reactmotion","split":"train","motion_id":"r1","state_path":"r1.npy","target_tokens_path":"r1_ids.npy","text_feature_path":"text.npz","audio_feature_path":"audio.npy"}
{"dataset":"vimo","split":"train","motion_id":"v1","state_path":"v1.npy","target_tokens_path":"v1_ids.npy","video_features_path":"video.npy"}
```
