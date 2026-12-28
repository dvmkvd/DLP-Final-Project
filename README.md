# SADFM: Spatially Adaptive Directional Frequency Mixup

Kuan-Ting Lin(@35442774), Wei-Jie Huang(@dvmkvd), Hao-Jyun Chen(@) (National Yang Ming Chiao Tung University)

Course project, Group 12 · [Poster (PDF)](assets/poster.pdf)

Image restoration models are trained to match a ground truth (GT) that is itself imperfect: GoPro GTs
contain blur, and SIDD GTs are smoothed by averaging. *Beyond the Ground Truth* (Ryou et al., CVPR 2026) [1]
builds a better target by mixing the GT with three super-resolved (SR) versions of it in the frequency
domain (CFMG), and then trains a small network (ORNet) to refine restored images towards that target.

SADFM replaces CFMG:

![Method overview](assets/method.png)

| | CFMG [1] | SADFM (ours) |
|---|---|---|
| Frequency bands | 25 rings | 8 rings, the outer 6 split into 0°, 45°, 90°, 135° (26 bands) |
| Mixing weights | one set per image | one set per pixel (predicted at 1/16 resolution, then upsampled) |
| Network input | GT, its FFT magnitude, λ | the same, plus trust maps C and E for each SR image |

- **C**: local correlation between the high frequencies of the SR image and the GT (do the textures line up?)
- **E**: log ratio of their local high-frequency energy (how much stronger is the SR image?)
- **λ** in [0, 1] sets the trade-off: a larger λ adds more detail and lowers PSNR.

The SR images and trust maps are only needed for training. At test time ORNet takes only the restored image and λ.

## Results

Full GoPro test set (1,111 images), FFTformer followed by ORNet. MUSIQ (higher is better) at the same PSNR:

| Method | Steps (Stage 1 / 2) | 29 dB | 30 dB | 31 dB | 32 dB | 33 dB |
|---|---|---|---|---|---|---|
| CFMG, trained by us | 10K / 30K | 67.80 | 68.03 | 66.49 | 63.41 | 58.30 |
| SADFM without trust maps | 10K / 30K | 69.14 | 67.79 | 65.89 | 63.16 | 58.68 |
| **SADFM** | 10K / 30K | 69.57 | **69.05** | **67.53** | **64.94** | **60.57** |
| Ryou et al. [1], released ORNet | 100K / 100K | **69.78** | 69.00 | 67.21 | 64.35 | 59.59 |

With the same training budget, SADFM's MUSIQ is 1.0 to 2.3 higher than CFMG's at every PSNR. SADFM is also on par
with the released model of [1], with far fewer training steps: 10K + 30K instead of 100K + 100K.

Compared with the released model, our advantage is at high fidelity. When the output stays close to the GT (31 to
33 dB), SADFM's MUSIQ is 0.3 to 1.0 higher. At 30 dB the two are about equal, and at 29 dB SADFM is 0.2 lower. Image
by image, SADFM is 0.64 higher at about 32 dB (better on 70% of the images) and 0.15 lower at about 29 dB (better on
47%).

SADFM's LPIPS is slightly worse than that of both models, by at most 0.006. We trained every method once (one seed)
and tested only on GoPro.

A selected example, with all methods at about 30 dB (GoPro test, `GOPR0385_11_01_003096`):

![Visual comparison](assets/visual_comparison.png)

## Setup

```bash
pip install -r requirements.txt      # after installing torch for your CUDA version
python -m pytest tests               # CPU, a few seconds
```

Training used one A100. The default batch sizes need about 80 GB. On a 40 GB GPU, set `LOW_MEM=1`,
which halves them and accumulates two steps. The CFMG code of [1] only runs on
a CUDA GPU. We ran everything on Colab, and `notebooks/colab.ipynb` has the steps with our Google Drive folders.

## Data

Training needs each GT and its SR 2x / 3x / 4x versions, resized back to the GT size. We used the SR images
of the authors of [1]. You can also generate them with [OSEDiff](https://github.com/cswry/OSEDiff).

| | Images | Per epoch | Folders |
|---|---|---|---|
| SIDD | 30,608 crops of 512 x 512 | x 1 | `gt_crops`, `gt_crops_osediff_{2,3,4}x` |
| GoPro | 2,103 | x 15 | `gt`, `target_osediff_{2,3,4}x` |

```bash
python tools/prepare_lists.py --gopro /path/to/GoPro --sidd /path/to/SIDD --out lists
```

## Training

```bash
bash scripts/train.sh sadfm             # ours
bash scripts/train.sh sadfm_no_trust    # ablation: directional bands + per-pixel weights only
bash scripts/train.sh cfmg              # baseline
```

Each command trains Stage 1 (10K steps, batch 4, lr 1e-4) and then Stage 2 (30K steps, batch 8, lr 3e-4),
with 512 x 512 crops. The weights are saved as `experiments/<method>/stage{1,2}/checkpoints/model_train_<step>.pkl`.
An interrupted run continues from its last checkpoint.

## Testing

```bash
# 1. deblur the GoPro test set with FFTformer (once)
git clone https://github.com/kkkls/FFTformer.git
python tools/run_fftformer.py --fftformer FFTformer --gopro_test /path/to/GOPRO_Large/test --output_dir data/gopro_test

# 2. refine and score at 8 lambda values; one call per method, all into results/per_image.csv
bash scripts/test.sh SADFM experiments/sadfm/stage2/checkpoints/model_train_30000.pkl
bash scripts/test.sh CFMG  experiments/cfmg/stage2/checkpoints/model_train_30000.pkl

# 3. compare at the same PSNR (CPU)
python tools/compare.py
```

Other uses:

```bash
# refine the outputs of any restoration model
python refine.py --ornet <stage 2 checkpoint> --input_dir <restored images> --output_dir <out> --lambdas 0.3

# write the enhanced GTs of Stage 1
python enhance_gt.py --mask_generator <stage 1 checkpoint> --gt lists/gopro_gt.txt --sr2x lists/gopro_sr2x.txt \
    --sr3x lists/gopro_sr3x.txt --sr4x lists/gopro_sr4x.txt --lambdas 0.3 0.6 --output_dir <out>

# trust maps, weight maps and band images of one image (as on the poster)
python tools/visualize.py --mask_generator <stage 1 checkpoint> --gt gt.png --sr2x 2x.png --sr3x 3x.png --sr4x 4x.png --output_dir <out>
```

## Files

| | |
|---|---|
| `arch/sadfm_arch.py` | **our method**: band masks, trust maps, weight network, mixing |
| `arch/CFMG_arch.py`, `arch/ORNet_arch.py` | networks of [1], unchanged |
| `arch/builder.py` | builds and loads the networks, and makes the enhanced GT with either method |
| `train.py` | Stage 1 and Stage 2 training |
| `enhance_gt.py`, `refine.py` | inference for Stage 1 and Stage 2 |
| `tools/` | data lists, FFTformer, evaluation, comparison at equal PSNR, visualization |
| `scripts/` | the settings we used |

## Notes

- ORNet has 17.9M parameters in the released code, which we used (width 64). The paper lists 4.5M, which matches
  width 32. Our poster repeats the number from the paper.
- The FFT magnitude input uses `fftshift` without `dim`, as in the released CFMG code. This also rolls the batch
  and channel axes, so during training an image is paired with the spectrum of another image in its batch. We kept
  it for both methods, so that the comparison is fair and the checkpoints stay valid.
- A new run will not reproduce our weights bit by bit, because the random order of the data differs from that of
  our original notebook.

## Reference and license

[1] D. Ryou, I. Ha, S. Chu, B. Han. *Beyond the Ground Truth: Enhanced Supervision for Image Restoration.* CVPR 2026.
[Paper](https://arxiv.org/abs/2512.03932), [code](https://github.com/dhryougit/Beyond-the-Ground-Truth)

We train on [SIDD](https://abdokamel.github.io/sidd) (Abdelhamed et al., CVPR 2018, MIT License) and
[GoPro](https://seungjunnah.github.io/Datasets/gopro) (Nah et al., CVPR 2017, CC BY 4.0), and test on GoPro. The
images in this README and the poster are from GoPro, cropped and processed by us. The SR images were made with
[OSEDiff](https://github.com/cswry/OSEDiff) (Wu et al., NeurIPS 2024), and the deblurring model is
[FFTformer](https://github.com/kkkls/FFTformer) (Kong et al., CVPR 2023).

Our code is based on that of [1] and keeps its Apache 2.0 license. `NOTICE` lists what we changed.
