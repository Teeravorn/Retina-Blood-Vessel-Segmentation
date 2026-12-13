# Retinal vessel segmentation on DRIVE: SA-UNet

## Protocol
- `data/` is the full DRIVE release: training 21–40 and test 01–20, ground truth = 1st observer.
- 5-fold CV on 21–40: fold k validates on 4 images (21–24, 25–28, …, 37–40) and trains on the other 16.
- Each fold model is tested on 01–20, which is never used for training or checkpoint selection.
- The reported result is the ensemble (mean probability of the 5 fold models), threshold 0.5, FOV pixels only.

## Pipeline

![Segmentation Pipeline](figures/SA-Unet.png "SA-Unet")

- **Preprocessing:** green channel → CLAHE (clip 2.0, 8×8) → gamma 1.2 → standardise inside the FOV.
- **Model:** SA-UNet, 536,307 parameters. It has 3 down-samplings (16 → 128 channels), DropBlock (p 0.18, block 7) + BatchNorm, and spatial attention at the bottleneck.
- **Training:**
  - Input: whole images zero-padded to 592×592, augmented with rot90, flips and intensity changes.
  - Schedule: 80 images per epoch, batch 4, 100 epochs.
  - Loss and optimiser: BCE + Dice, AdamW with lr 1e-3, cosine decay.
  - Checkpoint: the epoch with the best validation Dice.
- **Inference:** whole image, reflect-padded to a multiple of 8.

## Files
| file | does |
|---|---|
| `scripts/train.py --fold k` | trains fold k, tests on 01–20 → `runs/saunet-full_foldt<k>/` |
| `scripts/run_cv_test.ps1` | trains folds 0–4 (skips finished ones), then runs `eval_01_20.py` |
| `scripts/eval_01_20.py` | ensemble metrics + confusion matrix, single-fold mean ± std, 2nd observer |
| `scripts/make_dataset_figures.py` | `figures/dataset/` (split, input/output, class balance, stats) |
| `scripts/make_preprocess_figure.py` | `figures/preprocessing/dl_preprocess_steps.png` |
| `scripts/make_analysis_figures.py` | `figures/analysis/` (error maps, crops, error types, inference time) |
| `scripts/drive_seg/` | data loading + preprocessing, SA-UNet, inference, metrics |

Each run folder holds `config.json`, `history.csv`, `metrics.json` (pooled + per image), `best.pt`, and
`test_pred/` with `*_prob.npy` and `*_bin.png`.
