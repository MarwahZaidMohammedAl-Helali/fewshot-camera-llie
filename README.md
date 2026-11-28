# Few-shot camera adaptation for low-light image enhancement

Code and result files for an experimental study of adapting a pretrained low-light enhancer to a new camera from
**K = 1, 3 or 5 paired reference images** of that camera, on a CPU, in a few minutes.

A pretrained enhancer (trained on LOL-v1) is fine-tuned on the K reference pairs (all weights, 150 Adam steps,
lr 1e-4, two 256 x 256 crops per step, L1 + 0.2 SSIM loss, about 3-4 CPU minutes) and then tested on the other
images of the same camera. The support images are never used for testing.

## What is compared

| | |
|---|---|
| Backbones | HVI-CIDNet, Retinexformer, PPformer (official LOL-v1 weights) |
| Target cameras | SICE Part 2 (darkest exposure, resized to long side 900), LSRW-Huawei, LSRW-Nikon |
| K | 1, 3, 5 reference pairs, 5 disjoint random draws of pairs each (135 runs) |
| Baselines | no adaptation; a per-camera monotone tone curve (per-channel LUT) fitted on the same K pairs; Dimma (Kozlowski et al., Entropy 2024), rerun from the authors' released model on the same pairs |
| Metrics | PSNR, GT-mean PSNR (output rescaled to the reference's mean grey level), SSIM, CIEDE2000; bootstrap 95% CIs and Wilcoxon tests |

SICE scenes 1-30 were used for all method development (hyper-parameters frozen there); SICE results are on the
remaining scenes (first 100 test images).

## Main results (PSNR dB, K = 5, mean over 5 draws)

| Target | Model | No adaptation | Tone curve | Few-shot |
|---|---|---|---|---|
| SICE | CIDNet | 19.04 | 20.30 | **23.21** |
| SICE | Retinexformer | 17.05 | 20.21 | **22.16** |
| SICE | PPformer | 18.00 | 19.42 | **21.09** |
| Huawei | CIDNet | 18.82 | 19.31 | **19.48** |
| Huawei | Retinexformer | 19.16 | 19.09 | **19.71** |
| Huawei | PPformer | 18.31 | 17.69 | **18.96** |
| Nikon | CIDNet | 15.40 | 14.55 | **16.11** |
| Nikon | Retinexformer | 15.90 | 12.56 | **16.54** |
| Nikon | PPformer | **16.75** | 15.12 | 16.26 |

Full table for K = 1, 3, 5 with GT-mean PSNR, SSIM, CIEDE2000 and p-values: `results/fewshot_summary.txt`.

### Against Dimma (same 5 pairs, draw 0, Dimma at its full 2000-step setting)

Dimma needs the target brightness at test time; its paper reads it from the ground truth. We report that
("oracle") and a deployable variant that uses the mean brightness of the K reference pairs ("realistic").

| | SICE | Huawei | Nikon | Training time per camera |
|---|---|---|---|---|
| Dimma, realistic | 21.52 | 19.60 | **16.91** | 9.1-9.5 CPU h |
| Dimma, oracle brightness | 23.43 | 21.91 | 19.10 | 9.1-9.5 CPU h |
| Few-shot, best backbone | **22.53** | **20.23** | 16.42 | 3-4 CPU min |

Shortened (300-step) Dimma runs for K = 3 and 5 and the full numbers: `results/dimma_compare.txt`.

## Layout

```
llie/
  llie_models.py     loaders for the backbones + enhance() (reflect-pad, run, crop)
  metrics.py         PSNR, SSIM, CIEDE2000, LPIPS/NIQE, bootstrap CI, Wilcoxon + Holm
  evaluate.py        dataset table (PAIRED) and zero-shot evaluation of a backbone
  fewshot.py         the method + tone-curve baseline + evaluation (one run)
  summarize_fs.py    aggregates the grid into results/fewshot_summary.txt
  dimma_fs.py        Dimma baseline on the same protocol (resumable, time-boxed)
  load_dimma.py      loads Dimma's Lightning checkpoints with torch's restricted unpickler
  prep_sice.py       SICE Part 2 -> long side 900, darkest/second-darkest exposure, val/test split
  prep_noisy_val.py  synthetic noisy copy of the validation scenes (used in the regularisation sweep)
  tta.py             shared helpers (SSIM loss, parameter selection) + the label-free TTA we tried first
  negative/          label-free test-time adaptation and exposure-ensemble experiments (negative results)
scripts/
  setup_all.sh       creates the venv, downloads datasets, backbone code and weights
  make_links.sh      builds $LLIE_ROOT/datasets from the downloads
  get_dimma.sh       downloads Dimma's released checkpoints
  run_fewshot_grid.sh  the 135-run grid (resumable)
  run_dimma.sh       the Dimma runs (call repeatedly; each call works ~105 min and resumes)
results/             all per-run JSON files and summaries used in the paper
```

## Reproduce

All paths live under `LLIE_ROOT` (default `~/llie`): `data/`, `datasets/`, `code/` (third-party backbone repos),
`weights/`, `results/`. Nothing large is stored in this repository.

```bash
export LLIE_ROOT=~/llie
bash scripts/setup_all.sh            # ~15 GB download; needs Google Drive, Hugging Face, GitHub, PyPI
source $LLIE_ROOT/.venv/bin/activate
bash scripts/make_links.sh
python llie/prep_sice.py && python llie/prep_noisy_val.py

# one run
cd llie && python fewshot.py --model cidnet --ckpt HVI-CIDNet-LOLv1-wperc --bs 2 \
    --support SICE-val-e1 --query SICE-test-e1 --qlimit 100 --K 5 --seed 0 --tag _main && cd ..

bash scripts/run_fewshot_grid.sh     # all 135 runs, about 25 CPU hours, then writes results/fewshot_summary.txt
bash scripts/get_dimma.sh
bash scripts/run_dimma.sh            # repeat until the log says ALLDONE (about 45 CPU hours in total)
```

`--seed s` selects the s-th disjoint block of K pairs from a fixed shuffle of the support set, so every method
sees exactly the same reference pairs for a given (K, seed). Source-model outputs are cached under
`results/src_cache/` because they are identical across runs.

## Notes

- LOL-v2-real is not used as a target: it overlaps the LOL-v1 training images.
- `negative/` holds the label-free alternatives we tried first (exposure-consistent test-time adaptation and an
  exposure ensemble). They improved SICE validation but did not transfer to the LSRW cameras; the result files
  are in `results/negative/` for completeness.
- Bilevel Fast Scene Adaptation (Ma et al., IJCV 2023) has no public code and is discussed but not rerun.
- Third-party code (backbones, Dimma) is downloaded from the authors' repositories and keeps their licences.
