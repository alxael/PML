# 02 — Deliberately weak baseline: hand-crafted features + classical classifiers

Run: `src/train.py --exp baseline` (group `[baseline]` of `experiments.txt`). Train on `train` (8000), evaluate on `validation` (1000).

Features:
- `mfcc_mean13`: mean of 13 MFCCs over time (librosa, n_fft 512, hop 160, 64 mels, fmin 0).
- `mfcc_mean_std20`: mean + std of 20 MFCCs (40 dims).
- `ltas257`: long-term average log power spectrum, 257 linear bins (n_fft 512, hop 256, Hann).
- `ltas+mfcc`: concatenation (297 dims).
All standardised (`StandardScaler`).

| Features | Classifier | Train acc | Val acc |
|---|---|---|---|
| – | majority class (1) | – | 0.5280 |
| mfcc_mean13 | logistic regression | 0.6098 | **0.6050** ← the "very shitty" starting point |
| mfcc_mean_std20 | logistic regression | 0.6539 | 0.6520 |
| mfcc_mean_std20 | SVM RBF (C=10) | 0.9801 | 0.7680 |
| ltas257 | logistic regression | 0.7324 | 0.7090 |
| ltas257 | SVM RBF (C=10) | 0.9730 | 0.7640 |
| ltas+mfcc | logistic regression | 0.7670 | 0.7380 |
| ltas+mfcc | SVM RBF (C=10) | 0.9954 | **0.8030** |

Observations
- The linear models are clearly underfitting (train ≈ val ≈ 0.6–0.74): the class difference is not a
  single global spectral tilt.
- The RBF SVM jumps to 0.80 while nearly memorising the training set. A kernel machine on clip-level
  averages doing this well strongly suggests that **speakers / recording sessions are shared between
  train and validation** (neighbour-based classifiers profit from that). Unlike the original
  speaker-independent ComParE split (~70% UAR), here memorising speaker+condition characteristics helps.
- The LTAS (linear frequency, including the < 50 Hz bins) is more informative than MFCC means alone, in
  line with the EDA.
- These are time-averaged features — all temporal structure is discarded. A CNN on the time–frequency
  representation should be able to do better.

Next: a first, small CNN on log-mel spectrograms trained on the GPU (step 03).
