# 05 — Regularisation & augmentation (VGG, GAP head)

Base: e04_vgg_gap (log-mel 64, VGG 1.17M, AdamW 1e-3, wd 1e-4, bs 64, 40 ep cosine) → last-5 val 0.865.
One change per run.

| Run | Change | Best val (ep) | Last val | Last-5 mean | Train acc | Final val loss |
|---|---|---|---|---|---|---|
| e04_vgg_gap | — (reference) | 0.872 (24) | 0.864 | 0.865 | 1.000 | 0.579 |
| e05_vgg_roll | random circular time roll (any shift, per clip) | **0.891** (32) | **0.882** | **0.879** | 1.000 | 0.481 |
| e05_vgg_spec | SpecAugment 2 freq masks ≤8 bins + 2 time masks ≤10 frames | 0.870 (29) | 0.861 | 0.861 | 0.974 | 0.435 |
| e05_vgg_mix | mixup α=0.4 (on spectrograms, soft BCE targets) | 0.878 (26) | 0.867 | 0.870 | 0.954 | 0.343 |
| e05_vgg_wd | weight decay 1e-4 → 5e-2 | 0.887 (26) | 0.877 | 0.876 | 1.000 | 0.527 |
| e05_vgg_all | roll + SpecAugment + mixup | 0.863 (37) | 0.863 | 0.861 | 0.870 | **0.332** |

Curves: `images/curves_e05.png`.

## Observations
- **Time roll is the best single augmentation (+1.4 pp, 0.865 → 0.879)** — same finding as Illium et al.
  and Ristea & Ionescu on the ComParE version of this data. It is perfectly label-preserving (the
  mask cue is stationary over the clip) and multiplies the effective number of distinct inputs.
- Stronger weight decay helps too (+1.1 pp) without slowing convergence.
- SpecAugment does not help accuracy (0.861). Plausible reason: frequency masks delete exactly the bands
  that carry the weak mask cue (< 50 Hz and > 4 kHz), so many augmented samples become label-noise.
- Mixup produces a much better-calibrated model (val loss 0.34 vs 0.58) but similar accuracy in 40 epochs.
- Combining everything **underfits** in 40 epochs (train acc 0.87 and still rising at the end, val acc still
  rising) — too much regularisation for this budget, not necessarily a bad direction with longer training.
- All differences here are ~1 pp, close to the noise level (σ ≈ 1.1 pp for n = 1000). Step 06 measures
  the seed-to-seed spread of the roll config to calibrate this.

## Decision
New default: `--roll 16000 --wd 0.05` (both clearly positive). Mixup kept as a candidate for longer runs.
