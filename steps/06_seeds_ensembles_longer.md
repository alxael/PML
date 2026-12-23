# 06 — Seed noise, ensembling, longer training, EMA, TTA

## Seed-to-seed noise (VGG + roll, 40 epochs, identical config)
| Run | seed | Last val | Last-5 mean |
|---|---|---|---|
| e05_vgg_roll | 0 | 0.882 | 0.879 |
| e06_roll_s1 | 1 | 0.872 | 0.872 |
| e06_roll_s2 | 2 | 0.875 | 0.876 |
| **mean ± std** | | **0.876 ± 0.005** | |

→ single-run differences below ~1 pp are not meaningful. Decisions need ≥ 1.5 pp or repeated seeds.

## Ensembling (mean of probabilities, last-epoch checkpoints)
| Members | Val acc |
|---|---|
| 3 roll seeds (best single 0.882) | **0.886** |
| 8 heterogeneous runs from steps 04–06 | **0.892** |

Ensembling gives a reliable +1 pp — even mixing weaker models helps. Plan: final answer = ensemble.

## Longer training with stronger regularisation
| Run | Config | Epochs | Last val | Last-5 | Train acc | Val loss |
|---|---|---|---|---|---|---|
| e06_roll_mix | roll + mixup 0.4 | 40 | 0.869 | 0.866 | 0.948 | 0.351 |
| e06_roll_mix_80 | roll + mixup 0.4 | **80** | **0.893** | **0.893** | 0.968 | **0.295** |

The step-05 hypothesis was right: mixup looked useless at 40 epochs only because the model had not
converged. With 80 epochs it is the **best single model so far (+1.7 pp over the roll mean)**, with the
lowest validation loss (well calibrated, no over-confidence) and a train/val gap of only ~7 pp.

## EMA of weights
e06_roll_ema (roll, EMA decay 0.999, 40 ep): 0.865 last / 0.860 last-5 — worse than plain (0.876 mean).
With a cosine schedule annealed to 0 the final weights are already "averaged"; EMA just lags. Dropped.

## Test-time augmentation by circular shifts (`src/evaluate.py predict --tta 8`)
| Run | no TTA | TTA ×8 |
|---|---|---|
| e05_vgg_roll | 0.882 | 0.874 |
| e05_vgg_wd | 0.877 | 0.865 |
| e05_vgg_mix | 0.867 | 0.860 |
| e04_vgg_gap | 0.864 | 0.851 |

TTA by rolling **hurts** (−0.7 to −1.3 pp), even for models trained with roll. A roll puts a waveform
discontinuity (broadband click) in the middle of the clip; at test time 7 of the 8 views carry an
artificial high-frequency transient, which corrupts exactly the HF cue. During training this acts as a
regulariser, but at inference the clean, unrolled view is the most informative. → no TTA.

## Decision
New recipe **R** = VGG + roll + mixup 0.4 + wd 0.05, 80 epochs. Step 07 explores variations of R.
