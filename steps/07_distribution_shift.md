# 07 — Distribution shift: the test set contains (mostly) unseen speakers

Triggered by a routine check (`src/evaluate.py score`): every model predicts "mask" for **57–67% of test clips**
but only ~52% of validation clips (true validation rate 52.8%), and is much less confident on test
(e.g. e06_roll_mix_80: 52% of test clips with p∉[0.1,0.9] vs 70% on validation).

## Adversarial validation (`src/explore.py adversarial`)
Gradient boosting on clip-level LTAS + MFCC statistics, 5-fold CV, balanced classes, **labels never used**:

| Discriminate | AUC |
|---|---|
| train half A vs train half B (sanity) | 0.475 |
| train vs validation | **0.534** (indistinguishable) |
| train vs test | **0.975** (almost perfectly separable) |
| validation vs test | 0.850 (smaller sample) |

## What differs? (`src/explore.py shift feature_auc`, `images/ltas_splits.png`)
- No single feature separates train/test (best single-feature AUC 0.63) → it is a *multivariate* identity-like
  difference, the signature of different speakers rather than a global channel change.
- Largest per-band LTAS differences: test has +1.8 dB at 50–300 Hz (peak 90–150 Hz) and −1.2 dB at
  3.5–4.5 kHz. The 3.8–4.3 kHz dip **coincides with the strongest mask cue** (mask − no-mask in train),
  which explains the over-prediction of "mask" on test.

## Voice pitch (`src/data.py f0`, `src/explore.py f0`, `images/f0_splits.png`)
| Split | median F0 | fraction of clips with F0 < 165 Hz |
|---|---|---|
| train | 175 Hz | 0.465 |
| validation | 165 Hz | 0.500 |
| test | **123 Hz** | **0.672** |

Test has a distinct ~90 Hz voice group barely present in train/val, and fewer female voices.
Nearest-neighbour distances to train (`src/explore.py nn_dist`): train→train 6.47, validation→train 6.61,
test→train **7.07** (median) — test clips are further from anything seen in training.

## Bias of the current best model on test (e06_roll_mix_80), by pitch band
| F0 band | train P(mask) | val accuracy | test: predicted P(mask) |
|---|---|---|---|
| < 100 Hz | 0.486 | 0.849 | **0.686** |
| 100–130 | 0.564 | 0.888 | **0.699** |
| 130–165 | 0.473 | 0.912 | 0.654 |
| 165–210 | 0.500 | 0.923 | 0.383 |
| > 210 | 0.485 | 0.883 | 0.446 |

In train the label is balanced in every pitch band, but on test the model calls 69% of low-voice clips
"mask" and only ~40% of high-voice clips. Unless test speakers happen to be extremely unbalanced, this is a
**speaker-dependent bias** on unseen voices.

## Conclusions
1. This mirrors the original ComParE MASC design (speaker-disjoint partitions), except that here the
   validation set was apparently drawn from the *training speakers*. Validation accuracy (0.89) therefore
   overestimates test accuracy; on the original speaker-independent task, published from-scratch systems
   reach ~0.70–0.75 UAR. The public LB top (0.867) shows much better than that is possible here.
2. From now on the main objective is **generalisation to unseen speakers**, not validation accuracy.
3. Free, label-free diagnostics on test that every model will be checked with:
   - predicted mask rate on test (train/val have 51–53% masks),
   - spread of the predicted mask rate across pitch bands (should be ≈ flat, as in train).
4. Next steps:
   - a speaker-independent validation proxy (unsupervised pseudo-speaker clustering → group hold-out),
   - speaker-invariance augmentation (pitch / vocal-tract-length / speed perturbation),
   - transductive adaptation to test speakers (AdaBN, per-speaker-cluster logit centring, pseudo-labels),
   - LB feedback from the user on a few candidate CSVs would be the most reliable signal.
