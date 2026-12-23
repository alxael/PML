# 08 — Looking for a speaker-shift validation proxy; test-time adaptation

## 8.1 Pseudo-speaker groups (`src/data.py groups`)
Voice features that avoid the mask bands (log-mel 60–3400 Hz shape statistics + median F0), PCA, KMeans
K=24 over train+val+test jointly. Label balance inside groups is fine (P(mask) 0.43–0.58, mean
|P−0.5| = 0.033), i.e. groups capture voice, not the label.

## 8.2 Hold-out-groups proxy (h_R)
Recipe R trained on train+val minus the 6 most test-like groups (8, 2, 22, 21, 5, 0 → 6880 clips),
evaluated on the 2120 held-out clips.

| Run | eval set | Last | Last-5 | Val loss |
|---|---|---|---|---|
| e07_R | official validation | 0.880 | 0.879 | 0.316 |
| h_R | held-out voice groups | 0.881 | 0.881 | 0.278 |

**No drop at all** → hand-crafted voice clusters do not isolate speakers (a speaker's clips spread over
many clusters, so the held-out clips still have same-speaker neighbours in training). The proxy does not
simulate unseen speakers and was abandoned (remaining q08 runs cancelled).

Without speaker ids, the only label-free test-side signals are:
- the predicted mask rate on test (train prior 0.51),
- its flatness across F0 bands (label balanced per band in train),
- the model's own expected accuracy on test, mean(max(p, 1−p)), for calibrated (mixup) models.

| Run | val acc | expected val acc | expected **test** acc |
|---|---|---|---|
| e06_roll_mix_80 | 0.893 | 0.902 | 0.854 |
| e07_R | 0.880 | 0.907 | 0.855 |
| e07_R_cutmix | 0.885 | 0.873 | 0.818 |
| e05_vgg_roll (not calibrated) | 0.882 | 0.960 | 0.935 |

Calibrated models expect ~5 pp less on test than on validation; under shift models are usually
over-confident, so the real test accuracy is probably lower still.

## 8.3 Test-time adaptation (`src/evaluate.py predict --adabn`, `score --post global|group`)
Test mask-rate per F0 band [<100, 100–130, 130–165, 165–210, >210 Hz]:

| Model | Method | val acc | test rate | per-band test rate |
|---|---|---|---|---|
| e06_roll_mix_80 | plain | 0.893 | 0.601 | .69 .70 .65 .38 .45 |
| | **AdaBN** (BN stats re-estimated on the target split) | **0.896** | 0.532 | .58 .63 .61 .34 .38 |
| | global prior shift (rate := 0.51) | 0.894 | 0.510 | .57 .61 .60 .32 .34 |
| | per-group logit centring | 0.836 | 0.498 | .49 .55 .54 .37 .47 |
| e05_vgg_roll | plain / AdaBN | 0.882 / 0.878 | 0.568 / 0.519 | |

- **AdaBN** is free, never hurt validation (±0.4 pp), and removes ~2/3 of the global over-prediction of
  "mask" on test → adopt for test predictions.
- Per-group centring flattens the bands but costs 6 pp on validation (groups of ~40 val clips are not
  50/50) → too risky.
- Neither fixes the low-pitch vs high-pitch gap completely; that needs speaker-invariant training (step 09).

## 8.4 Other runs from this period (official validation)
| Run | Config | Last | Last-5 |
|---|---|---|---|
| e07_R | roll + mixup 0.4 + wd 0.05, 80 ep | 0.880 | 0.879 |
| e07_R_cutmix | R + time-cutmix p=0.5 | 0.885 | 0.884 |

Time-cutmix: same validation accuracy, but the strongest "mask" over-prediction on test (0.634) → not
adopted.
