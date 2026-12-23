# 10 — Speaker-cluster hold-out proxy; what helps / hurts on held-out voices

## Proxy "S" (`--holdout 17,25,9,7,30,26 --group_file groups_spk32`)
Six SSL speaker clusters (step 09) with F0 101–229 Hz and balanced labels are removed from training
(train+val minus them = 6646 clips) and used for evaluation (2354 clips, SE ≈ 0.7 pp).

| Run | Config | S-proxy last | last-5 | val loss | (official val, same recipe) |
|---|---|---|---|---|---|
| s_roll40 | VGG + roll + wd 0.05, 40 ep | 0.854 | 0.856 | 0.506 | ~0.876 |
| s_R | recipe R (roll + mixup 0.4 + wd 0.05, 80 ep) | 0.861 | 0.862 | 0.335 | 0.880 |
| s_R_vtlp25 | R + band-limited VTLP ±25% | 0.855 | 0.853 | 0.358 | – |
| s_R_wav1d | R, raw-waveform 1-D CNN | **0.814** | 0.813 | 0.431 | – |
| s_R_spec | R + SpecAugment (2×F≤8, 2×T≤10) | **0.866** | **0.865** | **0.324** | – |

## Observations
- Holding out SSL clusters only costs ~2 pp (0.880 → 0.861) — much less than the ~17 pp drop seen on
  the 83 truly-unseen validation clips. Clusters partially follow recording *sessions*, so the same
  speaker's other session is often still in training. The proxy is therefore a "mild shift" proxy, but it
  is large (n = 2354) and its rankings agree with the official validation so far.
- **Raw-waveform CNN is clearly worse** (−4.7 pp) → dropped.
- **VTLP does not help** (−0.6 pp here, −0.1 pp on official val in e09_R_vtlp15) → dropped.
- **SpecAugment, which looked useless at 40 epochs (step 05), is now the best** (+0.5 pp, lowest loss) when
  combined with the long mixup schedule. Kept as a candidate for the final recipe.
- Per-speaker-cluster logit centring (`src/evaluate.py score --post cluster`) was also tested on the unseen validation
  clips: it hurts almost everywhere (e.g. e06_roll_mix_80 unseen 0.723 → 0.602), again because clusters are
  partly session-specific (one class dominates) → rejected.

## First candidate submission
`results/submissions/sub_v1_ens6_adabn.csv` = mean of 6 models (e06_roll_mix_80, e07_R, e09_R_vtlp15,
e05_vgg_roll, e05_vgg_wd, e07_R_cutmix), each with AdaBN on the test set.

| | all val | seen val | unseen val (83) | test mask rate |
|---|---|---|---|---|
| ensemble, plain | 0.903 | 0.917 | 0.747 | 0.607 |
| **ensemble, AdaBN** | **0.907** | **0.921** | 0.747 | **0.526** |
