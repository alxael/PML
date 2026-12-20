# 12 — Last checks before the final models

## Speaker-cluster spectral normalisation (`--spknorm 32`) — rejected
Idea: subtract each SSL speaker cluster's mean log-spectrum from its clips (removes voice/channel
identity, should keep the within-speaker mask contrast). On the S-proxy at matched epochs:

| epoch | s_R | s_R_spknorm |
|---|---|---|
| 30 | 0.839 | 0.795 |
| 40 | 0.837 | 0.798 |
| 45 | 0.845 | 0.789 (val loss 0.51 vs 0.36) |

−5 pp; stopped at epoch 45. Same cause as the failed logit centring: many SSL clusters are partly
*session* clusters (dominated by one class), so their mean spectrum contains the mask cue itself.

## SpecAugment on the official validation (e12_R_spec)
| Run | last | last-5 | AdaBN val | unseen (83) | test rate (AdaBN) |
|---|---|---|---|---|---|
| e07_R | 0.880 | 0.879 | 0.885 | 0.687 | 0.527 |
| e12_R_spec | 0.881 | 0.882 | 0.885 | 0.639 | 0.518 |

Neutral on validation, +0.5 pp on the S-proxy → kept in the final recipe mostly for robustness/diversity.

## Round-2 pseudo-labels (`results/preds/pl2_test70.npy`)
Teacher = 9-model AdaBN ensemble (6 teachers + p_R + p_R_s1 + e12_R_spec); band-balanced selection of the
70% most confident test clips → 2094 / 3000 (exactly 50% mask). All 1794 clips that were also selected in
round 1 received the same label (100% agreement).

## Skipped for time
- s_R_spec_wide (VGG 48-96-192-384, 2.6M params): 24 s/epoch → 32 min per run; earlier capacity tests
  (ResNet 2.8M = VGG 1.2M on validation) suggested little gain. Stopped to give the GPU to the final models.
- e12_R_spec_s1 (extra ensemble seed).

## Interim CSV
`results/submissions/sub_v2a_students2_adabn.csv` (p_R + p_R_s1, AdaBN): val 0.904, test mask rate 0.518,
disagrees with sub_v1 on 11.9% of test clips.
