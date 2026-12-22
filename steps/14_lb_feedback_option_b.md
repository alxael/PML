# 14 — Leaderboard feedback and option B (bigger changes)

## Public leaderboard (2026-12-21)
v2 (self-training) 0.74666 vs v1 (supervised) 0.70111 → self-training helps (+4.6 pp), but both are far
below validation (~0.90) because of the unseen test speakers. LB top 0.911.

## Round 3 (option A, cancelled after one model)
`pl3_test80.npy`: round-3 class-balanced pseudo-labels from the v2 ensemble, 2396/3000 test clips; all
2091 clips shared with round 2 kept the same label → round 3 mainly reinforces round 2. One model
(g_RS_s10, mel VGG) was finished; the rest was cancelled in favour of option B.

## Option B probes (same setup as p_R: train + round-1 pseudo-labelled test/val, eval on official val)
| Run | Change | val @ep ~30 | val @ep ~40 | last-5 | final val loss |
|---|---|---|---|---|---|
| p_R (reference) | mel 64, VGG 32–256 (1.17M) | 0.872 | 0.891 | 0.894 | 0.302 |
| p_stft | linear STFT 257 bins × 51 frames (n_fft 512, hop 20 ms) | 0.804 (ep 27) | 0.756 (ep 39) | stopped | – |
| **p_wide** | mel 64, VGG 48–384 (2.64M) | **0.889** | **0.899** (ep 45) | **0.897** | **0.287** |

- The linear-frequency front-end learns much more slowly and was 13 pp behind at epoch 39 → stopped.
  (Ristea & Ionescu's linear STFT used 4× more frequency bins *and* ResNets with far more compute.)
- The wider VGG is consistently ahead of the 1.17M model at matched epochs, with lower loss →
  wide finals trained on train + val + round-3 pseudo-labels: `w_RS_s20`, `w_RS_s21`.
- On the 83 unseen-speaker validation clips p_wide is not distinguishable from p_R (both 0.699 with
  AdaBN; all-val 0.898 vs 0.903) — the gain on seen speakers does not show up there (SE ≈ 5 pp).

## v3 submission
`sub_v3_wide_round3_adabn.csv` = AdaBN ensemble of the 8 models trained on train + val with round-2/3
pseudo-labels: f_RS_s0–s3, f_R_s4 (mel, round 2), g_RS_s10 (mel, round 3), w_RS_s20, w_RS_s21 (wide,
round 3). Round-1 students (p_R, p_R_s1, p_wide) left out. Differs from v2 on 3.0% of test clips;
test mask rate 0.512, flat across F0 bands.

| File | Public LB |
|---|---|
| sub_v1_ens6_adabn.csv | 0.70111 |
| sub_v2_final7_adabn.csv | 0.74666 |
| **sub_v3_wide_round3_adabn.csv** | **0.75666** |

+1.0 pp over v2 (≈ 9 more correct public clips; the two files differ on only ~27 public clips, so this
is a small but consistent-direction gain). Recommended final selection: v3 + v2.
