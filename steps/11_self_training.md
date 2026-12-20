# 11 — Self-training with class-balanced pseudo-labels (transductive adaptation to test speakers)

## Method
1. Teacher = 6-model AdaBN ensemble of step 10 (`sub_v1`).
2. `src/make_pseudo.py`: within each F0 band, keep the 60% most confident clips, **half labelled mask and
   half no-mask** (train is ~50/50 in every band; this counteracts the teacher's low-pitch → "mask" bias).
   Applied to the test audio (1794/3000 kept) and the validation audio (594/1000 kept — validation labels
   are *not* used; this simulates exactly what happens to the test set, so validation accuracy remains a
   fair estimate of the procedure). Pseudo-label accuracy on validation: 0.978.
3. Student = recipe R trained on train + pseudo-labelled test + pseudo-labelled val (`--pseudo_test/--pseudo_val`).

## Results (official validation; unseen = 83 clips of test-only speakers)
| Model | all val | seen | unseen | test mask rate | per-band test rate (<100…>210 Hz) |
|---|---|---|---|---|---|
| e07_R (same recipe, no pseudo) — plain | 0.880 | 0.897 | 0.687 | 0.603 | .66 .72 .67 .39 .44 |
| e07_R — AdaBN | 0.885 | 0.903 | 0.687 | 0.527 | .57 .64 .59 .34 .38 |
| **p_R** — plain | 0.889 (last-5 0.894) | 0.906 | 0.699 | 0.486 | .51 .50 .52 .42 .45 |
| **p_R** — AdaBN | **0.903** | 0.921 | 0.699 | 0.515 | .54 .52 .56 .44 .51 |
| **p_R_s1** — AdaBN | 0.896 | 0.913 | 0.711 | 0.519 | .53 .52 .55 .46 .53 |

| Ensemble (all AdaBN) | all val | seen | unseen | test rate | val log-loss |
|---|---|---|---|---|---|
| teachers (6) = sub_v1 | 0.907 | 0.921 | 0.747 | 0.526 | 0.253 |
| students (2) | 0.904 | 0.920 | 0.723 | 0.518 | 0.251 |
| all 8 | 0.904 | 0.920 | 0.723 | 0.523 | 0.246 |

## Observations
- Self-training makes **single models better** (+1.5 pp last-5 for p_R vs e07_R; p_R+AdaBN 0.903 is the
  best single model so far) and removes the pitch-dependent bias on test (per-band rates now 0.44–0.56).
- At the ensemble level validation is saturated at ~0.905 (differences are noise); the 83 unseen clips
  cannot separate the methods (SE ≈ 5 pp).
- **But teachers and students disagree on 11.9% of the test clips** (12.2% inside test-only speaker
  clusters, 11.6% elsewhere), while they agree almost everywhere on validation. The choice between them is
  therefore decisive for the leaderboard but cannot be resolved with the labelled data available.
  → Both variants are produced as CSVs; public-LB feedback on the two would be the most informative signal.
