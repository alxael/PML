# 13 — Final models and submission files

## Final recipe ("RS + self-training")
- Front-end: log-mel 64 bands (0–8 kHz, slaney), n_fft 512, hop 10 ms, log10 power, global per-band
  standardisation (no per-clip normalisation → spectral tilt kept). Input 1 × 64 × 101.
- Model: VGG-style CNN, 4 blocks × (2 × conv3×3-BN-ReLU) + 2×2 avg-pool, widths 32-64-128-256,
  global average pooling, dropout 0.3, 1 logit. 1.17 M parameters, trained **from scratch**.
- Augmentation: random circular time roll (per clip), mixup α = 0.4, SpecAugment 2 × (≤8 mel bins) +
  2 × (≤10 frames).
- Optimisation: AdamW lr 1e-3, wd 0.05, batch 64, 80 epochs, cosine with 5% warm-up, fp32.
- Data: train + validation (9000 labelled clips) + 2094 class-balanced pseudo-labelled test clips
  (round 2, `pl2_test70.npy`).
- Inference: AdaBN — BatchNorm statistics re-estimated on the 3000 test clips, no TTA.

Each final model takes ~17 min on the GTX 1660 Ti.

## Submission files (`results/submissions/`)
| File | Members (all with AdaBN on test) | val acc* | test mask rate | per-band test rate |
|---|---|---|---|---|
| `sub_v1_ens6_adabn.csv` | 6 supervised models (steps 05–09), no pseudo-labels | 0.907 | 0.526 | low voices ~0.6, high ~0.4 |
| `sub_v2a_students2_adabn.csv` | p_R, p_R_s1 (round-1 students) | 0.904 | 0.518 | flat |
| `sub_v2_final5_adabn.csv` | f_RS_s0-2 (train+val+PL2) + p_R, p_R_s1 | n/a (val used for training) | 0.520 | flat |
| `sub_v2_final7_adabn.csv` | v2 + f_RS_s3 + f_R_s4 (f_R_s4 = no SpecAugment, for diversity) | n/a | 0.517 | .53 .51 .53 .48 .52 (single f_R_s4) |

*val acc of models trained without validation labels.

Test-label disagreement: v1 vs final7 = 12.3%, final5 vs final7 = 1.8%; single final seeds disagree with
each other on ≈ 10% of test clips → ensembling many seeds matters on the unseen test speakers.

## Which two to choose for the private leaderboard (recommendation)
1. **`sub_v2_final7_adabn.csv`** — the most complete pipeline: all labels, self-training on
   the test speakers, de-biased across voice types, largest ensemble.
2. **`sub_v1_ens6_adabn.csv`** — the purely supervised ensemble, as a hedge in case self-training
   reinforced wrong pseudo-labels on the unseen speakers.

The two differ on ~12% of test clips, so the public LB (~900 clips) should clearly show which direction
is right; if v1 scores higher on the public LB, the self-training assumption (each voice band ~50% mask
on test) is wrong for this test set.

## Public leaderboard results (submitted 2026-12-21 at the user's request)
| File | Public LB | Validation |
|---|---|---|
| `sub_v2_final7_adabn.csv` | **0.74666** | n/a |
| `sub_v1_ens6_adabn.csv` | 0.70111 | 0.907 |

- Self-training is confirmed as the right direction (+4.6 pp on the public LB).
- Both are far below validation: the test set is dominated by unseen speakers, as predicted in steps 07–09.
  The public score of v1 (0.70) matches the ~0.72 measured on the 83 unseen-speaker validation clips.
- The LB top at submission time was 0.911, so much better speaker generalisation is possible.

## Reproduce
```bash
source .venv/bin/activate
python src/data.py wav                          # waveform caches
python src/data.py f0                           # per-clip F0 (needed by pseudo-labelling)
python src/data.py speakers                     # optional: speaker clusters for the analysis
python src/train.py --exp q05,q06,q07,q09       # supervised models (groups of experiments.txt)
python src/evaluate.py predict --adabn --runs <runs>    # AdaBN predictions -> results/preds/*_adabn_{val,test}.npy
python src/data.py pseudo --split test --preds <files> --frac 0.7 --out pl2_test70.npy
python src/train.py --exp q13,q14               # final students
python src/evaluate.py submit --adabn --runs f_RS_s0,f_RS_s1,f_RS_s2,f_RS_s3,f_R_s4,p_R,p_R_s1 --out sub.csv
```
Every run's exact arguments are stored as JSON in `results/runs.csv`; per-epoch curves in `results/data/`.

## Open directions (if LB feedback is available)
- If v2 > v1 on the public LB: a third self-training round (pseudo-labels from final7, frac 0.8–0.9).
- If v1 > v2: drop the band-balancing constraint, or use only AdaBN + supervised ensembles.
- Untested for time: wider VGG (48-96-192-384), more seeds, CRNN.
