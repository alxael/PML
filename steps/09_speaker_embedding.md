# 09 — Finding the speakers: self-supervised speaker embedding (from scratch, no labels)

Hand-crafted voice clusters (step 08) could not isolate speakers. So I trained a small speaker encoder
**from scratch on the competition audio only** (train+val+test waveforms, labels never used) — this is
self-supervised learning on our own data, not a pretrained model.

## Method (`src/data.py speakers`)
- SimCLR-style contrastive learning: two random 0.5-s crops (+ random ±0.75 dB gain) of the same 1-s clip
  are positives, all other clips in the batch (256) are negatives; NT-Xent, τ = 0.1, 60 epochs (~5 min).
- Input: log-mel 48 bands **restricted to 60–2000 Hz** (where the EDA found no mask effect) with per-clip
  level removed → the encoder should learn the voice, not the mask condition.
- Encoder: 4 × (conv3×3-BN-ReLU-maxpool), channels 32-64-128-128, mean+max pooling → 256-d embedding.
- KMeans on L2-normalised embeddings.

## Results
| K | test clips in ≥90%-test clusters | train clips in ≤10%-test clusters | train-cluster mean \|P(mask)−0.5\| |
|---|---|---|---|
| hand-crafted, K=32 (step 07) | 0.000 | 0.097 | – |
| **SSL, K=16** | 0.186 | 0.357 | 0.051 |
| **SSL, K=32** | 0.258 | 0.510 | 0.088 |
| SSL, K=64 | 0.297 | 0.708 | 0.097 |

With K=32 the split structure becomes visible:
- **5 clusters (5, 10, 22, 24, 31) are 86–95% test**: 1386 test clips (46% of the test set) but only
  70 train clips. All are low-pitched male voices (median F0 88–123 Hz). These are test-only speakers.
- 12 clusters contain ≤ 5% test clips — training speakers absent from test.
- A few clusters have skewed P(mask) (0.29–0.79), so some clusters partially follow recording *sessions*
  (each speaker was recorded with and without mask in separate sessions) — the embedding is not purely
  speaker identity, but close enough to be useful.

## Unseen-speaker accuracy (`src/evaluate.py score --adabn --sort unseen`)
The validation set contains **83 clips that fall into the test-only clusters** — a small but genuine
unseen-speaker evaluation set (P(mask) = 0.55).

| Model | unseen (n=83) | seen (n=917) | all val | predicted mask rate on unseen |
|---|---|---|---|---|
| e06_roll_mix_80 (AdaBN) | 0.747 | 0.909 | 0.896 | 0.71 |
| e09_R_vtlp15 (AdaBN) | 0.747 | 0.890 | 0.878 | 0.66 |
| e05_vgg_wd (AdaBN) | 0.735 | 0.885 | 0.873 | 0.67 |
| e05_vgg_roll (AdaBN) | 0.723 | 0.892 | 0.878 | 0.61 |
| e07_R (AdaBN) | 0.687 | 0.903 | 0.885 | 0.75 |

**On unseen speakers accuracy drops from ~0.90 to ~0.72** (SE ≈ 5 pp at n=83), matching the ~0.70 UAR
reported for speaker-independent ComParE. Models over-predict "mask" on these voices (0.61–0.75 vs true 0.55).
Since ~half of the test set is unseen speakers, a realistic test estimate for the current models is
≈ 0.5·0.90 + 0.5·0.72 ≈ 0.81.

## Consequence
Model selection must now use an **unseen-speaker proxy with enough samples**: hold out whole SSL speaker
clusters from training (step 10).
