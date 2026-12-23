# 03 — First CNN: tiny log-mel CNN, no augmentation

## Infrastructure built for this step
- `src/data.py` — int16 waveform caches per split (metadata order), GPU front-end (`torchaudio` mel / linear STFT, log10 power, **global** per-frequency
  mean/std computed on the training set → per-clip spectral tilt preserved), GPU augmentations
  (per-clip circular roll, SpecAugment, mixup).
- `src/models.py` — model zoo (TinyCNN, VGG/CNN14-style, ResNet; heads `gap` or `freq`).
- `src/train.py` — everything on the GPU (all 12k waveforms ≈ 770 MB fp32), AdamW, AMP fp16, optional
  OneCycle/cosine, EMA, label smoothing, TTA by circular shifts. Logs per-epoch CSV to `results/data/`,
  best/last checkpoints to `results/models/`, val/test probabilities to `results/preds/`, one summary row
  per run to `results/runs.csv`.
- `experiments.txt` — named configurations; `src/train.py --exp <run or group>` runs them one after the other.
- Like the old IA project: per-run CSV logs and best-on-val checkpointing. Unlike it: single GPU process
  at a time (6 GB), BCE with one logit, no torchvision.

## Experiment e03_tiny
Config: log-mel 64 bands, n_fft 512, hop 160 (10 ms) → input 1×64×101. TinyCNN: 3×(conv3×3 16/32/64,
BN, ReLU, maxpool 2) + global average pool + linear. 24k parameters. Adam(W) lr 1e-3 constant,
wd 1e-4, batch 64, 30 epochs, no augmentation.

| Epoch | train loss | train acc | val loss | val acc |
|---|---|---|---|---|
| 1 | 0.677 | 0.579 | 0.701 | 0.530 |
| 10 | 0.544 | 0.733 | 0.595 | 0.679 |
| 20 | 0.468 | 0.781 | 0.552 | 0.723 |
| 30 | 0.398 | 0.828 | 0.529 | 0.735 |

Best 0.747 (epoch 26), last-5 mean 0.735. 79 s total.

## Observations
- Works end-to-end, beats the linear baselines (0.605–0.738), but is **below the RBF-SVM (0.803)**.
- Still **underfitting**: training accuracy rising steadily (0.83 at the end), validation loss still
  dropping. The model is too small and/or training too short.
- Validation accuracy jumps ±5 pp between epochs with a constant LR → need an LR decay schedule (and
  probably EMA) to read results reliably.

Next (step 04): larger models (VGG / ResNet), cosine schedule, longer training; and a frequency-preserving
head, since the EDA says *where* in frequency the energy is matters (global average pooling over
frequency throws that away).
