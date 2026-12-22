# 00 — Competition summary & master plan

## Task (from the Kaggle Description / Evaluation / Data pages — the Rules page was deliberately NOT opened)
- **unibuc-speech-mask**: binary classification of 1-second utterances: `0` = speaker without surgical mask, `1` = with mask.
- Data: 8000 train, 1000 validation, 3000 test `.wav` files (16 kHz, mono, PCM16, exactly 16000 samples each).
- Metadata: `train.txt` / `validation.txt` (`name,label`, no header), `test.txt` (names only).
- Metric: **classification accuracy**. Public LB = ~30% of test, private = remaining 70%. Two final submissions are chosen.
- Submission format: CSV with header `name,label`.
- Public leaderboard top at the start (2026-12-14): **0.86666**, then 0.85888, 0.83555, ...

## Rules given by the user (binding)
- NO pretrained models of any kind — everything trained from scratch on the competition data.
- No copying from other participants; all work individual.
- I must **not** submit to Kaggle (the user submits). I only produce CSV files in `results/submissions/`.
- I must not read the Rules section of the competition.

## Hardware / environment
- NVIDIA GTX 1660 Ti, 6 GB VRAM (Turing: fp16 AMP OK, no bf16), 16 CPU threads, ~7 GB RAM (WSL).
- Python venv `.venv` with torch 2.14 + cu126, torchaudio, librosa, scikit-learn.
- Previous project `/home/work/fac/IA/src/ai` (image CNN, 5 classes, grid search over optimizers with
  multiprocessing, ReduceLROnPlateau, best-checkpoint-on-val-accuracy). `src/` initially was an identical copy of it.
  Re-used ideas: per-run CSV logs of epoch metrics, saving best model by val accuracy, grid of configs.
  Not re-used: image pipeline (PIL/torchvision), 5-class head, one process per config (only 6 GB VRAM).

## Background research
| Source | Key take-aways |
|---|---|
| Schuller et al., *INTERSPEECH 2020 ComParE: Elderly Emotion, Breathing & Masks* (via the two papers below) | This data is very likely derived from the **Mask Augsburg Speech Corpus (MASC)**: 32 German speakers, 1-s chunks, 16 kHz. Official baselines (UAR): DeepSpectrum 63.4 dev / 70.8 test, ComParE functionals+SVM 62.3/67.8, BoAW 64.2/67.7, fusion 71.8 test. |
| Illium et al. 2020, *Surgical Mask Detection with CNNs and Data Augmentations on Spectrograms* (arXiv 2008.04590) | Small CNNs **trained from scratch** on 64-band log-mel (n_fft 512, hop 256) reach 65-68% dev UAR. **Temporal shift** was the most reliable augmentation; noise/loudness/speed/masking gave ≤1%. Sub-spectral (band-split) networks helped (SSC 68.2 dev / 71.5 test). |
| Ristea & Ionescu 2020, *Are you wearing a mask? ... cycle-consistent GANs* (arXiv 2006.10147) | ResNet-18..101 on **high-resolution STFT** (N=1024, hop 64, window 512, real+imag channels → 513×250) ~69% dev UAR each; SVM on concatenated embeddings 71.3 dev / 72.6-74.6 test. Time shifting helped every ResNet; SpecAugment / noise / speed were inconsistent. Class-swapping GAN augmentation +0.9%. |

Important: on the original ComParE split (speaker-independent) scores were ~70%. Here the LB top is ~0.87,
so this split is probably easier (e.g. speakers shared between train/val/test). Our own validation set
is therefore the main model-selection signal; with n=1000 its standard error is ≈1.3 pp, so differences
below ~1.5 pp are noise and must be confirmed with several seeds.

> **Update (step 07–09):** this assumption turned out to be only half true. Validation shares speakers
> with train, but ~46% of the test set comes from speakers that are absent from train/val (low-pitched
> male voices). On those, accuracy drops from ~0.90 to ~0.72. From step 07 on the plan pivots to
> speaker-shift diagnostics and test-domain adaptation (AdaBN, class-balanced self-training).

## Strategy
1. **EDA** — levels, silence, leakage checks, where in the spectrum the classes differ (`01`).
2. **Deliberately weak baseline** — hand-crafted spectral statistics + logistic regression (`02`).
3. **First CNN** — small 2D CNN on log-mel, no augmentation; expected to overfit (`03`).
4. **Iterative improvements**, one change at a time, each logged with train/val curves:
   - Front-end: n_mels, n_fft, f_min=0 (low-frequency airflow cue), linear STFT vs mel, normalisation that keeps spectral tilt.
   - Regularisation: time shift / roll, SpecAugment, mixup, random gain/EQ, dropout, weight decay, label smoothing.
   - Architectures: ResNet-style CNN, frequency-aware (sub-spectral / frequency-dependent) convs, CRNN, raw-waveform CNN.
   - Optimisation: AdamW + OneCycle / cosine, EMA of weights, longer schedules, AMP fp16.
5. **Robust selection** — multiple seeds per config; never trust a single run that is <1.5 pp better.
6. **Final** — train best configs on train+val with fixed epoch count, ensemble seeds/architectures, TTA (time shifts), write CSVs.

## Experiment index
(kept up to date — see individual files)

| # | File | What | Val acc |
|---|---|---|---|
| 01 | [01_data_exploration.md](01_data_exploration.md) | EDA | – |
| 02 | [02_classical_baseline.md](02_classical_baseline.md) | MFCC/LTAS + LogReg / SVM | 0.605 → 0.803 |
| 03 | [03_first_cnn.md](03_first_cnn.md) | tiny CNN, log-mel, no aug | 0.735 |
| 04 | [04_capacity_schedule.md](04_capacity_schedule.md) | cosine LR, VGG / ResNet | 0.865 |
| 05 | [05_augmentation.md](05_augmentation.md) | roll / SpecAugment / mixup / wd | 0.879 (roll) |
| 06 | [06_seeds_ensembles_longer.md](06_seeds_ensembles_longer.md) | seed noise, ensembles, 80 ep, EMA, TTA | 0.893 single, 0.892 ens. |
| 07 | [07_distribution_shift.md](07_distribution_shift.md) | **test = unseen speakers** (adv. AUC 0.975), bias analysis | – |
| 08 | [08_proxy_and_adaptation.md](08_proxy_and_adaptation.md) | voice-group proxy (failed), AdaBN, prior shift | 0.896 (AdaBN) |
| 09 | [09_speaker_embedding.md](09_speaker_embedding.md) | self-supervised speaker clusters; unseen-speaker val subset | unseen ≈ 0.72 |
| 10 | [10_speaker_holdout_proxy.md](10_speaker_holdout_proxy.md) | cluster hold-out proxy; VTLP ✗, wav1d ✗, SpecAug ✓; first CSV | 0.907 ens. (AdaBN) |
| 11 | [11_self_training.md](11_self_training.md) | class-balanced pseudo-labels on test, student models | 0.903 single |
| 12 | [12_final_checks.md](12_final_checks.md) | speaker-norm ✗, SpecAug on val, round-2 pseudo-labels | – |
| 13 | [13_final_submission.md](13_final_submission.md) | final recipe, ensembles, CSVs, recommendation | – |
| 14 | [14_lb_feedback_option_b.md](14_lb_feedback_option_b.md) | LB feedback, STFT ✗, wide VGG, round 3 | LB 0.75666 |
| 15 | [15_report_experiments.md](15_report_experiments.md) | classical grid + lr/batch/ls/dropout sweep for the report | SVM 0.805 |
