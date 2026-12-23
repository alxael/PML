# 01 — Data exploration

Scripts: `src/data.py wav` (builds int16 caches `results/cache/{split}_wav.npy` + `{split}_names.npy`),
`src/explore.py overview lowfreq`. Figures in `images/`.
All data-exploration code is in `src/explore.py`, one sub-command per analysis (run `python src/explore.py` without arguments to see the list).

## Format
- All 12 000 files: 16 kHz, mono, PCM_16, exactly 16 000 samples (1.000 s). No padding needed.
- Class balance: train 3924 (0) / 4076 (1) → 51.0% mask; validation 472 / 528 → 52.8% mask.
  A constant "1" predictor gets 52.8% on validation.

## Levels
- **Every clip is peak-normalised to exactly 0.70786 (−3 dBFS)** → absolute amplitude carries no information.
- RMS −17.1 ± 2.2 dBFS, identical across classes (−17.16 vs −17.11). No clipping, no zero tails.
- ~7% of 10-ms frames are >40 dB below the clip's loudest frame (pauses) — similar in both classes.

## Leakage checks
- No exact-duplicate waveforms inside or across splits.
- File ids are shuffled: P(label[i] == label[i+1]) over sorted ids = 0.500, and the end of clip i does
  not continue into clip i+1. → no ordering leak, nothing to (ab)use; good.

## Where do the classes differ? (long-term average spectrum, `images/ltas_train.png`)
| Band | mask − no-mask | effect size (Δ / std) |
|---|---|---|
| 0–20 Hz | −3.8 dB | −0.55 |
| 20–50 Hz | −2.0 dB | −0.33 |
| 50–2000 Hz | ≈0 dB | ≈0 |
| 2–4 kHz | −0.8 dB | −0.12 |
| 4–6 kHz | −2.0 dB | −0.24 |
| 6–8 kHz | −2.0 dB | −0.21 |

Interpretation:
- High-frequency attenuation of ~2 dB above 4 kHz matches the known low-pass behaviour of surgical masks.
- The strongest single cue is **infrasonic / very-low-frequency energy (< 50 Hz)**, lower with a mask —
  plausibly breath / plosive air bursts hitting the microphone, which the mask blocks.
- Both effects are weak per clip (effect size ≤ 0.55), so the task is hard; a model must aggregate many
  weak cues over time and frequency.
- There is a narrow resonance at ~3.9 kHz present in both classes and a flat noise floor up to 7.5 kHz with
  a steep roll-off above (`images/noise_floor.png`) — recording chain characteristics.

## Consequences for modelling
1. Do **not** use a high-pass filter or `f_min > 0`; the lowest bins must reach the model.
2. Mel scale compresses 4–8 kHz into few bands; consider many mel bins (128) or a linear STFT front-end.
3. Per-utterance mean normalisation per frequency would erase the spectral tilt → normalise globally.
4. Gain augmentation is pointless (peak-normalised data); EQ/filtering augmentation would destroy the
   cue — avoid. Time shift / roll is label-preserving and safe (Illium et al. found it the best).
