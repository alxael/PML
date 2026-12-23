# 04 — Capacity and learning-rate schedule (no augmentation)

## Engineering finding: fp16 is slower here
`src/train.py --bench --model vgg` (VGG, idle GPU, 8000 clips/epoch):

| precision | channels_last | ms/step (bs 64) | s/epoch |
|---|---|---|---|
| fp32 | no | 43.5 | **5.4** |
| fp32 | yes | 50.6 | 6.3 |
| fp16 autocast | no | 154.0 | 19.3 |
| fp16 autocast | yes | 143.8 | 18.0 |

The GTX 1660 Ti has no tensor cores and cuDNN picks slow fp16 kernels → **AMP is 3.5× slower**.
`train.py` now runs in fp32 by default (`--amp` opt-in). e04_tiny_cos was run with AMP (only speed differs).

## Runs (all: log-mel 64, hop 10 ms, AdamW lr 1e-3, wd 1e-4, bs 64, 40 epochs, cosine + 5% warm-up)
| Run | Model | Params | Best val (ep) | Last val | Last-5 mean | Train acc | Final val loss |
|---|---|---|---|---|---|---|---|
| e03_tiny (ref., const LR, 30 ep) | TinyCNN | 24k | 0.747 (26) | 0.735 | 0.735 | 0.828 | 0.529 |
| e04_tiny_cos | TinyCNN | 24k | 0.777 (40) | 0.777 | 0.774 | 0.882 | 0.487 |
| e04_vgg_gap | VGG 4×2 conv 32-256, GAP head | 1.17M | 0.872 (24) | 0.864 | **0.865** | 1.000 | 0.579 |
| e04_vgg_freq | same, frequency-preserving head | 1.18M | 0.861 (35) | 0.856 | 0.857 | 1.000 | 0.699 |
| e04_res_gap | ResNet-18-like 32-256, GAP | 2.80M | 0.866 (27) | 0.865 | 0.864 | 1.000 | 0.733 |
| e04_res_freq | — stopped early (freq head showed no benefit on VGG; GPU time better spent on step 05) | | | | | | |

Curves: `images/curves_e04.png`.

## Observations
- Cosine decay alone: +4 pp on the tiny model (0.735 → 0.774) and removes most epoch-to-epoch noise.
- Capacity is the big lever: 24k → 1.2M params gives **+9 pp (0.774 → 0.865)**. A 2.4× bigger ResNet is
  not better than VGG (0.864 vs 0.865) and costs 3× the time (27 s vs 8.5 s per epoch).
- The models are now clearly **overfitting**: training loss → 0.0007 / train acc 100% by epoch ~25;
  validation loss is minimal around epoch 9 (~0.42) and then climbs to 0.58–0.73, while validation
  accuracy keeps creeping up and plateaus at ~0.86 (the network becomes over-confident, not more wrong).
- The frequency-preserving head (keeps the 4 frequency positions after the conv stack) is slightly worse
  (0.857) and more over-confident; with 4 pooling stages the receptive field + zero-padding already
  conveys enough frequency position. Kept GAP.
- 0.865 on our validation is already at the level of the public LB top (0.867).

## Decision
Base model = VGG (1.17M, GAP). Next: regularisation / augmentation (step 05) — time roll, SpecAugment,
mixup, stronger weight decay.
