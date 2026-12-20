"""Exploratory data analysis: levels, silence, duplicates, long-term average spectrum per class."""
import hashlib
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import ROOT, load_split

IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)


def frame_rms_db(x, win=400, hop=160):
    x = x.astype(np.float32) / 32768.0
    n = 1 + (x.shape[1] - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = x[:, idx]
    return 10 * np.log10((fr**2).mean(-1) + 1e-10)


def ltas(x, nfft=512, hop=256):
    x = x.astype(np.float32) / 32768.0
    w = np.hanning(nfft).astype(np.float32)
    n = 1 + (x.shape[1] - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    out = np.zeros((x.shape[0], nfft // 2 + 1), dtype=np.float32)
    for s in range(0, len(x), 500):
        fr = x[s : s + 500][:, idx] * w
        p = np.abs(np.fft.rfft(fr, axis=-1)) ** 2
        out[s : s + 500] = 10 * np.log10(p.mean(1) + 1e-10)
    return out


def main():
    splits = {s: load_split(s) for s in ["train", "validation", "test"]}
    for s, (names, y, x) in splits.items():
        xf = x.astype(np.float32) / 32768.0
        rms = 10 * np.log10((xf**2).mean(1) + 1e-10)
        frms = frame_rms_db(x)
        silent = (frms < frms.max(1, keepdims=True) - 40).mean(1)
        peak = np.abs(xf).max(1)
        clip = (np.abs(x) >= 32767).any(1).mean()
        zero_tail = (x[:, -1600:] == 0).all(1).mean()
        print(f"[{s}] n={len(x)} labels={np.bincount(y) if (y >= 0).all() else '-'}")
        print(f"  rms dBFS mean={rms.mean():.1f} std={rms.std():.1f} min={rms.min():.1f} max={rms.max():.1f}")
        print(f"  peak mean={peak.mean():.3f}  clipped={clip:.3f}  zero last 100ms={zero_tail:.3f}  silent-frame frac={silent.mean():.3f}")
        print(f"  dc mean={xf.mean(1).mean():.2e}")
        if (y >= 0).all():
            for c in [0, 1]:
                print(f"  class {c}: rms={rms[y == c].mean():.2f}+-{rms[y == c].std():.2f}  peak={peak[y == c].mean():.3f}  silent={silent[y == c].mean():.3f}")

    # exact duplicates within / across splits
    hashes = {}
    for s, (names, y, x) in splits.items():
        for n, row in zip(names, x):
            hashes.setdefault(hashlib.md5(row.tobytes()).hexdigest(), []).append((s, n))
    dups = [v for v in hashes.values() if len(v) > 1]
    print(f"exact duplicate groups: {len(dups)}", dups[:5])

    # label autocorrelation over sorted file ids (are neighbouring ids from the same recording?)
    names, y, x = splits["train"]
    order = np.argsort([int(n.split(".")[0]) for n in names])
    ys = y[order]
    print(f"train: P(label[i]==label[i+1]) over sorted ids = {(ys[1:] == ys[:-1]).mean():.3f} (random ~0.50)")
    xs = x[order].astype(np.float32)
    cont = np.abs(xs[1:, 0] - xs[:-1, -1]).mean()
    rnd = np.abs(xs[np.random.permutation(len(xs))[: len(xs) - 1], 0] - xs[:-1, -1]).mean()
    print(f"train: mean |start(i+1)-end(i)| sorted={cont:.1f} vs random pairs={rnd:.1f}")

    # long-term average spectrum per class
    names, y, x = splits["train"]
    L = ltas(x)
    f = np.fft.rfftfreq(512, 1 / 16000)
    m0, m1 = L[y == 0].mean(0), L[y == 1].mean(0)
    s = L.std(0)
    d = (m1 - m0) / s
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax[0].plot(f, m0, label="no mask (0)")
    ax[0].plot(f, m1, label="mask (1)")
    ax[0].set_ylabel("LTAS dB")
    ax[0].legend()
    ax[1].plot(f, d)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_ylabel("effect size (m1-m0)/std")
    ax[1].set_xlabel("Hz")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "ltas_train.png"), dpi=110)
    for lo, hi in [(0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000)]:
        sel = (f >= lo) & (f < hi)
        print(f"  LTAS {lo:>4}-{hi:<4} Hz: m1-m0={np.mean(m1[sel] - m0[sel]):+.2f} dB  effect={d[sel].mean():+.3f}")

    # spectral tilt after per-utterance level normalisation
    Ln = L - L.mean(1, keepdims=True)
    dn = (Ln[y == 1].mean(0) - Ln[y == 0].mean(0)) / Ln.std(0)
    for lo, hi in [(0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000)]:
        sel = (f >= lo) & (f < hi)
        print(f"  level-normalised LTAS {lo:>4}-{hi:<4} Hz: effect={dn[sel].mean():+.3f}")


if __name__ == "__main__":
    main()
