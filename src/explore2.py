"""Follow-up EDA: low-frequency / DC differences between classes and noise floor."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as ss

from data import ROOT, load_split

names, y, x = load_split("train")
xf = x.astype(np.float32) / 32768.0
dc = xf.mean(1)
print("peak value distribution:", np.percentile(np.abs(xf).max(1), [0, 1, 50, 99, 100]))
for c in [0, 1]:
    print(f"class {c}: dc mean={dc[y == c].mean():+.2e} |dc| mean={np.abs(dc[y == c]).mean():.2e}")

f, P = ss.welch(xf, fs=16000, nperseg=4096, axis=-1)
LP = 10 * np.log10(P + 1e-12)
d = (LP[y == 1].mean(0) - LP[y == 0].mean(0)) / LP.std(0)
for lo, hi in [(0, 20), (20, 50), (50, 80), (80, 150)]:
    sel = (f >= lo) & (f < hi)
    print(f"  {lo:>3}-{hi:<3} Hz: m1-m0={(LP[y == 1].mean(0) - LP[y == 0].mean(0))[sel].mean():+.2f} dB effect={d[sel].mean():+.3f}")

# quietest 10% frames per clip -> noise floor spectrum
win, hop = 512, 256
n = 1 + (16000 - win) // hop
idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
fr = xf[:2000][:, idx] * np.hanning(win)
p = np.abs(np.fft.rfft(fr, axis=-1)) ** 2
e = p.sum(-1)
q = np.argsort(e, axis=1)[:, : n // 10]
floor = 10 * np.log10(np.take_along_axis(p, q[..., None], 1).mean(1) + 1e-12)
loud = 10 * np.log10(np.take_along_axis(p, np.argsort(e, axis=1)[:, -n // 10 :, None], 1).mean(1) + 1e-12)
ff = np.fft.rfftfreq(win, 1 / 16000)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(ff, floor.mean(0), label="quietest 10% frames")
ax.plot(ff, loud.mean(0), label="loudest 10% frames")
ax.legend()
ax.set_xlabel("Hz")
ax.set_ylabel("dB")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "images", "noise_floor.png"), dpi=110)

i = np.where(y == 0)[0][:2].tolist() + np.where(y == 1)[0][:2].tolist()
fig, ax = plt.subplots(2, 2, figsize=(11, 6))
for a, k in zip(ax.flat, i):
    a.specgram(xf[k], NFFT=512, Fs=16000, noverlap=384, cmap="magma")
    a.set_title(f"{names[k]} label={y[k]}")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "images", "examples.png"), dpi=100)
