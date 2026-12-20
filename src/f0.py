"""Median F0 per clip (YIN on loud frames) -> distribution per split (speaker-composition evidence)."""
import os

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed

from data import CACHE, ROOT, load_split


def f0_clip(x):
    x = x.astype(np.float32) / 32768.0
    f0 = librosa.yin(x, fmin=60, fmax=400, sr=16000, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=256)[0][: len(f0)]
    v = f0[rms > 0.5 * rms.max()]
    return np.median(v) if len(v) else np.nan


res = {}
for s in ["train", "validation", "test"]:
    _, y, x = load_split(s)
    res[s] = np.array(Parallel(n_jobs=12)(delayed(f0_clip)(c) for c in x))
    np.save(os.path.join(CACHE, f"{s}_f0.npy"), res[s])
    r = res[s]
    print(f"{s:10s} median F0={np.nanmedian(r):.0f} Hz  frac<165Hz (male-like)={np.nanmean(r < 165):.3f}")

bins = np.linspace(60, 400, 69)
fig, ax = plt.subplots(figsize=(9, 4))
for s in res:
    ax.hist(res[s], bins=bins, density=True, histtype="step", lw=1.5, label=s)
ax.set_xlabel("median F0 per clip (Hz)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "images", "f0_splits.png"), dpi=110)
