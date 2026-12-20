"""Pseudo-speaker groups for a speaker-independent validation proxy.

Features chosen to describe the *voice* but avoid the mask cue bands (< 50 Hz and > 3.5 kHz):
median F0, F0 spread, and log-mel statistics restricted to 60–3400 Hz. KMeans on train+val+test jointly.
Saves results/cache/groups.npy (train ids) and prints label balance per group.
"""
import os

import librosa
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from data import CACHE, load_split

K = 24


def voice_feats(x, f0):
    x = x.astype(np.float32) / 32768.0
    m = librosa.feature.melspectrogram(y=x, sr=16000, n_fft=512, hop_length=160, n_mels=40, fmin=60, fmax=3400)
    lm = np.log(m + 1e-8)
    lm = lm - lm.mean(1, keepdims=True)  # spectral shape only, no level
    return np.concatenate([lm.mean(-1), lm.std(-1), np.log(f0)[:, None]], 1)


F, S, Y = [], [], []
for s in ["train", "validation", "test"]:
    _, y, x = load_split(s)
    f0 = np.load(os.path.join(CACHE, f"{s}_f0.npy"))
    f0 = np.where(np.isnan(f0), np.nanmedian(f0), f0)
    F.append(voice_feats(x, f0))
    S += [s] * len(x)
    Y.append(y)
F, S, Y = np.concatenate(F), np.array(S), np.concatenate(Y)
Z = PCA(20, random_state=0).fit_transform(StandardScaler().fit_transform(F))
Z[:, :1] *= 3  # weight the dominant (pitch / gender) direction
lab = KMeans(K, n_init=8, random_state=0).fit_predict(Z)

print(f"{'grp':>3} {'train':>5} {'val':>4} {'test':>4}  P(mask|train)")
for c in range(K):
    tr = (lab == c) & (S == "train")
    print(f"{c:3d} {tr.sum():5d} {((lab == c) & (S == 'validation')).sum():4d} {((lab == c) & (S == 'test')).sum():4d}  {Y[tr].mean():.2f}")
np.save(os.path.join(CACHE, "groups.npy"), lab[S == "train"])
np.save(os.path.join(CACHE, "groups_val.npy"), lab[S == "validation"])
np.save(os.path.join(CACHE, "groups_test.npy"), lab[S == "test"])
pm = np.array([Y[(lab == c) & (S == "train")].mean() for c in range(K)])
print(f"label balance across groups: mean |P(mask)-0.5| = {np.abs(pm - 0.5).mean():.3f}")
