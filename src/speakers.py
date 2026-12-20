"""Unsupervised 'speaker' clustering of all clips; check how train/validation/test spread over clusters."""
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from baseline_classic import mfcc_stats
from data import CACHE, load_split
from explore import ltas

feats, split = [], []
for s in ["train", "validation", "test"]:
    _, y, x = load_split(s)
    feats.append(np.concatenate([mfcc_stats(x), ltas(x)[:, ::2]], 1))
    split += [s] * len(x)
F = StandardScaler().fit_transform(np.concatenate(feats))
Z = PCA(40, random_state=0).fit_transform(F)
split = np.array(split)

for k in [16, 32, 48]:
    lab = KMeans(k, n_init=4, random_state=0).fit_predict(Z)
    # purity: fraction of test clips that sit in clusters that are >= 90% test
    comp = np.array([[np.sum((lab == c) & (split == s)) for s in ["train", "validation", "test"]] for c in range(k)])
    frac_test = comp[:, 2] / comp.sum(1)
    pure_test = comp[frac_test >= 0.9, 2].sum() / comp[:, 2].sum()
    pure_train = comp[frac_test <= 0.1, 0].sum() / comp[:, 0].sum()
    print(f"k={k}: test clips in >=90%-test clusters: {pure_test:.3f}; train clips in <=10%-test clusters: {pure_train:.3f}")
    if k == 32:
        np.save(os.path.join(CACHE, "clusters32.npy"), lab)
        for c in np.argsort(-frac_test):
            print(f"   cluster {c:2d}: train={comp[c, 0]:4d} val={comp[c, 1]:3d} test={comp[c, 2]:4d}  test-frac={frac_test[c]:.2f}")
