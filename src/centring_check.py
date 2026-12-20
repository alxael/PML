"""Does per-speaker-cluster logit centring help on unseen speakers?
Shift for each SSL cluster = median logit over all unlabeled clips (val+test) of that cluster.
Evaluated on the 83 validation clips in test-only clusters and on all validation."""
import os
import sys

import numpy as np

from data import CACHE, ROOT, load_split

K = int(sys.argv[2]) if len(sys.argv) > 2 else 32
TEST_SPK = [5, 10, 22, 24, 31]
lab = np.load(os.path.join(CACHE, f"spk_clusters_{K}.npy"))
gv, gt = lab[8000:9000], lab[9000:]
_, yva, _ = load_split("validation")
unseen = np.isin(np.load(os.path.join(CACHE, "groups_spk32_val.npy")), TEST_SPK)
P = os.path.join(ROOT, "results", "preds")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
kind = sys.argv[1] if len(sys.argv) > 1 else "last"
for r in ["e06_roll_mix_80", "e07_R", "e09_R_vtlp15", "e05_vgg_roll", "e05_vgg_wd"]:
    fv, ft = os.path.join(P, f"{r}_{kind}_val.npy"), os.path.join(P, f"{r}_{kind}_test.npy")
    if not (os.path.exists(fv) and os.path.exists(ft)):
        continue
    zv, zt = lg(np.load(fv)), lg(np.load(ft))
    zc = zv.copy()
    for c in np.unique(gv):
        allz = np.concatenate([zv[gv == c], zt[gt == c]])
        zc[gv == c] -= np.median(allz)
    for name, z in [("plain", zv), ("centred", zc)]:
        a = (z > 0) == yva
        print(f"{r:16s} {kind:5s} {name:8s} unseen={a[unseen].mean():.3f} seen={a[~unseen].mean():.3f} all={a.mean():.3f}")
