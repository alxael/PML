"""Accuracy of saved validation predictions on the validation clips that belong to test-dominated
SSL speaker clusters (speakers essentially absent from train) vs the rest of validation."""
import glob
import os
import sys

import numpy as np

from data import CACHE, ROOT, load_split

TEST_SPK = [5, 10, 22, 24, 31]
_, yva, _ = load_split("validation")
g = np.load(os.path.join(CACHE, "groups_spk32_val.npy"))
unseen = np.isin(g, TEST_SPK)
kind = sys.argv[1] if len(sys.argv) > 1 else "last"
print(f"unseen-speaker val clips: {unseen.sum()} (P(mask)={yva[unseen].mean():.2f}); seen: {(~unseen).sum()}")
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results", "preds", f"*_{kind}_val.npy"))):
    n = os.path.basename(f)[: -len(f"_{kind}_val.npy")]
    if n.startswith(("h_", "tmp")):
        continue
    p = np.load(f)
    if p.shape != yva.shape:
        continue
    c = (p > 0.5) == yva
    rows.append((c[unseen].mean(), n, c[~unseen].mean(), c.mean(), (p[unseen] > 0.5).mean()))
for r in sorted(rows, reverse=True):
    print(f"{r[1]:22s} unseen={r[0]:.3f}  seen={r[2]:.3f}  all={r[3]:.3f}  pred mask rate on unseen={r[4]:.2f}")
