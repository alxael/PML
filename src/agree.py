"""Pairwise test-label disagreement between prediction sets (label-free sanity check)."""
import os
import sys

import numpy as np

from data import ROOT

P = os.path.join(ROOT, "results", "preds")
sets = {}
for spec in sys.argv[1:]:
    name, runs = spec.split("=")
    sets[name] = np.mean([np.load(os.path.join(P, f"{r}_adabn_test.npy")) for r in runs.split(",")], 0) > 0.5
names = list(sets)
print(" " * 12 + "".join(f"{n:>12s}" for n in names))
for a in names:
    print(f"{a:12s}" + "".join(f"{(sets[a] != sets[b]).mean():12.3f}" for b in names))
