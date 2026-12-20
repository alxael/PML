"""Compare predicted class balance on validation vs test for saved predictions."""
import glob
import os

import numpy as np

from data import ROOT, load_split

_, yva, _ = load_split("validation")
P = os.path.join(ROOT, "results", "preds")
print(f"true val frac(1)={yva.mean():.3f}")
for f in sorted(glob.glob(os.path.join(P, "*_last_val.npy"))):
    n = os.path.basename(f)[: -len("_last_val.npy")]
    tf = os.path.join(P, f"{n}_last_test.npy")
    if not os.path.exists(tf) or n.startswith("tmp"):
        continue
    v, t = np.load(f), np.load(tf)
    print(f"{n:22s} val pred frac(1)={(v > 0.5).mean():.3f} acc={((v > 0.5) == yva).mean():.3f} | "
          f"test pred frac(1)={(t > 0.5).mean():.3f}  mean p={t.mean():.3f} conf(>.9|<.1)={((t > .9) | (t < .1)).mean():.3f} vs val {((v > .9) | (v < .1)).mean():.3f}")
