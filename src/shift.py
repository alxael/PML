"""What differs between train and test? Per-band LTAS effect sizes + noise floor + figure."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import ROOT, load_split
from explore import frame_rms_db, ltas

L, R, Y = {}, {}, {}
for s in ["train", "validation", "test"]:
    _, y, x = load_split(s)
    L[s], Y[s] = ltas(x), y
    fr = frame_rms_db(x)
    R[s] = (np.sort(fr, 1)[:, : fr.shape[1] // 10].mean(1), fr.max(1))
f = np.fft.rfftfreq(512, 1 / 16000)

for s in ["validation", "test"]:
    d = (L[s].mean(0) - L["train"].mean(0)) / L["train"].std(0)
    print(f"--- {s} vs train: LTAS effect size per band")
    for lo, hi in [(0, 50), (50, 300), (300, 1000), (1000, 2000), (2000, 3500), (3500, 4500), (4500, 6000), (6000, 7500), (7500, 8001)]:
        sel = (f >= lo) & (f < hi)
        print(f"  {lo:>4}-{hi:<4} Hz: d={d[sel].mean():+.3f}  delta={np.mean(L[s].mean(0)[sel] - L['train'].mean(0)[sel]):+.2f} dB")
    print(f"  noise floor (quietest 10% frames) {R[s][0].mean():.1f} dB vs train {R['train'][0].mean():.1f};"
          f" loudest frame {R[s][1].mean():.1f} vs {R['train'][1].mean():.1f}")

fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
for s, c in [("train", "C0"), ("validation", "C1"), ("test", "C2")]:
    ax[0].plot(f, L[s].mean(0), c, label=s)
ax[0].legend()
ax[0].set_ylabel("LTAS dB")
for s, c in [("validation", "C1"), ("test", "C2")]:
    ax[1].plot(f, (L[s].mean(0) - L["train"].mean(0)) / L["train"].std(0), c, label=f"{s} - train")
ax[1].plot(f, (L["train"][Y["train"] == 1].mean(0) - L["train"][Y["train"] == 0].mean(0)) / L["train"].std(0), "k--", lw=1, label="mask - no mask (train)")
ax[1].axhline(0, color="k", lw=0.5)
ax[1].legend()
ax[1].set_ylabel("effect size")
ax[1].set_xlabel("Hz")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "images", "ltas_splits.png"), dpi=110)
