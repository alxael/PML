"""Build a class-balanced pseudo-label file from (ensemble) probability files of one split.

Within each F0 band the `frac` most confident clips are kept, half predicted 'mask' and half 'no mask'
(training data is ~50/50 in every band). Output: npy with 1.0 / 0.0 for kept clips, 0.5 for skipped,
to be used with `train.py --pseudo_test/--pseudo_val FILE --pseudo_thr 0.9`.

usage: python src/make_pseudo.py --split test --preds a_adabn_test.npy,b_adabn_test.npy --frac 0.5 --out pl_test.npy
"""
import argparse
import os

import numpy as np

from data import CACHE, ROOT

PRED = os.path.join(ROOT, "results", "preds")
BANDS = [(0, 100), (100, 130), (130, 165), (165, 210), (210, 1000)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--preds", required=True)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = np.mean([np.load(os.path.join(PRED, f)) for f in a.preds.split(",")], 0)
    f0 = np.load(os.path.join(CACHE, f"{a.split}_f0.npy"))
    f0 = np.where(np.isnan(f0), np.nanmedian(f0), f0)
    out = np.full(len(p), 0.5)
    for lo, hi in BANDS:
        idx = np.where((f0 >= lo) & (f0 < hi))[0]
        k = int(a.frac * len(idx) / 2)
        pos = idx[np.argsort(-p[idx])][:k]
        neg = idx[np.argsort(p[idx])][:k]
        pos, neg = pos[p[pos] > 0.5], neg[p[neg] < 0.5]
        out[pos], out[neg] = 1.0, 0.0
        print(f"band {lo}-{hi}: n={len(idx)} kept {len(pos)} mask + {len(neg)} no-mask; min conf pos={p[pos].min():.2f} max neg={p[neg].max():.2f}")
    np.save(os.path.join(PRED, a.out), out)
    print(f"saved {a.out}: kept {(out != 0.5).sum()} / {len(out)}")


if __name__ == "__main__":
    main()
