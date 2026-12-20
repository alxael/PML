"""Transductive post-processing of predicted probabilities (no labels used):
- 'global': shift all logits so the predicted mask rate equals the training prior (0.51)
- 'group' : per pseudo-speaker group, shift logits so each group's median logit is 0
Reports validation accuracy before/after and the test predicted mask rate (overall + per F0 band).

usage: python src/postproc.py --runs a,b --kind last
"""
import argparse
import os

import numpy as np

from data import CACHE, ROOT, load_split

PRED = os.path.join(ROOT, "results", "preds")
BANDS = [(0, 100), (100, 130), (130, 165), (165, 210), (210, 1000)]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def global_shift(p, rate=0.51):
    z = logit(p)
    return 1 / (1 + np.exp(-(z - np.quantile(z, 1 - rate))))


def group_center(p, g):
    z = logit(p).copy()
    for c in np.unique(g):
        z[g == c] -= np.median(z[g == c])
    return 1 / (1 + np.exp(-z))


def bands(p, f0):
    return " ".join(f"{(p[(f0 >= lo) & (f0 < hi)] > 0.5).mean():.2f}" for lo, hi in BANDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--kind", default="last")
    a = ap.parse_args()
    _, yva, _ = load_split("validation")
    gv, gt = np.load(os.path.join(CACHE, "groups_val.npy")), np.load(os.path.join(CACHE, "groups_test.npy"))
    f0t = np.load(os.path.join(CACHE, "test_f0.npy"))
    for r in a.runs.split(","):
        pv, pt = np.load(os.path.join(PRED, f"{r}_{a.kind}_val.npy")), np.load(os.path.join(PRED, f"{r}_{a.kind}_test.npy"))
        for name, fv, ft in [("plain", pv, pt), ("global", global_shift(pv), global_shift(pt)),
                             ("group", group_center(pv, gv), group_center(pt, gt))]:
            print(f"{r:22s} {name:6s} val={((fv > .5) == yva).mean():.3f}  test rate={(ft > .5).mean():.3f} bands[{bands(ft, f0t)}]")


if __name__ == "__main__":
    main()
