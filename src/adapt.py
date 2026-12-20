"""Test-time adaptation diagnostics: AdaBN (BatchNorm statistics re-estimated on the target split).

usage: python src/adapt.py --runs a,b [--ckpt last]
Prints val accuracy and the test predicted mask rate (overall and per F0 band), with and without AdaBN,
and saves *_adabn_{val,test}.npy predictions.
"""
import argparse
import copy
import os

import numpy as np
import torch
import torch.nn as nn

from data import CACHE, ROOT
from evaluate import load_run
from train import predict

PRED = os.path.join(ROOT, "results", "preds")
BANDS = [(0, 100), (100, 130), (130, 165), (165, 210), (210, 1000)]


@torch.no_grad()
def adabn(model, fe, X, bs=100):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None
    m.train()
    perm = torch.randperm(len(X), device=X.device)
    for i in range(0, len(X), bs):
        m(fe(X[perm[i : i + bs]]))
    m.eval()
    return m


def band_rates(p, f0):
    return " ".join(f"{(p[(f0 >= lo) & (f0 < hi)] > 0.5).mean():.2f}" for lo, hi in BANDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ckpt", default="last")
    a = ap.parse_args()
    dev = torch.device("cuda")
    f0t = np.load(os.path.join(CACHE, "test_f0.npy"))
    print("test mask-rate per F0 band:", BANDS)
    for name in a.runs.split(","):
        cfg, fe, model, (Xva, yva, Xte) = load_run(name, a.ckpt, dev)
        pv = torch.sigmoid(predict(model, fe, Xva, 1, bs=100)).cpu().numpy()
        pt = torch.sigmoid(predict(model, fe, Xte, 1, bs=100)).cpu().numpy()
        mv, mt = adabn(model, fe, Xva), adabn(model, fe, Xte)
        pva = torch.sigmoid(predict(mv, fe, Xva, 1, bs=100)).cpu().numpy()
        pta = torch.sigmoid(predict(mt, fe, Xte, 1, bs=100)).cpu().numpy()
        np.save(os.path.join(PRED, f"{name}_adabn_val.npy"), pva)
        np.save(os.path.join(PRED, f"{name}_adabn_test.npy"), pta)
        print(f"{name:22s} plain: val={((pv > .5) == yva).mean():.3f} test rate={(pt > .5).mean():.3f} bands[{band_rates(pt, f0t)}]")
        print(f"{'':22s} adabn: val={((pva > .5) == yva).mean():.3f} test rate={(pta > .5).mean():.3f} bands[{band_rates(pta, f0t)}]", flush=True)


if __name__ == "__main__":
    main()
