"""Average predicted probabilities of several runs; report validation accuracy and write a submission CSV.

usage: python src/ensemble.py --runs a,b,c [--kind last] [--out sub.csv]
For --trainval runs (no val preds) pass them via --test_only.
"""
import argparse
import os

import numpy as np
import pandas as pd

from data import ROOT, load_split

PRED = os.path.join(ROOT, "results", "preds")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="")
    p.add_argument("--test_only", default="")
    p.add_argument("--kind", default="last")
    p.add_argument("--out", default="")
    a = p.parse_args()
    runs = [r for r in a.runs.split(",") if r]
    test_only = [r for r in a.test_only.split(",") if r]
    _, yva, _ = load_split("validation")
    names_te, _, _ = load_split("test")

    if runs:
        V = np.stack([np.load(os.path.join(PRED, f"{r}_{a.kind}_val.npy")) for r in runs])
        for r, v in zip(runs, V):
            print(f"{r:40s} val={((v > 0.5) == yva).mean():.4f}")
        m = V.mean(0)
        print(f"{'MEAN-ENSEMBLE':40s} val={((m > 0.5) == yva).mean():.4f}  (n={len(runs)})")
    if a.out:
        T = np.stack([np.load(os.path.join(PRED, f"{r}_{a.kind}_test.npy")) for r in runs + test_only])
        lab = (T.mean(0) > 0.5).astype(int)
        os.makedirs(os.path.join(ROOT, "results", "submissions"), exist_ok=True)
        out = os.path.join(ROOT, "results", "submissions", a.out)
        pd.DataFrame({"name": names_te, "label": lab}).to_csv(out, index=False)
        print(f"wrote {out}: {len(lab)} rows, frac(1)={lab.mean():.3f}")


if __name__ == "__main__":
    main()
