"""Re-evaluate saved checkpoints with test-time augmentation (circular shifts) and save val/test probabilities.

usage: python src/evaluate.py --runs a,b --tta 8 [--ckpt last]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from data import ROOT
from features import Frontend
from models import build
from train import build_sets, get_args, predict

RES = os.path.join(ROOT, "results")


def load_run(name, ckpt, dev, Xtr_full=None):
    """Rebuild front-end (fitted on the run's own training set) and model; returns (cfg, fe, model, sets)."""
    runs = pd.read_csv(os.path.join(RES, "runs.csv"))
    cfg = json.loads(runs[runs["name"] == name]["config"].iloc[-1])
    args = get_args(["--name", name])
    vars(args).update(cfg)
    xtr, ytr, xva, yva, xte = build_sets(args)
    g = lambda z: torch.from_numpy(z.astype(np.float32) / 32768.0).to(dev)
    fe = Frontend(cfg["fe"], cfg["n_fft"], cfg["win"] or None, cfg["hop"], cfg["n_mels"]).to(dev)
    Xtr = g(xtr)
    fe.fit(Xtr)
    n_freq = fe.raw(Xtr[:2]).shape[2]
    del Xtr
    widths = tuple(int(v) for v in cfg["widths"].split(","))
    depth = tuple(int(v) for v in cfg["depth"].split(","))
    model = build(cfg["model"], n_freq, widths=widths, depth=depth, head=cfg["head"], dropout=cfg["dropout"]).to(dev)
    sd = torch.load(os.path.join(RES, "models", f"{name}_{ckpt}.pt"), map_location=dev)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items() if k != "n_averaged"}
    model.load_state_dict(sd)
    model.eval()
    return cfg, fe, model, (g(xva), yva, g(xte))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--tta", type=int, default=8)
    p.add_argument("--ckpt", default="last")
    a = p.parse_args()
    dev = torch.device("cuda")
    for name in a.runs.split(","):
        cfg, fe, model, (Xva, yva, Xte) = load_run(name, a.ckpt, dev)
        accs = {}
        for t in sorted({1, a.tta}):
            pv = torch.sigmoid(predict(model, fe, Xva, t, bs=100)).cpu().numpy()
            accs[t] = ((pv > 0.5) == yva).mean()
        pt = torch.sigmoid(predict(model, fe, Xte, a.tta, bs=100)).cpu().numpy()
        np.save(os.path.join(RES, "preds", f"{name}_tta{a.tta}_val.npy"), pv)
        np.save(os.path.join(RES, "preds", f"{name}_tta{a.tta}_test.npy"), pt)
        print(f"{name:30s} " + " ".join(f"tta{t}={v:.4f}" for t, v in accs.items()), flush=True)


if __name__ == "__main__":
    main()
