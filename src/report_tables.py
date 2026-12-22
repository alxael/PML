"""Generate the LaTeX tables and figures used in report/report.tex from saved predictions and logs.

Metrics are computed on the official validation set (class 1 = mask is the positive class) from the
final-epoch predictions (`*_last_val.npy`), i.e. without selecting the best epoch on validation.
usage: python src/report_tables.py   ->  report/tables/*.tex, report/figures/*.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from data import CACHE, ROOT, load_split
from train import build_sets, get_args

RES = os.path.join(ROOT, "results")
PRED = os.path.join(RES, "preds")
TAB = os.path.join(ROOT, "report", "tables")
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

_, YVA, _ = load_split("validation")
UNSEEN = np.isin(np.load(os.path.join(CACHE, "groups_spk32_val.npy")), [5, 10, 22, 24, 31])
RUNS = pd.read_csv(os.path.join(RES, "runs.csv")).drop_duplicates("name", keep="last").set_index("name")

# development runs on the official validation set, in chronological order: name -> description
DEV = [
    ("e03_tiny", "TinyCNN, constant LR, no aug."),
    ("e04_tiny_cos", "TinyCNN + cosine LR"),
    ("e04_vgg_gap", "VGG (1.17M), GAP head"),
    ("e04_vgg_freq", "VGG, frequency-preserving head"),
    ("e04_res_gap", "ResNet-18-like (2.8M)"),
    ("e05_vgg_roll", "VGG + time roll"),
    ("e05_vgg_spec", "VGG + SpecAugment"),
    ("e05_vgg_mix", "VGG + mixup 0.4"),
    ("e05_vgg_wd", "VGG + weight decay 0.05"),
    ("e05_vgg_all", "VGG + roll + SpecAug + mixup"),
    ("e06_roll_s1", "VGG + roll (seed 1)"),
    ("e06_roll_s2", "VGG + roll (seed 2)"),
    ("e06_roll_ema", "VGG + roll + EMA 0.999"),
    ("e06_roll_mix", "VGG + roll + mixup (40 ep)"),
    ("e06_roll_mix_80", "VGG + roll + mixup (80 ep)"),
    ("e07_R", "R = roll + mixup + wd 0.05 (80 ep)"),
    ("e07_R_cutmix", "R + time-cutmix"),
    ("e09_R_vtlp15", "R + band-limited VTLP 15\\%"),
    ("e12_R_spec", "R + SpecAugment"),
]
HP = [
    ("hp_lr3e-4", "lr", "3e-4"), ("e06_roll_mix", "lr", "1e-3 (ref.)"), ("hp_lr3e-3", "lr", "3e-3"), ("hp_lr1e-2", "lr", "1e-2"),
    ("hp_bs32", "batch size", "32"), ("e06_roll_mix", "batch size", "64 (ref.)"), ("hp_bs128", "batch size", "128"),
    ("e06_roll_mix", "label smoothing", "0 (ref.)"), ("hp_ls0.1", "label smoothing", "0.1"),
    ("e06_roll_mix", "dropout", "0.3 (ref.)"), ("hp_drop0.5", "dropout", "0.5"),
]


def m(p, y=YVA, mask=None):
    if mask is not None:
        p, y = p[mask], y[mask]
    pr = (p > 0.5).astype(int)
    return accuracy_score(y, pr), precision_score(y, pr, zero_division=0), recall_score(y, pr, zero_division=0), f1_score(y, pr, zero_division=0)


def load(name, kind="last"):
    f = os.path.join(PRED, f"{name}_{kind}_val.npy")
    return np.load(f) if os.path.exists(f) else None


def logloss(p, y=YVA):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def write(name, lines):
    with open(os.path.join(TAB, name), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def fmt(v):
    return f"{v:.3f}"


def table_classic():
    df = pd.read_csv(os.path.join(RES, "classic_metrics.csv"))
    best = df.groupby("model")["accuracy"].transform("max") == df["accuracy"]
    lines = []
    for (_, r), b in zip(df.iterrows(), best):
        cells = [fmt(r[c]) for c in ["train_acc", "accuracy", "precision", "recall", "f1"]]
        if b:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        lines.append(f"{r['model']} & {r['config']} & " + " & ".join(cells) + " \\\\")
    write("classic.tex", lines)
    # heat-map of the SVM grid
    s = df[df["model"] == "SVM-RBF"].copy()
    s["C"] = s["config"].str.extract(r"C=([\d.]+)").astype(float)
    s["g"] = s["config"].str.extract(r"gamma=([\d.]+)").astype(float)
    piv = s.pivot(index="C", columns="g", values="accuracy")
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    im = ax.imshow(piv.values, cmap="viridis")
    ax.set_xticks(range(len(piv.columns)), [f"{v}/d" for v in piv.columns])
    ax.set_yticks(range(len(piv.index)), [str(v) for v in piv.index])
    ax.set_xlabel(r"$\gamma$ (d = feature dim.)")
    ax.set_ylabel("C")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", color="w", fontsize=9)
    fig.colorbar(im, ax=ax, label="val accuracy")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "svm_grid.png"), dpi=150)


def table_dev():
    lines, bars = [], []
    for name, desc in DEV:
        p = load(name)
        if p is None or name not in RUNS.index:
            continue
        r = RUNS.loc[name]
        cfg = json.loads(r["config"])
        a, pr, rc, f = m(p)
        lines.append(f"{desc} & {r['params_M']:.2f} & {cfg['epochs']} & {fmt(r['last_train_acc'])} & {fmt(a)} & {fmt(pr)} & {fmt(rc)} & {fmt(f)} & {logloss(p):.3f} \\\\")
        bars.append((name, desc, a, f))
    write("dev.tex", lines)
    return bars


def table_hp():
    lines, prev = [], None
    for name, factor, val in HP:
        p = load(name)
        if p is None:
            lines.append(f"{factor} & {val} & \\multicolumn{{5}}{{c}}{{(not run)}} \\\\")
            continue
        a, pr, rc, f = m(p)
        if prev is not None and factor != prev:
            lines.append("\\midrule")
        prev = factor
        lines.append(f"{factor} & {val} & {fmt(a)} & {fmt(pr)} & {fmt(rc)} & {fmt(f)} & {logloss(p):.3f} \\\\")
    write("hp.tex", lines)
    # learning-rate figure: validation accuracy per epoch
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for name, lab in [("hp_lr3e-4", "lr 3e-4"), ("e06_roll_mix", "lr 1e-3"), ("hp_lr3e-3", "lr 3e-3"), ("hp_lr1e-2", "lr 1e-2")]:
        f = os.path.join(RES, "data", f"{name}.csv")
        if os.path.exists(f):
            d = pd.read_csv(f)
            ax[0].plot(d["epoch"], d["val_acc"], label=lab)
            ax[1].plot(d["epoch"], d["val_loss"], label=lab)
    ax[0].set_ylabel("validation accuracy")
    ax[1].set_ylabel("validation BCE loss")
    for a_ in ax:
        a_.set_xlabel("epoch")
        a_.legend(fontsize=8)
    ax[1].set_ylim(0.2, 1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lr_sweep.png"), dpi=150)


def table_adapt():
    rows = [
        ("e06_roll_mix_80", "VGG + roll + mixup (80 ep)"), ("e07_R", "recipe R"), ("e12_R_spec", "R + SpecAugment"),
        ("p_R", "R + self-training (round 1)"), ("p_R_s1", "R + self-training, seed 1"), ("p_wide", "wide VGG + self-training"),
    ]
    lines = []
    for name, desc in rows:
        for kind, kd in [("last", "plain"), ("adabn", "AdaBN")]:
            p = load(name, kind)
            if p is None:
                continue
            a, pr, rc, f = m(p)
            lines.append(f"{desc} & {kd} & {fmt(a)} & {fmt(pr)} & {fmt(rc)} & {fmt(f)} & {fmt(m(p, mask=~UNSEEN)[0])} & {fmt(m(p, mask=UNSEEN)[0])} \\\\")
    lines.append("\\midrule")
    ens = {
        "Ensemble of 6 supervised models": ["e06_roll_mix_80", "e07_R", "e09_R_vtlp15", "e05_vgg_roll", "e05_vgg_wd", "e07_R_cutmix"],
        "Ensemble of 2 self-trained models": ["p_R", "p_R_s1"],
    }
    best = None
    for desc, members in ens.items():
        for kind, kd in [("last", "plain"), ("adabn", "AdaBN")]:
            p = np.mean([load(r, kind) for r in members], 0)
            a, pr, rc, f = m(p)
            lines.append(f"{desc} & {kd} & {fmt(a)} & {fmt(pr)} & {fmt(rc)} & {fmt(f)} & {fmt(m(p, mask=~UNSEEN)[0])} & {fmt(m(p, mask=UNSEEN)[0])} \\\\")
            if best is None or a > best[0]:
                best = (a, p, f"{desc} ({kd})")
    write("adapt.tex", lines)
    cm = confusion_matrix(YVA, (best[1] > 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1], ["no mask", "mask"])
    ax.set_yticks([0, 1], ["no mask", "mask"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"val acc {best[0]:.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "confusion.png"), dpi=150)


def table_proxy():
    rows = [("s_roll40", "VGG + roll, 40 ep"), ("s_R", "recipe R"), ("s_R_spec", "R + SpecAugment"),
            ("s_R_vtlp25", "R + VTLP 25\\%"), ("s_R_wav1d", "R, raw-waveform 1-D CNN")]
    lines = []
    for name, desc in rows:
        if name not in RUNS.index:
            continue
        args = get_args(["--name", name])
        vars(args).update(json.loads(RUNS.loc[name, "config"]))
        _, _, _, y, _ = build_sets(args)
        p = load(name)
        a, pr, rc, f = m(p, y=y)
        lines.append(f"{desc} & {fmt(a)} & {fmt(pr)} & {fmt(rc)} & {fmt(f)} & {logloss(p, y):.3f} \\\\")
    write("proxy.tex", lines)


def fig_models(bars, classic):
    names = [b[1] for b in bars]
    acc = [b[2] for b in bars]
    f1 = [b[3] for b in bars]
    names = classic["label"].tolist() + names
    acc = classic["accuracy"].tolist() + acc
    f1 = classic["f1"].tolist() + f1
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(names) + 1))
    ax.barh(y - 0.2, acc, height=0.4, label="accuracy")
    ax.barh(y + 0.2, f1, height=0.4, label="F1 (mask)")
    ax.set_yticks(y, [n.replace("\\%", "%") for n in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 0.95)
    ax.set_xlabel("validation score")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "models_bar.png"), dpi=150)


def main():
    table_classic()
    bars = table_dev()
    table_hp()
    table_adapt()
    table_proxy()
    df = pd.read_csv(os.path.join(RES, "classic_metrics.csv"))
    best = df.loc[df.groupby("model")["accuracy"].idxmax()].copy()
    best["label"] = best["model"] + " (" + best["config"] + ")"
    fig_models(bars, best)
    print("tables:", sorted(os.listdir(TAB)))
    print("figures:", sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()
