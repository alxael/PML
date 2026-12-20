"""Print a compact table of finished runs and plot learning curves.

usage: python src/report.py <prefix> [--plot]
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import ROOT

RES = os.path.join(ROOT, "results")


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    df = pd.read_csv(os.path.join(RES, "runs.csv"))
    df = df[df["name"].str.startswith(prefix)].drop(columns=["config"])
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    if "--plot" in sys.argv:
        names = df["name"].tolist()
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for i, n in enumerate(names):
            c = f"C{i % 10}"
            d = pd.read_csv(os.path.join(RES, "data", f"{n}.csv"))
            ax[0].plot(d["epoch"], d["train_loss"], c, ls="--", lw=1)
            ax[0].plot(d["epoch"], d["val_loss"], c, label=n)
            ax[1].plot(d["epoch"], d["train_acc"], c, ls="--", lw=1)
            ax[1].plot(d["epoch"], d["val_acc"], c, label=n)
        ax[0].set_title("loss (dashed = train)")
        ax[1].set_title("accuracy (dashed = train)")
        ax[1].set_ylim(0.5, 1.0)
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        out = os.path.join(ROOT, "images", f"curves_{prefix or 'all'}.png")
        fig.savefig(out, dpi=100)
        print("saved", out)


if __name__ == "__main__":
    main()
