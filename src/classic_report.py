"""Classical models for the report: hyperparameter grids for logistic regression, k-NN, RBF-SVM and
gradient boosting on clip-level spectral statistics (LTAS 257 bins + MFCC mean/std 40 dims).
Writes results/classic_metrics.csv (accuracy, precision, recall, F1 on the validation set, class 1 = mask)
and saves validation probabilities of the best configuration of every model family to results/preds/.
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from baseline_classic import mfcc_stats
from data import ROOT, load_split
from explore import ltas


def metrics(y, pred):
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred)}


def main():
    _, ytr, xtr = load_split("train")
    _, yva, xva = load_split("validation")
    # clip-level features: long-term average spectrum + MFCC statistics (see steps/02)
    Ftr = np.concatenate([ltas(xtr), mfcc_stats(xtr)], 1)
    Fva = np.concatenate([ltas(xva), mfcc_stats(xva)], 1)
    d = Ftr.shape[1]

    grid = []
    for C in [0.01, 0.1, 1, 10]:
        grid.append(("LogReg", f"C={C}", LogisticRegression(C=C, max_iter=5000)))
    for k in [1, 5, 15, 51]:
        grid.append(("k-NN", f"k={k}", KNeighborsClassifier(n_neighbors=k)))
    for C in [1, 10, 100]:
        for g in [0.3, 1.0, 3.0]:
            grid.append(("SVM-RBF", f"C={C}, gamma={g}/d", SVC(C=C, gamma=g / d, probability=False)))
    for lr in [0.05, 0.1]:
        grid.append(("GBDT", f"lr={lr}, 300 trees", HistGradientBoostingClassifier(learning_rate=lr, max_iter=300)))

    rows, best = [], {}
    for fam, cfg, clf in grid:
        t = time.time()
        # every model sees standardised features; the scaler is fitted on train only
        p = make_pipeline(StandardScaler(), clf).fit(Ftr, ytr)
        pred = p.predict(Fva)
        m = {"model": fam, "config": cfg, "train_acc": p.score(Ftr, ytr), **metrics(yva, pred), "fit_s": time.time() - t}
        rows.append(m)
        print(f"{fam:8s} {cfg:22s} train={m['train_acc']:.3f} val acc={m['accuracy']:.3f} P={m['precision']:.3f} "
              f"R={m['recall']:.3f} F1={m['f1']:.3f}", flush=True)
        if fam not in best or m["accuracy"] > best[fam][0]:
            best[fam] = (m["accuracy"], pred)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "classic_metrics.csv"), index=False)
    for fam, (_, pred) in best.items():
        np.save(os.path.join(ROOT, "results", "preds", f"classic_{fam.replace('-', '').lower()}_last_val.npy"), pred.astype(float))


if __name__ == "__main__":
    main()
