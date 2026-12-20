"""Adversarial validation: can a classifier tell which split a clip comes from? (labels never used)"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

from baseline_classic import mfcc_stats
from data import load_split
from explore import ltas

X = {}
for s in ["train", "validation", "test"]:
    _, y, x = load_split(s)
    X[s] = np.concatenate([ltas(x), mfcc_stats(x)], 1)
    if s != "test":
        X[s + "_y"] = y


def auc(a, b, seed=0):
    rng = np.random.default_rng(seed)
    n = min(len(a), len(b))
    a, b = a[rng.permutation(len(a))[:n]], b[rng.permutation(len(b))[:n]]
    Z = np.concatenate([a, b])
    t = np.r_[np.zeros(n), np.ones(n)]
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=300), Z, t, cv=5, method="predict_proba")[:, 1]
    return roc_auc_score(t, p), p[n:]


print(f"train vs validation AUC = {auc(X['train'], X['validation'])[0]:.3f}")
a, _ = auc(X["train"], X["test"])
print(f"train vs test       AUC = {a:.3f}")
print(f"validation vs test  AUC = {auc(X['validation'], X['test'])[0]:.3f}")
# same analysis within classes of train (sanity: should be ~0.5 between random halves)
tr = X["train"]
idx = np.random.default_rng(1).permutation(len(tr))
print(f"train half A vs half B AUC = {auc(tr[idx[:4000]], tr[idx[4000:]])[0]:.3f}")
