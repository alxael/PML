"""Step 02: classical baselines on hand-crafted spectral statistics."""
import time

import librosa
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import load_split
from explore import ltas


def mfcc_stats(x):
    xf = x.astype(np.float32) / 32768.0
    m = librosa.feature.mfcc(y=xf, sr=16000, n_mfcc=20, n_fft=512, hop_length=160, n_mels=64, fmin=0)
    return np.concatenate([m.mean(-1), m.std(-1)], axis=1)


def main():
    _, ytr, xtr = load_split("train")
    _, yva, xva = load_split("validation")
    t = time.time()
    feats = {
        "mfcc_mean13": (lambda x: mfcc_stats(x)[:, :13]),
        "mfcc_mean_std20": mfcc_stats,
        "ltas257": ltas,
    }
    F = {k: (f(xtr), f(xva)) for k, f in feats.items()}
    F["ltas+mfcc"] = tuple(np.concatenate([F["ltas257"][i], F["mfcc_mean_std20"][i]], 1) for i in range(2))
    print(f"features in {time.time() - t:.1f}s")

    print(f"majority class (1) val acc: {(yva == 1).mean():.4f}")
    for name, (a, b) in F.items():
        for cname, clf in [
            ("logreg", LogisticRegression(C=1.0, max_iter=5000)),
            ("svm_rbf", SVC(C=10, gamma="scale")),
        ]:
            if cname == "svm_rbf" and name == "mfcc_mean13":
                continue
            p = make_pipeline(StandardScaler(), clf).fit(a, ytr)
            print(f"{name:16s} {cname:8s} train={p.score(a, ytr):.4f} val={p.score(b, yva):.4f}")


if __name__ == "__main__":
    main()
