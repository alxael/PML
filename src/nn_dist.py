"""Nearest-neighbour distances: val->train and test->train vs train->train (leave-one-out)."""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from baseline_classic import mfcc_stats
from data import load_split
from explore import ltas

F = {}
for s in ["train", "validation", "test"]:
    _, y, x = load_split(s)
    F[s] = np.concatenate([mfcc_stats(x), ltas(x)[:, 2:120:2]], 1)
sc = StandardScaler().fit(F["train"])
G = {k: sc.transform(v) for k, v in F.items()}
nn = NearestNeighbors(n_neighbors=2).fit(G["train"])
d_tr = nn.kneighbors(G["train"])[0][:, 1]
d_va = nn.kneighbors(G["validation"])[0][:, 0]
d_te = nn.kneighbors(G["test"])[0][:, 0]
for n, d in [("train->train (LOO)", d_tr), ("validation->train", d_va), ("test->train", d_te)]:
    print(f"{n:20s} median NN distance={np.median(d):.2f}  p90={np.percentile(d, 90):.2f}")
