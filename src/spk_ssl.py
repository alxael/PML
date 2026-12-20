"""Self-supervised (SimCLR-style) speaker embedding, trained from scratch on all clips (no labels).

Two random 0.5-s crops of the same 1-s clip are positives. The input is a log-mel restricted to
60-2000 Hz, where the mask has no measurable effect (EDA), so the embedding should capture the voice
(speaker) rather than the mask condition. Then KMeans on the embeddings and diagnostics:
- split purity (test speakers should form test-only clusters if speakers are disjoint)
- label balance of train clusters (each speaker recorded with and without mask -> ~0.5)
Saves results/cache/spk_emb.npy and spk_clusters_K.npy (order: train, validation, test).
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.cluster import KMeans

from data import CACHE, load_split

torch.manual_seed(0)
dev = "cuda"
xs, ys, ss = [], [], []
for s in ["train", "validation", "test"]:
    _, y, x = load_split(s)
    xs.append(x)
    ys.append(y)
    ss += [s] * len(x)
X = torch.from_numpy(np.concatenate(xs).astype(np.float32) / 32768.0).to(dev)
Y, S = np.concatenate(ys), np.array(ss)

mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=1024, hop_length=160, f_min=60, f_max=2000, n_mels=48).to(dev)


def feats(w):
    m = torch.log(mel(w) + 1e-6)
    return (m - m.mean(dim=(1, 2), keepdim=True)).unsqueeze(1)  # remove clip level only


class Enc(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        c = [1, 32, 64, 128, 128]
        L = []
        for i in range(4):
            L += [nn.Conv2d(c[i], c[i + 1], 3, padding=1, bias=False), nn.BatchNorm2d(c[i + 1]), nn.ReLU(), nn.MaxPool2d(2)]
        self.f = nn.Sequential(*L)
        self.proj = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, d))

    def embed(self, x):
        z = self.f(x)
        return torch.cat([z.mean(dim=(2, 3)), z.amax(dim=(2, 3))], 1)

    def forward(self, x):
        return self.proj(self.embed(x))


def crops(w, L=8000):
    B = w.shape[0]
    s = torch.randint(0, w.shape[1] - L + 1, (B, 1), device=w.device)
    idx = s + torch.arange(L, device=w.device)[None]
    g = 10 ** ((torch.rand(B, 1, device=w.device) - 0.5) * 0.3)
    return w.gather(1, idx) * g


enc = Enc().to(dev)
opt = torch.optim.AdamW(enc.parameters(), 1e-3, weight_decay=1e-4)
EPOCHS, BS, TAU = 60, 256, 0.1
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EPOCHS * (len(X) // BS))
for ep in range(EPOCHS):
    perm = torch.randperm(len(X), device=dev)
    tot = 0
    for b in range(len(X) // BS):
        w = X[perm[b * BS : (b + 1) * BS]]
        z1 = F.normalize(enc(feats(crops(w))), dim=1)
        z2 = F.normalize(enc(feats(crops(w))), dim=1)
        z = torch.cat([z1, z2])
        sim = z @ z.t() / TAU
        sim.fill_diagonal_(-1e9)
        tgt = torch.cat([torch.arange(BS, 2 * BS), torch.arange(0, BS)]).to(dev)
        loss = F.cross_entropy(sim, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item()
    if ep % 10 == 9:
        print(f"epoch {ep + 1} loss {tot / (len(X) // BS):.3f}", flush=True)

enc.eval()
with torch.no_grad():
    E = torch.cat([F.normalize(enc.embed(feats(X[i : i + 500])), dim=1) for i in range(0, len(X), 500)]).cpu().numpy()
np.save(os.path.join(CACHE, "spk_emb.npy"), E)

for K in [16, 32, 64]:
    lab = KMeans(K, n_init=4, random_state=0).fit_predict(E)
    np.save(os.path.join(CACHE, f"spk_clusters_{K}.npy"), lab)
    comp = np.array([[np.sum((lab == c) & (S == s)) for s in ["train", "validation", "test"]] for c in range(K)])
    tf = comp[:, 2] / comp.sum(1)
    pure_test = comp[tf >= 0.9, 2].sum() / comp[:, 2].sum()
    pure_train = comp[tf <= 0.1, 0].sum() / comp[:, 0].sum()
    trm = S == "train"
    pm = np.array([Y[trm & (lab == c)].mean() if (trm & (lab == c)).sum() > 20 else np.nan for c in range(K)])
    print(f"K={K}: test clips in >=90%-test clusters {pure_test:.3f} | train clips in <=10%-test clusters {pure_train:.3f} "
          f"| train-cluster P(mask) mean |P-.5| {np.nanmean(np.abs(pm - .5)):.3f}, max {np.nanmax(np.abs(pm - .5)):.3f}")
