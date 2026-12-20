"""Single-feature AUCs train vs test to locate the shift precisely."""
import numpy as np
from sklearn.metrics import roc_auc_score

from baseline_classic import mfcc_stats
from data import load_split
from explore import ltas

_, ytr, xtr = load_split("train")
_, _, xte = load_split("test")
f = np.fft.rfftfreq(512, 1 / 16000)
names = [f"ltas_{v:.0f}Hz" for v in f] + [f"mfcc_mean{i}" for i in range(20)] + [f"mfcc_std{i}" for i in range(20)]
A = np.concatenate([ltas(xtr), mfcc_stats(xtr)], 1)
B = np.concatenate([ltas(xte), mfcc_stats(xte)], 1)
t = np.r_[np.zeros(len(A)), np.ones(len(B))]
auc = np.array([roc_auc_score(t, np.r_[A[:, j], B[:, j]]) for j in range(A.shape[1])])
dev = np.abs(auc - 0.5)
order = np.argsort(-dev)[:20]
print("top single features (train vs test):")
for j in order:
    m_auc = roc_auc_score(ytr, A[:, j])
    print(f"  {names[j]:16s} AUC={auc[j]:.3f}   (train mask-vs-nomask AUC of same feature: {m_auc:.3f})")

# finer: 2048-point LTAS around 3-5 kHz
def ltas_fine(x, nfft=2048, hop=512):
    x = x.astype(np.float32) / 32768.0
    w = np.hanning(nfft).astype(np.float32)
    n = 1 + (x.shape[1] - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    out = np.zeros((x.shape[0], nfft // 2 + 1), dtype=np.float32)
    for s in range(0, len(x), 250):
        p = np.abs(np.fft.rfft(x[s : s + 250][:, idx] * w, axis=-1)) ** 2
        out[s : s + 250] = 10 * np.log10(p.mean(1) + 1e-12)
    return out

ff = np.fft.rfftfreq(2048, 1 / 16000)
Af, Bf = ltas_fine(xtr), ltas_fine(xte)
aucf = np.array([roc_auc_score(t, np.r_[Af[:, j], Bf[:, j]]) for j in range(Af.shape[1])])
top = np.argsort(-np.abs(aucf - 0.5))[:10]
print("top fine-resolution bins:", [(round(ff[j]), round(aucf[j], 3)) for j in top])
