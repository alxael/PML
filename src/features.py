"""GPU front-ends (waveform -> normalised log spectrogram) and on-the-fly augmentations."""
import math

import torch
import torch.nn as nn
import torchaudio


class Frontend(nn.Module):
    """kind: 'mel' (log-mel) or 'stft' (log-power linear spectrogram). Output [B, 1, F, T]."""

    def __init__(self, kind="mel", n_fft=512, win=None, hop=160, n_mels=64, f_max=8000):
        super().__init__()
        self.kind = kind
        win = win or n_fft
        if kind == "mel":
            self.spec = torchaudio.transforms.MelSpectrogram(
                sample_rate=16000, n_fft=n_fft, win_length=win, hop_length=hop,
                f_min=0.0, f_max=f_max, n_mels=n_mels, power=2.0, norm="slaney", mel_scale="slaney")
            fb = self.spec.mel_scale.fb  # [n_freqs, n_mels]
            hz = torch.linspace(0, 8000, fb.shape[0])
            centers = hz[fb.argmax(0)]
        elif kind == "stft":
            self.spec = torchaudio.transforms.Spectrogram(n_fft=n_fft, win_length=win, hop_length=hop, power=2.0)
            centers = torch.linspace(0, 8000, n_fft // 2 + 1)
        elif kind == "raw":
            self.spec = None
            centers = torch.zeros(1)
        else:
            raise ValueError(kind)
        self.register_buffer("centers", centers.float())
        self.register_buffer("mean", torch.zeros(1))
        self.register_buffer("std", torch.ones(1))

    def raw(self, wav):
        if self.spec is None:
            return wav.float().unsqueeze(1)
        with torch.autocast("cuda", enabled=False):
            s = self.spec(wav.float())
            return (10.0 * torch.log10(s + 1e-10)).unsqueeze(1)

    @torch.no_grad()
    def fit(self, wav, bs=500, off=None):
        """Global per-frequency mean/std over the training set (keeps the per-clip spectral tilt)."""
        if self.spec is None:
            self.std = wav.float().std().reshape(1)
            return
        acc, acc2, n = 0.0, 0.0, 0
        for i in range(0, len(wav), bs):
            s = self.raw(wav[i : i + bs])
            if off is not None:
                s = s - off[i : i + bs, None, :, None]
            acc = acc + s.sum(dim=(0, 3), keepdim=True)
            acc2 = acc2 + (s**2).sum(dim=(0, 3), keepdim=True)
            n += s.shape[0] * s.shape[3]
        self.mean = (acc / n)[0:1]
        self.std = ((acc2 / n - self.mean**2).clamp_min(1e-6)).sqrt()

    def forward(self, wav, warp=0.0, f_lo=100.0, f_hi=3500.0, off=None):
        s = self.raw(wav)
        if off is not None:
            s = s - off[:, None, :, None]
        if warp > 0 and self.spec is not None:
            s = self.freq_warp(s, warp, f_lo, f_hi)
        return (s - self.mean) / self.std

    def freq_warp(self, s, a, f_lo, f_hi):
        """Per-clip VTLP-like warp f -> f_lo + alpha*(f - f_lo) inside [f_lo, f_hi], identity outside.
        Bins outside the band (incl. < f_lo and > f_hi, where the mask cues live) are untouched."""
        B, F = s.shape[0], s.shape[2]
        c = self.centers
        alpha = 1.0 + (torch.rand(B, 1, device=s.device) * 2 - 1) * a
        # source frequency for each output bin: inverse warp, piecewise linear so that f_hi stays fixed
        f_split = f_lo + (f_hi - f_lo) * 0.8
        out_split = f_lo + alpha * (f_split - f_lo)
        src = torch.where(c[None] <= out_split, f_lo + (c[None] - f_lo) / alpha,
                          f_split + (c[None] - out_split) * (f_hi - f_split) / (f_hi - out_split))
        inband = (c[None] > f_lo) & (c[None] < f_hi)
        src = torch.where(inband, src, c[None].expand(B, F))
        pos = torch.searchsorted(c.contiguous(), src.contiguous()).clamp(1, F - 1)
        lo_f, hi_f = c[pos - 1], c[pos]
        w = ((src - lo_f) / (hi_f - lo_f).clamp_min(1e-6)).clamp(0, 1)
        idx0 = (pos - 1)[:, None, :, None].expand(-1, 1, -1, s.shape[3])
        idx1 = pos[:, None, :, None].expand(-1, 1, -1, s.shape[3])
        w = w[:, None, :, None]
        return s.gather(2, idx0) * (1 - w) + s.gather(2, idx1) * w


def roll_batch(wav, max_shift):
    """Independent random circular shift per clip, in samples."""
    if max_shift <= 0:
        return wav
    B, N = wav.shape
    sh = torch.randint(-max_shift, max_shift + 1, (B, 1), device=wav.device)
    idx = (torch.arange(N, device=wav.device)[None, :] - sh) % N
    return wav.gather(1, idx)


def spec_augment(x, n_freq=2, freq_w=8, n_time=2, time_w=10):
    """Zero (= global mean after normalisation) masks along frequency and time. x: [B,1,F,T]."""
    B, _, F, T = x.shape
    dev = x.device
    mask = torch.zeros(B, 1, F, T, dtype=torch.bool, device=dev)
    fr = torch.arange(F, device=dev)[None, :]
    tr = torch.arange(T, device=dev)[None, :]
    for _ in range(n_freq):
        w = torch.randint(0, freq_w + 1, (B, 1), device=dev)
        s = (torch.rand(B, 1, device=dev) * (F - w)).long()
        mask |= ((fr >= s) & (fr < s + w))[:, None, :, None]
    for _ in range(n_time):
        w = torch.randint(0, time_w + 1, (B, 1), device=dev)
        s = (torch.rand(B, 1, device=dev) * (T - w)).long()
        mask |= ((tr >= s) & (tr < s + w))[:, None, None, :]
    return x.masked_fill(mask, 0.0)


def time_cutmix(wav, y, p, max_frac=0.5):
    """With prob p per clip, paste a random time segment (<= max_frac of the clip) from another clip; soft label by length."""
    if p <= 0:
        return wav, y
    B, N = wav.shape
    dev = wav.device
    apply = torch.rand(B, device=dev) < p
    perm = torch.randperm(B, device=dev)
    L = (torch.rand(B, device=dev) * max_frac * N).long()
    s = (torch.rand(B, device=dev) * (N - L)).long()
    t = torch.arange(N, device=dev)[None, :]
    m = (t >= s[:, None]) & (t < (s + L)[:, None]) & apply[:, None]
    frac = m.float().mean(1)
    return torch.where(m, wav[perm], wav), (1 - frac) * y + frac * y[perm]


def mixup(x, y, alpha):
    if alpha <= 0:
        return x, y
    lam = torch.distributions.Beta(alpha, alpha).sample((x.shape[0],)).to(x.device)
    lam = torch.maximum(lam, 1 - lam)
    perm = torch.randperm(x.shape[0], device=x.device)
    lx = lam.view(-1, *([1] * (x.dim() - 1)))
    return lx * x + (1 - lx) * x[perm], lam * y + (1 - lam) * y[perm]


def n_frames(hop, n=16000):
    return 1 + math.floor(n / hop)
