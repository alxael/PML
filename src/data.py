"""Loading of the raw waveforms into compact int16 caches (one array per split)."""
import os

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(ROOT, "results", "cache")
SR = 16000
N = 16000


def read_meta(split):
    path = os.path.join(DATA, f"{split}.txt")
    if split == "test":
        df = pd.read_csv(path, header=None, names=["name"])
        df["label"] = -1
    else:
        df = pd.read_csv(path, header=None, names=["name", "label"])
    return df


def _build(split):
    df = read_meta(split)
    out = np.zeros((len(df), N), dtype=np.int16)
    for i, name in enumerate(df["name"]):
        x, sr = sf.read(os.path.join(DATA, split, split, name), dtype="int16")
        assert sr == SR
        x = x[:N]
        out[i, : len(x)] = x
    return df, out


def load_split(split):
    """Returns (names, labels, int16 waveforms [n, 16000]) in the order of the metadata file."""
    os.makedirs(CACHE, exist_ok=True)
    wav_path = os.path.join(CACHE, f"{split}_wav.npy")
    names_path = os.path.join(CACHE, f"{split}_names.npy")
    df = read_meta(split)
    if os.path.exists(wav_path) and os.path.exists(names_path):
        names = np.load(names_path, allow_pickle=True)
        if len(names) == len(df) and (names == df["name"].values).all():
            return df["name"].values, df["label"].values.astype(np.int64), np.load(wav_path)
    df, wav = _build(split)
    np.save(wav_path, wav)
    np.save(names_path, df["name"].values.astype(object))
    return df["name"].values, df["label"].values.astype(np.int64), wav


if __name__ == "__main__":
    for s in ["train", "validation", "test"]:
        names, labels, wav = load_split(s)
        print(s, wav.shape, wav.dtype, "labels:", np.bincount(labels[labels >= 0]) if (labels >= 0).any() else "-")
