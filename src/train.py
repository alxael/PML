"""Config-driven GPU training. Whole dataset lives on the GPU; front-end + augmentation are batched on-device.

Example:
    python src/train.py --name e03_tiny --model tiny --epochs 30
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from data import ROOT, load_split
from features import Frontend, mixup, roll_batch, spec_augment, time_cutmix
from models import build

RES = os.path.join(ROOT, "results")


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    # data
    p.add_argument("--trainval", action="store_true", help="train on train+validation (no held-out eval)")
    p.add_argument("--pseudo_test", default="", help="npy of test probabilities used as pseudo-labels")
    p.add_argument("--pseudo_val", default="", help="npy of validation probabilities used as pseudo-labels (labels never used)")
    p.add_argument("--pseudo_thr", type=float, default=0.9)
    # front-end
    p.add_argument("--fe", default="mel", choices=["mel", "stft", "raw"])
    p.add_argument("--n_fft", type=int, default=512)
    p.add_argument("--win", type=int, default=0)
    p.add_argument("--hop", type=int, default=160)
    p.add_argument("--n_mels", type=int, default=64)
    # model
    p.add_argument("--model", default="tiny")
    p.add_argument("--widths", default="32,64,128,256")
    p.add_argument("--depth", default="2,2,2,2")
    p.add_argument("--head", default="gap", choices=["gap", "freq"])
    p.add_argument("--dropout", type=float, default=0.3)
    # optimisation
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--sched", default="none", choices=["none", "onecycle", "cosine"])
    p.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay, 0 = off")
    p.add_argument("--ls", type=float, default=0.0, help="label smoothing")
    # augmentation
    p.add_argument("--roll", type=int, default=0, help="max circular shift in samples")
    p.add_argument("--specaug", default="", help="n_freq,freq_w,n_time,time_w")
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--cutmix", type=float, default=0.0, help="prob. of pasting a time segment from another clip")
    p.add_argument("--vtlp", type=float, default=0.0, help="max relative frequency warp inside [100, 3500] Hz")
    p.add_argument("--holdout", default="", help="comma list of pseudo-speaker groups held out as validation")
    p.add_argument("--group_file", default="groups", help="results/cache/<name>.npy and <name>_val.npy")
    p.add_argument("--spknorm", type=int, default=0, help="subtract mean log-spectrum of SSL speaker cluster (K clusters)")
    p.add_argument("--tta", type=int, default=1, help="number of circular shifts averaged at eval")
    p.add_argument("--amp", action="store_true", help="fp16 autocast (slower on GTX 1660 Ti)")
    return p.parse_args(argv)


AMP = False


def build_sets(args, with_ids=False):
    """Training / evaluation / test int16 arrays according to --trainval, --holdout and pseudo-label options.
    with_ids: also return the global clip index (0..11999 in train, val, test order) of every row."""
    _, ytr, xtr = load_split("train")
    _, yva, xva = load_split("validation")
    _, _, xte = load_split("test")
    itr, iva = np.arange(len(xtr)), len(xtr) + np.arange(len(xva))
    ite = len(xtr) + len(xva) + np.arange(len(xte))
    if args.trainval:
        xtr, ytr, itr = np.concatenate([xtr, xva]), np.concatenate([ytr, yva]), np.concatenate([itr, iva])
    elif args.holdout:
        from data import CACHE
        hg = [int(v) for v in args.holdout.split(",")]
        gtr = np.isin(np.load(os.path.join(CACHE, f"{args.group_file}.npy")), hg)
        gva = np.isin(np.load(os.path.join(CACHE, f"{args.group_file}_val.npy")), hg)
        xtr, ytr, xva, yva = (np.concatenate([xtr[~gtr], xva[~gva]]), np.concatenate([ytr[~gtr], yva[~gva]]),
                              np.concatenate([xtr[gtr], xva[gva]]), np.concatenate([ytr[gtr], yva[gva]]))
        itr, iva = np.concatenate([itr[~gtr], iva[~gva]]), np.concatenate([itr[gtr], iva[gva]])
        print(f"holdout groups {hg}: train {len(xtr)}, held-out eval {len(xva)}", flush=True)
    for path, xs, ids in [(args.pseudo_test, xte, ite), (args.pseudo_val, xva, iva)]:
        if path:
            pr = np.load(path)
            keep = (pr > args.pseudo_thr) | (pr < 1 - args.pseudo_thr)
            xtr = np.concatenate([xtr, xs[keep]])
            ytr = np.concatenate([ytr, (pr[keep] > 0.5).astype(np.int64)])
            itr = np.concatenate([itr, ids[keep]])
            print(f"pseudo-labels from {os.path.basename(path)}: {keep.sum()}/{len(pr)} kept, frac(1)={(pr[keep] > 0.5).mean():.3f}", flush=True)
    if with_ids:
        return xtr, ytr, xva, yva, xte, (itr, iva, ite)
    return xtr, ytr, xva, yva, xte


@torch.no_grad()
def cluster_offsets(fe, wav_all, K, dev):
    """Mean time-averaged log-spectrum per SSL speaker cluster, for every one of the 12000 clips -> [12000, F]."""
    from data import CACHE
    lab = torch.from_numpy(np.load(os.path.join(CACHE, f"spk_clusters_{K}.npy"))).to(dev)
    clip = torch.cat([fe.raw(wav_all[i : i + 500]).mean(3)[:, 0] for i in range(0, len(wav_all), 500)])
    cm = torch.zeros(K, clip.shape[1], device=dev).index_add_(0, lab, clip)
    cm /= torch.bincount(lab, minlength=K).clamp_min(1)[:, None].float()
    return cm[lab]


@torch.no_grad()
def predict(model, fe, wav, tta=1, bs=500, off=None):
    model.eval()
    N = wav.shape[1]
    shifts = [int(round(k * N / tta)) for k in range(tta)]
    out = torch.zeros(len(wav), device=wav.device)
    for s in shifts:
        for i in range(0, len(wav), bs):
            x = wav[i : i + bs]
            if s:
                x = torch.roll(x, s, dims=1)
            o = None if off is None else off[i : i + bs]
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                out[i : i + bs] += model(fe(x, off=o)).float()
    return out / len(shifts)


def evaluate(model, fe, wav, y, tta=1, off=None):
    logit = predict(model, fe, wav, tta, off=off)
    loss = F.binary_cross_entropy_with_logits(logit, y.float()).item()
    acc = ((logit > 0).long() == y).float().mean().item()
    return loss, acc, torch.sigmoid(logit).cpu().numpy()


def main(args):
    global AMP
    AMP = args.amp
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    for d in ["data", "models", "preds"]:
        os.makedirs(os.path.join(RES, d), exist_ok=True)

    xtr, ytr, xva, yva, xte, (itr, iva, ite) = build_sets(args, with_ids=True)
    to_gpu = lambda a: torch.from_numpy(a.astype(np.float32) / 32768.0).to(dev)
    Xtr, Xva, Xte = to_gpu(xtr), to_gpu(xva), to_gpu(xte)
    Ytr, Yva = torch.from_numpy(ytr).to(dev), torch.from_numpy(yva).to(dev)

    fe = Frontend(args.fe, args.n_fft, args.win or None, args.hop, args.n_mels).to(dev)
    Otr = Ova = Ote = None
    if args.spknorm:
        _, _, a0 = load_split("train")
        _, _, a1 = load_split("validation")
        off_all = cluster_offsets(fe, to_gpu(np.concatenate([a0, a1, xte])), args.spknorm, dev)
        Otr, Ova, Ote = (off_all[torch.from_numpy(i).to(dev)] for i in (itr, iva, ite))
        del a0, a1
    fe.fit(Xtr, off=Otr)
    n_freq = fe.raw(Xtr[:2]).shape[2]
    widths = tuple(int(v) for v in args.widths.split(","))
    depth = tuple(int(v) for v in args.depth.split(","))
    model = build(args.model, n_freq, widths=widths, depth=depth, head=args.head, dropout=args.dropout).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.name}] params={n_params / 1e6:.2f}M input={tuple(fe(Xtr[:2]).shape)}", flush=True)

    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    steps_per_epoch = math.ceil(len(Xtr) / args.bs)
    total = steps_per_epoch * args.epochs
    if args.sched == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=max(args.warmup, 0.01))
    elif args.sched == "cosine":
        w = max(1, int(args.warmup * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / w if s < w else 0.5 * (1 + math.cos(math.pi * (s - w) / max(1, total - w))))
    else:
        sched = None
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True) if args.ema > 0 else None
    scaler = torch.amp.GradScaler(enabled=args.amp)
    specaug = [int(v) for v in args.specaug.split(",")] if args.specaug else None

    log, best, t0 = [], {"acc": -1}, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        tl, tc, tn = 0.0, 0.0, 0
        for b in range(steps_per_epoch):
            idx = perm[b * args.bs : (b + 1) * args.bs]
            if len(idx) < 2:
                continue
            x, y = Xtr[idx], Ytr[idx].float()
            x = roll_batch(x, args.roll)
            with torch.no_grad():
                x, yt = time_cutmix(x, y, args.cutmix)
                s = fe(x, warp=args.vtlp, off=None if Otr is None else Otr[idx])
                if specaug:
                    s = spec_augment(s, *specaug)
                s, yt = mixup(s, yt, args.mixup)
            if args.ls > 0:
                yt = yt * (1 - args.ls) + 0.5 * args.ls
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                logit = model(s)
                loss = F.binary_cross_entropy_with_logits(logit.float(), yt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched:
                sched.step()
            if ema is not None:
                ema.update_parameters(model)
            tl += loss.item() * len(idx)
            tc += ((logit.detach() > 0).float() == y).sum().item()
            tn += len(idx)

        row = {"epoch": ep, "train_loss": tl / tn, "train_acc": tc / tn, "lr": opt.param_groups[0]["lr"]}
        evm = ema.module if ema is not None else model
        if not args.trainval:
            row["val_loss"], row["val_acc"], pva = evaluate(evm, fe, Xva, Yva, args.tta, off=Ova)
            if row["val_acc"] > best["acc"]:
                best = {"acc": row["val_acc"], "epoch": ep}
                torch.save(evm.state_dict(), os.path.join(RES, "models", f"{args.name}_best.pt"))
                np.save(os.path.join(RES, "preds", f"{args.name}_best_val.npy"), pva)
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(RES, "data", f"{args.name}.csv"), index=False)
        msg = " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
        print(f"[{args.name}] {msg} t={time.time() - t0:.0f}s", flush=True)

    evm = ema.module if ema is not None else model
    torch.save(evm.state_dict(), os.path.join(RES, "models", f"{args.name}_last.pt"))
    np.save(os.path.join(RES, "preds", f"{args.name}_last_test.npy"), torch.sigmoid(predict(evm, fe, Xte, args.tta, off=Ote)).cpu().numpy())
    summary = {"name": args.name, "params_M": round(n_params / 1e6, 3), "time_s": round(time.time() - t0)}
    if not args.trainval:
        _, last_acc, pva = evaluate(evm, fe, Xva, Yva, args.tta, off=Ova)
        np.save(os.path.join(RES, "preds", f"{args.name}_last_val.npy"), pva)
        df = pd.DataFrame(log)
        summary.update({
            "best_val": best["acc"], "best_epoch": best["epoch"], "last_val": last_acc,
            "last5_val": round(df["val_acc"].tail(5).mean(), 4), "last_train_acc": round(df["train_acc"].iloc[-1], 4),
            "last_val_loss": round(df["val_loss"].iloc[-1], 4)})
    summary["config"] = json.dumps(vars(args))
    path = os.path.join(RES, "runs.csv")
    pd.concat([pd.read_csv(path), pd.DataFrame([summary])] if os.path.exists(path) else [pd.DataFrame([summary])]).to_csv(path, index=False)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "config"}), flush=True)


if __name__ == "__main__":
    main(get_args())
