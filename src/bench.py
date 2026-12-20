"""Throughput benchmark: fp32 vs fp16 autocast, channels_last, batch size."""
import sys
import time

import torch
import torch.nn.functional as F

from models import build

dev = "cuda"
torch.backends.cudnn.benchmark = True
name = sys.argv[1] if len(sys.argv) > 1 else "vgg"
for amp in [False, True]:
    for cl in [False, True]:
        for bs in [64, 128]:
            m = build(name, 64).to(dev)
            if cl:
                m = m.to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(m.parameters(), 1e-3)
            x = torch.randn(bs, 1, 64, 101, device=dev)
            if cl:
                x = x.to(memory_format=torch.channels_last)
            y = torch.randint(0, 2, (bs,), device=dev).float()
            scaler = torch.amp.GradScaler(enabled=amp)
            for i in range(25):
                if i == 5:
                    torch.cuda.synchronize()
                    t = time.time()
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = F.binary_cross_entropy_with_logits(m(x).float(), y)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            torch.cuda.synchronize()
            dt = (time.time() - t) / 20
            print(f"{name} amp={amp} channels_last={cl} bs={bs}: {dt * 1000:.1f} ms/step -> {8000 / bs * dt:.1f} s/epoch", flush=True)
