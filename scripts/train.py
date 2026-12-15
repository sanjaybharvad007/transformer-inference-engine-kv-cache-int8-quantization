"""Train the model on the standard library's source and save its weights.

    python3 scripts/train.py [--steps 6000]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from llm import data, model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--out", default=str(ROOT / "results" / "model.npz"))
args = ap.parse_args()

torch.manual_seed(0)
torch.set_num_threads(2)
rng = np.random.default_rng(0)
vocab, train, val = data.load()
cfg = dict(model.CONFIG, vocab=len(vocab))
net = model.GPT(**cfg)
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
ctx = cfg["ctx"]


def batch(ids, n):
    at = rng.integers(0, len(ids) - ctx - 1, n)
    x = np.stack([ids[i:i + ctx] for i in at])
    y = np.stack([ids[i + 1:i + ctx + 1] for i in at])
    return torch.from_numpy(x).long(), torch.from_numpy(y).long()


@torch.no_grad()
def evaluate(ids, n=40):
    net.eval()
    x, y = batch(ids, n)
    loss = F.cross_entropy(net(x).reshape(-1, len(vocab)), y.reshape(-1)).item()
    net.train()
    return loss


log, t0 = [], time.time()
for step in range(1, args.steps + 1):
    x, y = batch(train, args.batch)
    loss = F.cross_entropy(net(x).reshape(-1, len(vocab)), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 500 == 0 or step == args.steps:
        log.append({"step": step, "train_loss": loss.item(), "val_loss": evaluate(val), "seconds": time.time() - t0})
        print(log[-1], flush=True)

np.savez(args.out, **net.export())
meta = {"config": cfg, "chars": vocab.chars, "log": log, "parameters": sum(p.numel() for p in net.parameters()),
        "train_chars": int(len(train)), "val_chars": int(len(val))}
pathlib.Path(args.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
