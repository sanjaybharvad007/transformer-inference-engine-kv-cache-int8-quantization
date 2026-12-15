"""A GPT-style decoder: pre-norm blocks, learned positions, tied output."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = {"vocab": 0, "ctx": 256, "dim": 128, "heads": 4, "layers": 4}


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.fc, self.out = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)
        att = att.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool), 1), float("-inf"))
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(y)
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, vocab, ctx=256, dim=128, heads=4, layers=4):
        super().__init__()
        self.config = {"vocab": vocab, "ctx": ctx, "dim": dim, "heads": heads, "layers": layers}
        self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(ctx, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(dim)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for blk in self.blocks:
            x = blk(x)
        return self.ln(x) @ self.tok.weight.T  # output layer shares the embedding

    def export(self):
        """Weights as a dict of float32 arrays, linear layers as [in, out]."""
        w = {"tok": self.tok.weight, "pos": self.pos.weight, "ln_g": self.ln.weight, "ln_b": self.ln.bias}
        for i, b in enumerate(self.blocks):
            w.update({f"{i}.ln1_g": b.ln1.weight, f"{i}.ln1_b": b.ln1.bias, f"{i}.qkv_w": b.qkv.weight.T, f"{i}.qkv_b": b.qkv.bias,
                      f"{i}.proj_w": b.proj.weight.T, f"{i}.proj_b": b.proj.bias, f"{i}.ln2_g": b.ln2.weight, f"{i}.ln2_b": b.ln2.bias,
                      f"{i}.fc_w": b.fc.weight.T, f"{i}.fc_b": b.fc.bias, f"{i}.out_w": b.out.weight.T, f"{i}.out_b": b.out.bias})
        return {k: np.ascontiguousarray(v.detach().numpy(), np.float32) for k, v in w.items()}


def from_weights(config, weights):
    """Rebuild the PyTorch model from exported weights."""
    m = GPT(**config)
    with torch.no_grad():
        t = lambda a: torch.from_numpy(np.array(a))
        m.tok.weight.copy_(t(weights["tok"])); m.pos.weight.copy_(t(weights["pos"]))
        m.ln.weight.copy_(t(weights["ln_g"])); m.ln.bias.copy_(t(weights["ln_b"]))
        for i, b in enumerate(m.blocks):
            for name, layer in (("ln1", b.ln1), ("ln2", b.ln2)):
                layer.weight.copy_(t(weights[f"{i}.{name}_g"])); layer.bias.copy_(t(weights[f"{i}.{name}_b"]))
            for name, layer in (("qkv", b.qkv), ("proj", b.proj), ("fc", b.fc), ("out", b.out)):
                layer.weight.copy_(t(weights[f"{i}.{name}_w"]).T); layer.bias.copy_(t(weights[f"{i}.{name}_b"]))
    return m.eval()
