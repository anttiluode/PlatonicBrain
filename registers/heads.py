"""Register heads (Sabi-style learned queries), plus the baselines Astra asked for.

Design note from the planted positive control (tests/): a 2-layer MLP after the
cross-attention decodes as well but flattens the class geometry (planted J-space
CKA 0.04 vs 0.47 without it), so the default head is attention pooling -> linear.

Registers: each register is one learned query token that cross-attends over the 24
encoder frames of a trial (0-800 ms). Queries never see each other -> independent
registers. With mix=True a self-attention block among the register tokens is
inserted before the per-register linear heads: the 'parietal mixing' arm.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossBlock(nn.Module):
    def __init__(self, w, heads=4, mlp=True):
        super().__init__()
        self.nq, self.nk = nn.LayerNorm(w), nn.LayerNorm(w)
        self.att = nn.MultiheadAttention(w, heads, batch_first=True)
        self.nm = nn.LayerNorm(w)
        self.mlp = nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w)) if mlp else None

    def forward(self, q, kv):
        k = self.nk(kv)
        q = q + self.att(self.nq(q), k, k, need_weights=False)[0]
        return q if self.mlp is None else q + self.mlp(self.nm(q))


class SelfBlock(nn.Module):
    def __init__(self, w, heads=4, mlp=False):
        super().__init__()
        self.n1 = nn.LayerNorm(w)
        self.att = nn.MultiheadAttention(w, heads, batch_first=True)
        self.n2 = nn.LayerNorm(w)
        self.mlp = nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w)) if mlp else None

    def forward(self, q):
        h = self.n1(q)
        q = q + self.att(h, h, h, need_weights=False)[0]
        return q if self.mlp is None else q + self.mlp(self.n2(q))


class Registers(nn.Module):
    def __init__(self, d, n_classes: dict, n_frames=24, width=128, depth=1, mix=False, mlp=False):
        super().__init__()
        self.names = list(n_classes)
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width))
        self.pos = nn.Parameter(torch.zeros(n_frames, width))
        self.q = nn.Parameter(torch.randn(len(self.names), width) * 0.02)
        self.cross = nn.ModuleList([CrossBlock(width, mlp=mlp) for _ in range(depth)])
        self.mix = nn.ModuleList([SelfBlock(width, mlp=mlp)]) if mix else None
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in self.names])
        self.heads = nn.ModuleDict({n: nn.Linear(width, c) for n, c in n_classes.items()})

    def tokens(self, x):                       # x [B, T, d] -> [B, R, width]
        kv = self.proj(x) + self.pos[: x.shape[1]]
        q = self.q.unsqueeze(0).expand(x.shape[0], -1, -1)
        for blk in self.cross:
            q = blk(q, kv)
        if self.mix is not None:
            for blk in self.mix:
                q = blk(q)
        return q

    def forward(self, x):
        t = self.tokens(x)
        return {n: self.heads[n](self.norms[i](t[:, i])) for i, n in enumerate(self.names)}


class Probe(nn.Module):
    """Mean-pooled frames -> LayerNorm -> linear (the paper's failing 'linear probe' readout)."""

    def __init__(self, d, n_classes: dict):
        super().__init__()
        self.names = list(n_classes)
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleDict({n: nn.Linear(d, c) for n, c in n_classes.items()})

    def forward(self, x):
        z = self.norm(x.mean(1) if x.dim() == 3 else x)
        return {n: h(z) for n, h in self.heads.items()}


def train(model, X, Y: dict, tr_idx, epochs=20, bs=256, lr=1e-3, device="cuda", seed=0, log="", smoothing=0.1):
    """X: float16 array [N, ...]; Y[name]: int array [N] (-1 = no label)."""
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * max(1, len(tr_idx) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1))
    rng = np.random.default_rng(seed)
    Yt = {k: torch.as_tensor(v) for k, v in Y.items()}
    for ep in range(epochs):
        perm = rng.permutation(tr_idx)
        tot = 0.0
        for i in range(0, len(perm) - bs + 1 if len(perm) >= bs else 1, bs):
            b = perm[i:i + bs]
            xb = torch.as_tensor(X[np.sort(b)].astype(np.float32)).to(device)
            ys = {k: v[np.sort(b)].to(device) for k, v in Yt.items()}
            out = model(xb)
            loss = sum(F.cross_entropy(out[k], ys[k], ignore_index=-1, label_smoothing=smoothing)
                       for k in out if (ys[k] >= 0).any())
            opt.zero_grad(); loss.backward(); opt.step()
            if sched.last_epoch + 1 < sched.total_steps:
                sched.step()
            tot += float(loss.detach())
        if log and (ep % 5 == 4 or ep == epochs - 1):
            print(f"    {log} epoch {ep + 1}/{epochs} loss {tot:.2f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def predict(model, X, idx, bs=512, device="cuda"):
    out = {}
    for i in range(0, len(idx), bs):
        xb = torch.as_tensor(X[idx[i:i + bs]].astype(np.float32)).to(device)
        for k, v in model(xb).items():
            out.setdefault(k, []).append(v.float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def evaluate(logits: dict, Y: dict, idx, groups=None) -> dict:
    """Top-1 per register on held-out trials, single-trial and averaged within groups
    (all repetitions of one held-out image)."""
    from scipy.stats import binomtest
    res = {}
    for k, L in logits.items():
        y = np.asarray(Y[k])[idx]
        ok = y >= 0
        if ok.sum() == 0:
            continue
        C = L.shape[1]
        counts = np.bincount(y[ok], minlength=C)
        majority = counts.max() / ok.sum()
        hit = (L.argmax(1) == y)[ok]
        r = {"n": int(ok.sum()), "classes": int(C), "chance": 1.0 / C, "majority": float(majority),
             "top1": float(hit.mean()),
             "top5": float(np.mean([y[i] in np.argsort(-L[i])[:5] for i in np.nonzero(ok)[0]])),
             "p_vs_majority": float(binomtest(int(hit.sum()), int(ok.sum()), max(majority, 1.0 / C),
                                              alternative="greater").pvalue)}
        bal = [hit[y[ok] == c].mean() for c in range(C) if (y[ok] == c).any()]
        r["balanced_acc"] = float(np.mean(bal))
        if groups is not None:
            g = np.asarray(groups)[idx][ok]
            Lg, yg = [], []
            for gv in np.unique(g):
                m = g == gv
                Lg.append(L[ok][m].mean(0)); yg.append(y[ok][m][0])
            Lg, yg = np.array(Lg), np.array(yg)
            r["top1_averaged_reps"] = float((Lg.argmax(1) == yg).mean())
            r["n_groups"] = int(len(yg))
        res[k] = r
    return res
