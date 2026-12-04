"""The J-lens through a register head into the frozen EEG encoder, and steering there.

For register r and class c, at encoder layer l (lens layer):

    v_c = E_chunks [ sum_p  d mean_t logit_c(t) / d h_{l,p} ]

where t runs over the trials in a 12 s chunk (their 0-800 ms windows are read at
the read layer and fed to the head) and p over all frames of the chunk. Steering
adds the same delta to every frame of the chunk at layer l, so v_c is the steepest
first-order direction for that intervention (paper Eq. V1-V2, video version).
"""
from __future__ import annotations

import numpy as np
import torch

from .data import WIN


def _windows(fr, ons):
    """fr [B, F, d], ons (n,) -> [B*n, WIN, d]"""
    idx = torch.as_tensor(ons, device=fr.device)[:, None] + torch.arange(WIN, device=fr.device)[None]
    w = fr[:, idx]                                   # [B, n, WIN, d]
    return w.reshape(-1, WIN, fr.shape[-1]), w.shape[1]


def eeg_lens(enc, head, register: str, classes, chunks, batch=32):
    """J-lens vectors [len(classes), d] at enc.lens for one register."""
    head.eval()
    V = None
    for x, ons in chunks:
        h0 = enc.capture(x[None], enc.lens).float()
        for b0 in range(0, len(classes), batch):
            cb = list(classes[b0:b0 + batch])
            hb = h0.expand(len(cb), -1, -1).clone().requires_grad_(True)
            fr = enc.upper(hb, enc.lens, enc.read)
            w, n = _windows(fr, ons)
            logits = head(w)[register].view(len(cb), n, -1)
            sel = logits[torch.arange(len(cb)), :, torch.as_tensor(cb, device=logits.device)]
            g = torch.autograd.grad(sel.mean(1).sum(), hb)[0].sum(1).detach().double().cpu()
            if V is None:
                V = torch.zeros(len(classes), g.shape[1], dtype=torch.float64)
            V[b0:b0 + len(cb)] += g
    return (V / max(len(chunks), 1)).float()


@torch.no_grad()
def lens_norms(enc, chunks):
    hs = torch.cat([enc.capture(x[None], enc.lens)[0].float().cpu() for x, _ in chunks])
    mu = hs.mean(0)
    return {"median_norm": float(hs.norm(dim=1).median()),
            "median_centered_norm": float((hs - mu).norm(dim=1).median())}


@torch.no_grad()
def eeg_steer(enc, head, register, deltas, scale, chunks, cand, batch=32):
    """Mean logits of candidate classes over all trials of all chunks.
    deltas None -> [C]; else [S, C] with h_l += scale * unit(delta) on every frame."""
    head.eval()
    cand_t = None
    tot, n_tr = None, 0
    for x, ons in chunks:
        h0 = enc.capture(x[None], enc.lens).float()
        if cand_t is None:
            cand_t = torch.as_tensor(cand, device=h0.device)
        rows = []
        if deltas is None:
            groups = [None]
        else:
            groups = [deltas[i:i + batch] for i in range(0, len(deltas), batch)]
        for dl in groups:
            if dl is None:
                hb = h0
            else:
                u = dl.to(h0.device).float()
                u = u / u.norm(dim=1, keepdim=True).clamp(min=1e-12)
                hb = h0 + scale * u[:, None, :]
            fr = enc.upper(hb, enc.lens, enc.read)
            w, n = _windows(fr, ons)
            lg = head(w)[register].view(hb.shape[0], n, -1)[..., cand_t].float()
            rows.append(lg.sum(1).cpu())
        s = torch.cat(rows)
        tot = s if tot is None else tot + s
        n_tr += len(ons)
    out = tot / max(n_tr, 1)
    return out[0] if deltas is None else out


def score(steered, base, targets, reference=None):
    """Like FinnishEnglish's scorer, plus the paper's relative logit change (Eq. 11)."""
    from scipy.stats import spearmanr
    D = (steered - base[None]).numpy()
    rows = np.arange(len(targets)); tc = np.asarray(targets)
    tgt = D[rows, tc]
    others = (D.sum(1) - tgt) / (D.shape[1] - 1)
    rank = (D > tgt[:, None]).sum(1) + 1
    res = {"top1_by_shift": float(np.mean(D.argmax(1) == tc)), "rel_logit_change": float(np.mean(tgt - others)),
           "median_target_rank": float(np.median(rank)), "n_candidates": int(D.shape[1])}
    if reference is not None and D.shape[1] - 1 < 4:
        res["side_effect_spearman"] = float("nan")   # too few non-target classes to rank
    elif reference is not None:
        def dc(M):
            return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
        Dc, Rc = dc(D), dc(np.asarray(reference))
        rhos = []
        for s in rows:
            m = np.ones(D.shape[1], bool); m[tc[s]] = False
            r = spearmanr(Dc[s, m], Rc[s, m]).statistic
            if np.isfinite(r):
                rhos.append(r)
        res["side_effect_spearman"] = float(np.mean(rhos)) if rhos else float("nan")
    return res, D
