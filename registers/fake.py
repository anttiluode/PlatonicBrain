"""A synthetic world for testing the whole pipeline offline (no Hugging Face, no OSF).

Fake EEG: 63 channels at 1 kHz, RSVP at 5 Hz, each image evokes a spatio-temporal
pattern of its concept (+ an image-specific part) in noise. Fake encoder: a fixed
random 'codec' (41 ch -> frames at 30 fps) and 6 random transformer layers, with the
same interface as the real Neuralace encoder (model.body.layers, input_values).

planted=True makes each concept's EEG pattern a fixed random linear image of a toy
language model's J-vector for that word: a POSITIVE control, the pipeline must find
the alignment. planted=False uses unrelated random patterns: a NEGATIVE control.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SF, SOA = 1000, 0.2


class FakeBody(nn.Module):
    def __init__(self, d=64, n_layers=6):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, d))
        self.pos = nn.Parameter(torch.randn(512, d) * 0.02)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True,
                                                                norm_first=True) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)


class FakeEEGModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.codec = nn.Conv1d(41, 32, kernel_size=4, stride=4)
        self.body = FakeBody()

    def forward(self, input_values=None, output_hidden_states=False):
        with torch.no_grad():
            z = self.codec(input_values / 20.0).transpose(1, 2)
        h = self.body.inp(z) + self.body.pos[: z.shape[1]]
        for layer in self.body.layers:
            h = layer(h)
        return {"last_hidden_state": self.body.norm(h)}


class FakeFE:
    def __call__(self, raw, return_tensors="pt"):
        from scipy.signal import resample_poly
        x = raw.get_data()[:41] * 1e6                      # volts -> microvolts
        x = resample_poly(x, 3, 25, axis=1)                 # 1000 Hz -> 120 Hz
        return {"input_values": torch.tensor(x[None], dtype=torch.float32), "site_mask": torch.ones(41)}


def load(data: Path):
    m = FakeEEGModel()
    m.load_state_dict(torch.load(Path(data) / "fake_encoder.pt"))
    m.eval().requires_grad_(False)
    return FakeFE(), m


def _session(rng, seq, patterns, img_part, n_ch=63):
    T = int((len(seq) * SOA + 2.0) * SF) + 3000
    x = rng.normal(0, 8e-6, (n_ch, T)).astype(np.float32)
    t = np.arange(int(0.6 * SF)) / SF
    bumps = np.stack([np.exp(-0.5 * ((t - c) / 0.05) ** 2) for c in (0.1, 0.25, 0.4)])   # [3, 600]
    stim = np.zeros(T, np.float32)
    for i, (img, ci) in enumerate(seq):
        on = 1500 + int(i * SOA * SF)
        P = (patterns[ci] + img_part[img]).reshape(n_ch, 3)
        x[:, on:on + bumps.shape[1]] += (P @ bumps) * 6e-6
        stim[on:on + 5] = img + 1                          # trigger = 1-based image index
    return {"raw_eeg_data": np.vstack([x, stim[None]]), "ch_names": [f"E{i}" for i in range(n_ch)] + ["stim"],
            "ch_types": ["eeg"] * n_ch + ["stim"], "sfreq": SF}


def build(data: Path, planted=True, lm_lens=None, seed=0, n_concepts=40, n_test=10, sessions=4):
    data = Path(data)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if lm_lens:
        run = Path(lm_lens)
        V = json.loads((run / "vocab.json").read_text())
        L = torch.load(run / "en" / "lens.pt")
        k = L["layers"][sorted(L["layers"])[-1]]
        words = [p["en"] for p in V["pairs"]][: n_concepts + n_test]
        Vlm = (L["U"][: len(words)] @ L["M"][k].T).numpy()
    else:
        words = ["".join(rng.choice(list("abcdefghiklmnoprstuvw"), 6)) for _ in range(n_concepts + n_test)]
        Vlm = rng.normal(size=(len(words), 64))
    Vlm = (Vlm - Vlm.mean(0)) / np.linalg.norm(Vlm - Vlm.mean(0), axis=1, keepdims=True)
    dim = 63 * 3
    A = rng.normal(size=(dim, Vlm.shape[1]))
    patterns = (Vlm @ A.T) if planted else rng.normal(size=(len(words), dim))
    patterns = patterns / patterns.std()
    train_w, test_w = words[:n_concepts], words[n_concepts:]
    train_imgs = [(ci, w) for ci, w in enumerate(train_w) for _ in range(10)]
    meta = {"train_img_concepts": [f"{ci + 1:05d}_{w}" for ci, w in train_imgs],
            "test_img_concepts": [f"{n_concepts + i + 1:05d}_{w}" for i, w in enumerate(test_w)]}
    data.mkdir(parents=True, exist_ok=True)
    np.save(data / "image_metadata.npy", meta, allow_pickle=True)
    labels = {w: {"category": f"c{i % 5}", "kingdom": f"k{i % 3}"} for i, w in enumerate(words)}
    (data / "labels.json").write_text(json.dumps(labels))
    img_part_tr = rng.normal(0, 0.5, (len(train_imgs), dim))
    img_part_te = rng.normal(0, 0.5, (len(test_w), dim))
    for s in range(1, sessions + 1):
        d = data / "raw_data" / "sub-01" / f"ses-0{s}"
        d.mkdir(parents=True, exist_ok=True)
        seq = [(i, ci) for i, (ci, _) in enumerate(train_imgs)]
        rng.shuffle(seq)
        np.save(d / "raw_eeg_training.npy", _session(rng, seq, patterns, img_part_tr), allow_pickle=True)
        seq = [(i, n_concepts + i) for i in range(len(test_w)) for _ in range(5)]
        rng.shuffle(seq)
        np.save(d / "raw_eeg_test.npy", _session(rng, seq, patterns, img_part_te), allow_pickle=True)
    torch.save(FakeEEGModel().state_dict(), data / "fake_encoder.pt")
    print(f"  fake world in {data}: {n_concepts} training concepts x 10 images x {sessions} sessions, "
          f"{len(test_w)} test concepts; planted={planted}")
