"""Stage 3: Meta Universal Brain Model -> PlatonicBrain's frozen Qwen J-space.

Uses the official UBM processor and encoder, not the unreleased perception decoder.
Short and long windows end at the same event-relative offsets. All arms use
identical trials. Full-window mean pooling deliberately tests the blur hypothesis.
"""
import argparse
import importlib.metadata
import json
import sys
from pathlib import Path
import tempfile
import numpy as np
import run


def select_rows(a, subject_index, d, words, recording_end):
    """Both matched arms must fit inside the actual recording."""
    longest = max(a.windows)
    r = np.random.default_rng(a.seed + subject_index)
    rows = []
    for ci, word in enumerate(words):
        t = d.loc[d.object == word, "seconds"].to_numpy(float)
        # Post ends +0.75 s; pre ends -0.25 s. Both are same duration.
        t = t[(t >= longest + .25) & (t + .75 <= recording_end)]
        if len(t) < a.trials:
            raise ValueError(f"{word}: only {len(t)} eligible trials, need {a.trials}")
        rows.extend((ci, float(c)) for c in r.choice(t, a.trials, replace=False))
    return rows


def starts_for(times, duration, pre=False):
    return np.asarray(times) + (-.25 if pre else .75) - duration


def raw_features(x, duration):
    """Same relative 0.1--0.5 s response bins as Stage 1 (pre shifted -1 s)."""
    if x.ndim != 3 or x.shape[-1] != round(duration * 200):
        raise ValueError(f"Expected UBM 200 Hz input, got {x.shape}")
    end = x.shape[-1] - 50
    return x[..., end-80:end].reshape(len(x), x.shape[1], 4, 20).mean(-1).reshape(len(x), -1)


def pack(features, nconcepts, trials):
    out = {}
    for key, parts in features.items():
        z = np.concatenate(parts).astype(np.float32)
        if z.ndim != 2 or len(z) != nconcepts * trials or not np.isfinite(z).all():
            raise ValueError(f"Invalid feature matrix {key}: {z.shape}")
        z = z.reshape(nconcepts, trials, -1)
        out[key] = z.mean(1)
        out["trials_"+key] = z
    return out


def prepare_recording(raw, path):
    import mne
    raw.pick("eeg", exclude="bads")
    raw.set_montage(mne.channels.make_standard_montage("standard_1005"),
                    match_case=False, match_alias=True, on_missing="ignore")
    keep = [ch["ch_name"] for ch in raw.info["chs"]
            if np.isfinite(ch["loc"][:3]).all() and np.linalg.norm(ch["loc"][:3]) > 1e-8]
    if len(keep) < 5:
        raise ValueError(f"Only {len(keep)} channels have standard positions")
    dropped = sorted(set(raw.ch_names) - set(keep))
    raw.pick(keep)
    raw.save(path, overwrite=True, verbose="ERROR")
    return raw.ch_names, dropped


def extract_subject(a, processor, encoder, subject, si, words):
    import mne
    import torch

    p = run.stem(a, subject)
    raw = mne.io.read_raw_brainvision(p.with_name(p.name+"_eeg.vhdr"),
                                      preload=False, verbose="ERROR")
    d = run.events(a, subject)
    d["seconds"] = run.event_seconds(d, raw, a.onset)
    rows = select_rows(a, si, d, words, raw.times[-1])
    features = {}
    with tempfile.TemporaryDirectory(prefix="platonic-ubm-") as folder:
        path = Path(folder) / "recording_raw.fif"
        channels, dropped = prepare_recording(raw, path)
        del raw
        print(f"[{subject}] {len(channels)} positioned EEG channels; dropped {dropped}", flush=True)
        for start in range(0, len(rows), a.batch):
            times = [c for _, c in rows[start:start+a.batch]]
            for duration in a.windows:
                for pre in (False, True):
                    prefix = "pre_" if pre else ""
                    suffix = f"{duration:g}s"
                    inputs = processor(path, starts=starts_for(times, duration, pre).tolist(),
                                       duration=duration)
                    x = inputs["x"].cpu().numpy()
                    if x.shape[1] != len(channels):
                        raise ValueError("Processor changed channel count; inspect montage/order")
                    pos = inputs["channel_positions"]
                    if not torch.isfinite(pos).all():
                        raise ValueError("Nonfinite UBM channel coordinates")
                    with torch.inference_mode():
                        tokens = encoder(**inputs)
                        if tokens.ndim != 3 or tokens.shape[0] != len(times):
                            raise ValueError(f"Unexpected UBM token shape {tokens.shape}")
                        pooled = tokens.float().mean(dim=1).cpu().numpy()
                    features.setdefault(prefix+"ubm_"+suffix, []).append(pooled)
                    features.setdefault(prefix+"raw_"+suffix, []).append(raw_features(x, duration))
            if start % (a.batch * 10) == 0:
                print(f"[{subject}] {min(start+a.batch, len(rows))}/{len(rows)}", flush=True)
    metadata = dict(channels=channels, dropped=dropped, event_seconds=[c for _, c in rows])
    return pack(features, len(words), a.trials), metadata


def disable_packed_flash(encoder, attention_type):
    """Select NeuralTrain's existing per-sequence SDPA branch, not new weights."""
    count = 0
    for module in encoder.modules():
        if isinstance(module, attention_type):
            module.varlen = False
            count += 1
    if not count:
        raise RuntimeError("No NeuralTrain Titan attention modules found; inspect UBM version")
    return count


def extract(a):
    import torch
    from universal_brain import load_encoder, load_processor
    from huggingface_hub import HfApi

    # Pin a public checkpoint even if the caller omits --revision.
    revision = HfApi().model_info(f"facebook/universal-brain-{a.size}",
                                   revision=a.revision).sha
    if not revision:
        raise RuntimeError("Could not resolve UBM checkpoint revision")
    print("[UBM checkpoint]", a.size, revision, flush=True)
    pairs = run.vocabulary(a)
    words, ids = np.array([w for w, _ in pairs]), np.array([i for _, i in pairs])
    processor = load_processor(a.size, device="eeg", revision=revision)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = load_encoder(a.size, device="eeg", revision=revision,
                           progress=False).eval().to(device)
    encoder.requires_grad_(False)
    # NeuralTrain otherwise selects packed Flash just from GPU compute capability.
    # Windows PyTorch can have CUDA but no compiled Flash Attention kernel.
    flash_available = getattr(torch.backends.cuda, "is_flash_attention_available", lambda: False)()
    use_sdpa = a.attention == "sdpa" or sys.platform == "win32" or not flash_available
    attention_backend = "native"
    if device == "cuda" and use_sdpa:
        from neuraltrain.models._titan import Attention
        n = disable_packed_flash(encoder, Attention)
        attention_backend = "per_sequence_sdpa"
        print(f"[UBM attention] SDPA fallback enabled in {n} layers (CUDA retained)", flush=True)
    results, details = [], {}
    for si, subject in enumerate(a.subjects):
        data, info = extract_subject(a, processor, encoder, subject, si, words)
        results.append(data)
        details[subject] = info
        if si and info["channels"] != details[a.subjects[0]]["channels"]:
            raise ValueError("Subject channel lists differ; raw comparison needs a shared montage/order")
    np.savez_compressed(a.out/"eeg.npz", words=words, ids=ids, subjects=np.array(a.subjects),
                        **{k: np.stack([r[k] for r in results]) for k in results[0]})
    run.save_json(a.out/"eeg_meta.json", dict(encoder="facebook/universal-brain-"+a.size,
        revision=revision, package=importlib.metadata.version("universal-brain"),
        windows=a.windows, post_end=.75, pre_end=-.25, pooling="all tokens mean",
        attention_backend=attention_backend, torch_version=str(torch.__version__),
        trials=a.trials, seed=a.seed, subjects=a.subjects, words=words.tolist(), onset=a.onset,
        details=details, lm=a.lm))
    print("[saved]", a.out/"eeg.npz", flush=True)


def smoke(a):
    import pandas as pd
    a.windows, a.trials = [1., 8.], 2
    d = pd.DataFrame(dict(object=["cat"]*4+["dog"]*4,
                          seconds=[1.,10.,20.,30.,2.,11.,21.,31.]))
    rows = select_rows(a, 0, d, ["cat","dog"], 40.)
    assert len(rows) == 4 and all(c >= 8.25 for _, c in rows)
    t = np.array([c for _, c in rows])
    assert np.allclose(starts_for(t, 8.)+8., t+.75)
    assert np.allclose(starts_for(t, 8., True)+8., t-.25)
    x = np.arange(1600, dtype=float)[None,None,:]
    assert np.allclose(raw_features(x, 8.), raw_features(x[..., -200:], 1.))
    z = pack({"ubm_8s":[np.arange(12).reshape(4,3)]}, 2, 2)
    assert z["trials_ubm_8s"].shape == (2,2,3)
    assert np.allclose(z["ubm_8s"], [[1.5,2.5,3.5],[7.5,8.5,9.5]])
    class FakeAttention:
        varlen = True
    class FakeEncoder:
        def __init__(self):
            self.layers = [FakeAttention(), object(), FakeAttention()]
        def modules(self):
            return self.layers
    fake = FakeEncoder()
    assert disable_packed_flash(fake, FakeAttention) == 2
    assert all(not x.varlen for x in fake.layers if isinstance(x, FakeAttention))
    run.smoke(a)
    print("UBM adapter smoke PASS (synthetic only; no checkpoint loaded)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["smoke","extract"])
    p.add_argument("--data", type=Path, default=Path("data/ds003825"))
    p.add_argument("--out", type=Path, default=Path("runs/ubm"))
    p.add_argument("--subjects", default="01,02")
    p.add_argument("--size", choices=["xtiny","tiny","small","base"], default="tiny")
    p.add_argument("--revision")
    p.add_argument("--attention", choices=["auto", "sdpa"], default="auto",
                   help="auto selects SDPA on Windows or builds without Flash Attention")
    p.add_argument("--windows", type=float, nargs="+", default=[1.,8.])
    p.add_argument("--concepts", type=int, default=80)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lm", default=run.LM_MODEL)
    p.add_argument("--senses", type=Path)
    p.add_argument("--onset", choices=["auto","samples","seconds"], default="auto")
    a = p.parse_args()
    a.subjects = [s.strip().zfill(2) for s in a.subjects.split(",")]
    if len(set(a.subjects)) != len(a.subjects) or len(a.subjects) < 2:
        p.error("Need at least two distinct subjects")
    if min(a.concepts,a.trials,a.batch) < 1:
        p.error("Positive counts required")
    if len(set(a.windows)) != len(a.windows) or any(
            not np.isfinite(w) or w < 1 or w > 8 or w*2 != round(w*2) for w in a.windows):
        p.error("Use distinct window durations from 1 to 8 seconds, in half-second steps")
    a.out.mkdir(parents=True, exist_ok=True)
    globals()[a.stage](a)


if __name__ == "__main__":
    main()
