"""THINGS-EEG2 raw data: OSF download, labels, chunked encoding through the frozen encoder.

Raw files (Gifford et al. 2022, OSF 3jk45): raw_data/sub-XX/ses-0Y/raw_eeg_{training,test}.npy,
each a dict with raw_eeg_data [channels, samples] (incl. a 'stim' channel), ch_names,
ch_types, sfreq (1000 Hz). Trigger value = 1-based image index; 99999 = target trial.
image_metadata.npy holds train_img_concepts / test_img_concepts ('00001_aardvark').
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

OSF_ROOT = "3jk45"
FPS = 30          # encoder frames per second (120 Hz / 4)
WIN = 24          # 0-800 ms after onset, in frames
CHUNK_S, STRIDE_S, MARGIN_S = 12.0, 8.0, 1.5


# ------------------------------------------------------------------ NEMAR (BIDS) download
NEMAR = "https://data.nemar.org/nm000232/v1.1.1/"


def fetch_nemar(data: Path, subject: str, list_only=False, tasks=("train", "test")):
    """Continuous THINGS-EEG2 recordings, BIDS on NEMAR: sub-XX/ses-YY/eeg/*_task-{train,test}_run-NN_eeg.bdf
    with events.tsv (onset s, trial_type image/target, tot_img_number, category_name) and channels.tsv."""
    import requests
    man = data / "nemar_manifest.json"
    if not man.exists():
        data.mkdir(parents=True, exist_ok=True)
        print("  downloading NEMAR manifest", flush=True)
        r = requests.get(NEMAR + "manifest.json", timeout=(30, 300))
        r.raise_for_status()
        man.write_bytes(r.content)
    entries = json.loads(man.read_text())
    sub = f"sub-{int(subject):02d}"
    pat = re.compile(rf"^{sub}/ses-\d+/eeg/{sub}_ses-\d+_task-({'|'.join(tasks)})(_run-\d+)?_(eeg\.bdf|events\.tsv|channels\.tsv)$")
    want = [e for e in entries if pat.match(e["path"])]
    meta = [e for e in entries if e["path"].endswith("image_metadata.npy")]
    gb = sum(e["size"] for e in want) / 1e9
    print(f"  {len(want)} files for {sub} ({gb:.1f} GB): "
          f"{sum(e['path'].endswith('.bdf') for e in want)} recordings")
    if list_only:
        for e in want:
            if e["path"].endswith(".bdf"):
                print(f"    {e['path']}  {e['size'] / 1e6:.0f} MB")
        return
    for e in meta[:1]:
        get_file(e["url"], data / "image_metadata.npy")
    for e in want:
        dst = data / e["path"]
        if dst.exists() and dst.stat().st_size == e["size"]:
            continue
        get_file(e["url"], dst)


# ------------------------------------------------------------------ OSF download
def _osf_get(url):
    import requests
    r = requests.get(url, timeout=(30, 120))
    r.raise_for_status()
    return r.json()


def osf_index(cache: Path, root: str = OSF_ROOT) -> list[dict]:
    """Walk an OSF project (components + osfstorage folders) and list every file."""
    if cache.exists():
        return json.loads(cache.read_text())
    out, nodes, seen = [], [root], set()
    while nodes:
        node = nodes.pop()
        if node in seen:
            continue
        seen.add(node)
        print(f"  [osf] node {node}", flush=True)
        url = f"https://api.osf.io/v2/nodes/{node}/children/"
        while url:
            j = _osf_get(url)
            nodes += [c["id"] for c in j["data"]]
            url = j["links"].get("next")
        folders = [f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/"]
        while folders:
            url = folders.pop()
            while url:
                j = _osf_get(url)
                for item in j["data"]:
                    a = item["attributes"]
                    if a["kind"] == "folder":
                        folders.append(item["relationships"]["files"]["links"]["related"]["href"])
                    else:
                        out.append({"node": node, "path": a["materialized_path"], "size": a.get("size"),
                                    "url": item["links"]["download"]})
                url = j["links"].get("next")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def get_file(url, dst: Path):
    import requests
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    part = dst.with_suffix(dst.suffix + ".part")
    n = part.stat().st_size if part.exists() else 0
    with requests.get(url, headers={"Range": f"bytes={n}-"} if n else {}, stream=True,
                      timeout=(30, 300), allow_redirects=True) as res:
        res.raise_for_status()
        mode = "ab" if (n and res.status_code == 206) else "wb"
        total = int(res.headers.get("Content-Length", 0)) + (n if mode == "ab" else 0)
        done = n if mode == "ab" else 0
        with part.open(mode) as f:
            for chunk in res.iter_content(1 << 20):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total > 50e6 and done % (100 << 20) < (1 << 20):
                        print(f"    {dst.name}: {done / 1e9:.2f}/{total / 1e9:.2f} GB", flush=True)
    part.replace(dst)
    print("  [download]", dst, flush=True)


class HTTPRangeFile:
    """Read-only, seekable view of a remote file through HTTP Range requests, so zipfile can
    list a remote zip and pull single members without downloading the whole archive."""

    def __init__(self, url, block=1 << 20):
        import requests
        self.s = requests.Session()
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=(30, 120), allow_redirects=True)
        if r.status_code != 206:
            raise IOError(f"server ignores Range requests (HTTP {r.status_code})")
        self.url = r.url                                   # follow the redirect once
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        r.close()
        self.pos, self.block, self.cache = 0, block, {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            lo = i * self.block
            hi = min(self.size, lo + self.block) - 1
            r = self.s.get(self.url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=(30, 300))
            r.raise_for_status()
            if len(self.cache) > 64:
                self.cache.clear()
            self.cache[i] = r.content
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            b = self._block(self.pos // self.block)
            o = self.pos % self.block
            take = b[o:o + n - len(out)]
            if not take:
                break
            out += take
            self.pos += len(take)
        return bytes(out)


def node_titles(data: Path, nodes):
    cache = data / "osf_titles.json"
    t = json.loads(cache.read_text()) if cache.exists() else {}
    for n in nodes:
        if n not in t:
            try:
                t[n] = _osf_get(f"https://api.osf.io/v2/nodes/{n}/")["data"]["attributes"]["title"]
            except Exception as e:  # noqa: BLE001
                t[n] = f"? ({e.__class__.__name__})"
    cache.write_text(json.dumps(t, indent=1))
    return t


RAW_MEMBER = re.compile(r"raw_eeg_(training|test)\.npy$")


def _zip_members(url):
    import zipfile
    z = zipfile.ZipFile(HTTPRangeFile(url))
    return z, z.infolist()


def fetch(data: Path, subject: str, list_only=False, zip_node=None):
    """THINGS-EEG2 on OSF packs each subject into zips in different components. List them
    (with component titles and, via HTTP range reads, their contents) and extract only the
    continuous raw_eeg_{training,test}.npy files of the chosen zip."""
    import zipfile
    idx = osf_index(data / "osf_index.json")
    sub = int(subject)
    meta = [f for f in idx if f["path"].endswith("image_metadata.npy")]
    zips = [f for f in idx if re.search(rf"(^|/)sub-0?{sub:02d}(__[^/]*)?\.zip$", f["path"])]
    titles = node_titles(data, sorted({f["node"] for f in zips + meta}))
    found = []
    print(f"  {len(zips)} zips for sub-{sub:02d}:")
    for f in zips:
        line = f"    node {f['node']} '{titles[f['node']]}'  {f['path']}  {(f['size'] or 0) / 1e9:.2f} GB"
        try:
            _, members = _zip_members(f["url"])
            raw = [m for m in members if RAW_MEMBER.search(m.filename)]
            names = [m.filename for m in members]
            print(line + f"  -> {len(members)} files, {len(raw)} raw_eeg_*.npy")
            for nm in (names[:4] + (["..."] if len(names) > 4 else [])):
                print(f"         {nm}")
            if raw:
                found.append(f)
        except Exception as e:  # noqa: BLE001
            print(line + f"  -> could not peek inside ({e})")
    for f in meta:
        print(f"    node {f['node']} '{titles.get(f['node'], '?')}'  {f['path']}")
    if list_only:
        return
    if zip_node:
        found = [f for f in zips if f["node"] == zip_node]
    if len(found) != 1:
        raise SystemExit("Could not pick one zip holding raw_eeg_*.npy automatically. Rerun with "
                         "--zip-node NODE from the list above (or extract by hand into "
                         f"{data / 'raw_data' / f'sub-{sub:02d}'}/ses-0Y/).")
    f = found[0]
    if meta:
        get_file(meta[0]["url"], data / "image_metadata.npy")
    print(f"  extracting from node {f['node']} '{titles[f['node']]}' {f['path']}")
    try:
        z, members = _zip_members(f["url"])
    except Exception as e:  # noqa: BLE001
        print(f"  range reads failed ({e}); downloading the whole zip instead")
        local = data / "zips" / f"{f['node']}_{Path(f['path']).name}"
        get_file(f["url"], local)
        z = zipfile.ZipFile(local)
        members = z.infolist()
    for m in members:
        if not RAW_MEMBER.search(m.filename):
            continue
        ses = re.search(r"ses-0?(\d+)", m.filename)
        if not ses:
            print("    skipping (no session in path):", m.filename)
            continue
        dst = data / "raw_data" / f"sub-{sub:02d}" / f"ses-{int(ses.group(1)):02d}" / Path(m.filename).name
        if dst.exists() and dst.stat().st_size == m.file_size:
            print("    [have]", dst)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_suffix(".part")
        with z.open(m) as src, part.open("wb") as out:
            done = 0
            while True:
                b = src.read(8 << 20)
                if not b:
                    break
                out.write(b)
                done += len(b)
                print(f"\r    {m.filename}: {done / 1e9:.2f}/{m.file_size / 1e9:.2f} GB", end="", flush=True)
        part.replace(dst)
        print()


# ------------------------------------------------------------------ labels
ARTIFACT_GROUPS = [("vehicle", "vehicle.n.01"), ("clothing", "clothing.n.01"),
                   ("furniture", "furniture.n.01"), ("container", "container.n.01"),
                   ("instrument", "musical_instrument.n.01"), ("weapon", "weapon.n.01"),
                   ("tool", "tool.n.01"), ("tool", "implement.n.01"), ("device", "device.n.01")]


def concept_name(s: str) -> str:
    return re.sub(r"^\d+_", "", str(s)).replace("_", " ").strip().lower()


def wordnet_labels(names: list[str]) -> dict:
    """Coarse labels from WordNet (independent of any language model): category and kingdom."""
    import nltk
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("dog")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        from nltk.corpus import wordnet as wn
    groups = [(g, wn.synset(s)) for g, s in ARTIFACT_GROUPS]
    out = {}
    for n in names:
        ss = wn.synsets(n.replace(" ", "_"), pos="n")
        if not ss:
            continue
        s = ss[0]
        lex = s.lexname().split(".")[-1]
        cat = lex
        if lex == "artifact":
            hyp = set(s.closure(lambda x: x.hypernyms()))
            cat = next((g for g, gs in groups if gs in hyp), "artifact_other")
        kingdom = ("living" if lex in ("animal", "person", "plant") else "food" if lex == "food"
                   else "made" if lex == "artifact" else "natural")
        out[n] = {"category": cat, "kingdom": kingdom}
    return out


def build_labels(meta: dict, override: Path | None, min_count: int = 15) -> dict:
    tr = [concept_name(c) for c in meta["train_img_concepts"]]
    te = [concept_name(c) for c in meta["test_img_concepts"]]
    concepts = sorted(set(tr))
    lab = json.loads(override.read_text()) if override and override.exists() else wordnet_labels(sorted(set(tr + te)))
    regs = {"identity": {c: i for i, c in enumerate(concepts)}}
    for key in ("category", "kingdom"):
        counts = {}
        for c in concepts:
            v = lab.get(c, {}).get(key)
            if v is not None:
                counts[v] = counts.get(v, 0) + 1
        keep = sorted(v for v, k in counts.items() if k >= min_count)
        regs[key] = {v: i for i, v in enumerate(keep)}

    def y(name, key):
        if key == "identity":
            return regs["identity"].get(name, -1)
        v = lab.get(name, {}).get(key)
        return regs[key].get(v, -1)

    # image rank inside its concept (THINGS-EEG2: 10 training images per concept)
    seen, rank = {}, []
    for c in tr:
        rank.append(seen.get(c, 0)); seen[c] = seen.get(c, 0) + 1
    return {
        "classes": {k: sorted(v, key=v.get) for k, v in regs.items()},
        "train_y": {k: [y(c, k) for c in tr] for k in regs},
        "test_y": {k: [y(c, k) if k != "identity" else -1 for c in te] for k in regs},
        "train_rank": rank, "train_names": tr, "test_names": te,
    }


# ------------------------------------------------------------------ encoder wrapper
class StopForward(Exception):
    pass


class EEGEncoder:
    """Frozen encoder with access to the residual stream between its transformer layers."""

    def __init__(self, model, lens_layer: int, read_layer: int, device="cuda"):
        self.model, self.device = model, device
        body = getattr(model, "body", None)
        if body is None:
            body = next(m for m in model.modules() if hasattr(m, "layers") and len(getattr(m, "layers", [])) > 2)
        self.layers = body.layers
        n = len(self.layers)
        assert 0 <= lens_layer <= read_layer < n, f"need 0 <= lens <= read < {n}"
        self.lens, self.read = lens_layer, read_layer
        sa = getattr(self.layers[0], "self_attn", None)
        self.bf = bool(getattr(sa, "batch_first", True))

    def capture(self, x, k):
        """Input of layers[k] as [B, F, d] (no grad)."""
        import torch
        st = {}

        def pre(m, args, kwargs):
            st["h"] = args[0] if args else kwargs.get("src", next(iter(kwargs.values())))
            raise StopForward

        h = self.layers[k].register_forward_pre_hook(pre, with_kwargs=True)
        try:
            with torch.no_grad():
                self.model(input_values=x.to(self.device))
        except StopForward:
            pass
        finally:
            h.remove()
        out = st["h"]
        return out if self.bf else out.transpose(0, 1)

    def upper(self, h, k0, k1):
        """Run layers k0..k1-1 on [B, F, d] (keeps the autograd graph)."""
        if not self.bf:
            h = h.transpose(0, 1)
        for k in range(k0, k1):
            h = self.layers[k](h)
        return h if self.bf else h.transpose(0, 1)

    def frames(self, x):
        return self.capture(x, self.read)


def load_encoder(name, revision, device, trust):
    import torch
    from transformers import AutoFeatureExtractor, AutoModel
    if not trust:
        raise SystemExit("Inspect the encoder's Python files on Hugging Face, then pass --trust-remote-code")
    fe = AutoFeatureExtractor.from_pretrained(name, trust_remote_code=True, revision=revision)
    model = AutoModel.from_pretrained(name, trust_remote_code=True, revision=revision).eval().to(device)
    model.requires_grad_(False)
    return fe, model


def random_copy(model, seed=0, std=0.02):
    """Random-encoder control: transformer layers re-initialized, codec/input/positions kept."""
    import copy
    import torch
    m = copy.deepcopy(model)
    body = getattr(m, "body", None) or next(x for x in m.modules() if hasattr(x, "layers"))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in body.layers.named_parameters():
            if p.dim() >= 2:
                p.copy_((torch.randn(p.shape, generator=g) * std).to(p.dtype))
            elif "norm" in name and name.endswith("weight"):
                p.fill_(1.0)
            else:
                p.zero_()
    return m


# ------------------------------------------------------------------ chunks and trials
def chunk_starts(n_frames: int):
    L, S = int(CHUNK_S * FPS), int(STRIDE_S * FPS)
    if n_frames <= L:
        return [0], n_frames
    st = list(range(0, n_frames - L + 1, S))
    if st[-1] != n_frames - L:
        st.append(n_frames - L)
    return st, L


def assign_trials(onsets: np.ndarray, n_frames: int):
    """Chunk index for each trial: its 0-800 ms window must sit >= 1.5 s from chunk edges
    (except at the recording's own start/end)."""
    starts, L = chunk_starts(n_frames)
    m = int(MARGIN_S * FPS)
    out = np.full(len(onsets), -1)
    for i, f in enumerate(onsets):
        for ci, s in enumerate(starts):
            lo = s if s == 0 else s + m
            hi = s + L if s + L >= n_frames else s + L - m
            if f >= lo and f + WIN <= hi:
                out[i] = ci
                break
    return starts, L, out


def read_session(path: Path):
    """Raw dict -> (mne.Raw of EEG channels, onset seconds, image condition)."""
    import mne
    d = np.load(path, allow_pickle=True).item()
    info = mne.create_info(list(d["ch_names"]), float(d["sfreq"]), list(d["ch_types"]))
    raw = mne.io.RawArray(np.asarray(d["raw_eeg_data"]), info, verbose="ERROR")
    ev = mne.find_events(raw, stim_channel="stim", shortest_event=1, verbose="ERROR")
    ev = ev[ev[:, 2] != 99999]
    raw.pick("eeg")
    try:
        raw.set_montage("standard_1005", on_missing="ignore", verbose="ERROR")
    except Exception:  # noqa: BLE001
        pass
    return raw, ev[:, 0] / raw.info["sfreq"], ev[:, 2].astype(int)


def read_bids(bdf: Path, meta: dict | None = None):
    """BIDS BDF + events.tsv -> (mne.Raw of EEG channels, onset seconds, 1-based image number)."""
    import mne
    import pandas as pd
    raw = mne.io.read_raw_bdf(bdf, preload=True, verbose="ERROR")
    ch = Path(str(bdf).replace("_eeg.bdf", "_channels.tsv"))
    if ch.exists():
        ct = pd.read_csv(ch, sep="\t")
        kinds = {"EEG": "eeg", "EOG": "eog", "ECG": "ecg", "EMG": "emg", "TRIG": "stim", "MISC": "misc"}
        types = {n: kinds.get(str(t).upper(), "misc") for n, t in zip(ct["name"], ct["type"]) if n in raw.ch_names}
        raw.set_channel_types(types, verbose="ERROR")
    ev = pd.read_csv(str(bdf).replace("_eeg.bdf", "_events.tsv"), sep="\t")
    ev = ev[ev["trial_type"] == "image"].copy()
    ev["tot_img_number"] = pd.to_numeric(ev["tot_img_number"], errors="coerce")
    ev = ev.dropna(subset=["tot_img_number", "onset"])
    img = ev["tot_img_number"].astype(int).to_numpy()
    if meta is not None:                                  # sanity: events agree with image_metadata
        key = "test_img_concepts" if "task-test" in bdf.name else "train_img_concepts"
        names = np.asarray(meta[key])
        ok = img <= len(names)
        bad = int((names[img[ok] - 1] != ev["category_name"].to_numpy()[ok]).sum()) + int((~ok).sum())
        if bad:
            print(f"    WARNING: {bad}/{len(img)} events disagree with image_metadata", flush=True)
    raw.pick("eeg")
    try:
        raw.set_montage("standard_1005", on_missing="ignore", verbose="ERROR")
    except Exception:  # noqa: BLE001
        pass
    return raw, ev["onset"].to_numpy(float), img


def encode_session(fe, enc: EEGEncoder, enc_rand: EEGEncoder | None, path: Path, out: Path,
                   batch: int = 4, stem: str | None = None, recording=None):
    """Encode one recording in overlapping 12 s chunks; save each trial's 0-800 ms frames
    at the read layer (real and random encoder), raw-EEG baseline features, and the
    120 Hz input (for later J-lens / steering reruns)."""
    import torch
    raw, sec, cond = recording if recording is not None else read_session(path)
    b = fe(raw, return_tensors="pt")
    x = b["input_values"][0].float()                     # [41, T] uV at 120 Hz
    mask = b.get("site_mask")
    n_sites = int(mask.sum()) if mask is not None else x.shape[0]
    amp = float(x.abs().median())
    print(f"    {path.name}: {len(sec)} trials, {n_sites}/41 sites, median |x| {amp:.1f} uV",
          flush=True)
    if not 0.5 < amp < 500:
        print("    WARNING: amplitude outside the expected microvolt range; check units", flush=True)
    T = x.shape[1]
    n_frames = T // 4
    onsets = np.rint(sec * FPS).astype(int)
    starts, L, which = assign_trials(onsets, n_frames)
    keep = which >= 0
    d = None
    real = rand = None
    rawf = np.zeros((keep.sum(), x.shape[0] * WIN), np.float16)
    pos = {i: j for j, i in enumerate(np.nonzero(keep)[0])}
    for c0 in range(0, len(starts), batch):
        cs = list(range(c0, min(len(starts), c0 + batch)))
        xb = torch.stack([x[:, starts[c] * 4:(starts[c] + L) * 4] for c in cs])
        fr = enc.frames(xb).float().cpu().numpy()
        frr = enc_rand.frames(xb).float().cpu().numpy() if enc_rand else None
        if d is None:
            d = fr.shape[-1]
            real = np.zeros((keep.sum(), WIN, d), np.float16)
            rand = np.zeros_like(real) if enc_rand else None
        for bi, c in enumerate(cs):
            for i in np.nonzero(which == c)[0]:
                j, o = pos[i], onsets[i] - starts[c]
                real[j] = fr[bi, o:o + WIN]
                if enc_rand:
                    rand[j] = frr[bi, o:o + WIN]
                seg = x[:, onsets[i] * 4:(onsets[i] + WIN) * 4].numpy()
                rawf[j] = seg.reshape(x.shape[0], WIN, 4).mean(-1).reshape(-1)
    out.mkdir(parents=True, exist_ok=True)
    stem = stem or (path.parent.name + "_" + path.stem.replace("raw_eeg_", ""))
    np.save(out / f"{stem}_real.npy", real)
    if enc_rand:
        np.save(out / f"{stem}_rand.npy", rand)
    np.save(out / f"{stem}_raw.npy", rawf)
    np.save(out / f"{stem}_x.npy", x.numpy().astype(np.float16))
    np.savez(out / f"{stem}_events.npz", onset=onsets[keep], cond=cond[keep])
    print(f"    saved {keep.sum()} trials ({(~keep).sum()} at recording edges dropped)", flush=True)


def load_part(out: Path, part: str, kind: str):
    """Concatenate all sessions of one part ('training' / 'test')."""
    files = sorted(out.glob(f"ses-*_{part}_{kind}.npy"))
    ev = [np.load(str(f).replace(f"_{kind}.npy", "_events.npz")) for f in files]
    arr = np.concatenate([np.load(f) for f in files]) if files else None
    cond = np.concatenate([e["cond"] for e in ev]) if ev else None
    return arr, cond


def session_chunks(out: Path, part: str, max_chunks: int, seed: int = 0, skip: int = 0):
    """(x_chunk [41, L*4] tensor, onset frames within chunk) for J-lens / steering reruns."""
    import torch
    rng = np.random.default_rng(seed)
    items = []
    for f in sorted(out.glob(f"ses-*_{part}_x.npy")):
        x = torch.from_numpy(np.load(f).astype(np.float32))
        ev = np.load(str(f).replace("_x.npy", "_events.npz"))
        starts, L, which = assign_trials(ev["onset"], x.shape[1] // 4)
        for ci, s in enumerate(starts):
            ons = ev["onset"][which == ci] - s
            if len(ons):
                items.append((x[:, s * 4:(s + L) * 4], ons))
    order = rng.permutation(len(items))
    return [items[i] for i in order[skip:skip + max_chunks]]
