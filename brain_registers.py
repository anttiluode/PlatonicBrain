"""PlatonicBrain stage 2: Sabi-style register heads on the frozen EEG encoder, then J-space.

Classification is the fuel gauge. Causal geometric transfer is the experiment.
The first experiment (run.py, runs/) is left exactly as it was.

Stages (each writes to runs_registers/<name>/, rerunnable):
  fetch      THINGS-EEG2 continuous recordings for one subject (BIDS BDF from NEMAR) + image metadata
  encode     frozen encoder over 12 s chunks; per-trial 0-800 ms frames at the read layer,
             for the real encoder and a random-layer control; raw-EEG baseline features
  train      register heads (independent; --mix adds the mixing arm), linear probe,
             raw-EEG and random-encoder baselines; held-out IMAGES (all their repetitions)
  lens       J-lens through each head into encoder layer --lens-layer; self-steering
             fuel gauge (does a class's own vector steer its register to that class?)
  transfer   EEG identity-register J-space vs the language model's J-space (the validated
             lens from FinnishEnglishPlatonicAlignment): map-free kernels + held-out causal
             steering both ways. Refuses to run if the identity fuel gauges failed (--force)
  report     REPORT.md
  fake       build a synthetic world (fake encoder + fake EEG) for an offline smoke test

    python brain_registers.py fetch  --subject 01
    python brain_registers.py encode --subject 01 --trust-remote-code
    python brain_registers.py train  --subject 01 [--mix]
    python brain_registers.py lens   --subject 01 --trust-remote-code
    python brain_registers.py transfer --subject 01 --trust-remote-code --fepa ../FinnishEnglishPlatonicAlignment
    python brain_registers.py report --subject 01
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from registers import data as D
from registers import heads as H
from registers import jspace as J

ENCODER = "Neuralace-AI/eeg-encoder-41ch-120hz"


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def rd(a):
    p = a.out / a.name / f"sub-{a.subject}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw_dir(a):
    return a.data / "raw_data" / f"sub-{a.subject}"


def load_meta(a):
    return np.load(a.data / "image_metadata.npy", allow_pickle=True).item()


def get_encoder(a):
    if a.fake:
        from registers import fake
        fe, model = fake.load(a.data)
    else:
        fe, model = D.load_encoder(a.encoder, a.encoder_revision, a.device, a.trust_remote_code)
    model.to(a.device)
    return fe, model


# ------------------------------------------------------------------ stages
def st_fetch(a):
    if a.source == "osf":
        D.fetch(a.data, a.subject, list_only=a.list, zip_node=a.zip_node)
    else:
        D.fetch_nemar(a.data, a.subject, list_only=a.list)


def st_encode(a):
    fe, model = get_encoder(a)
    enc = D.EEGEncoder(model, a.lens_layer, a.read_layer, a.device)
    enc_r = D.EEGEncoder(D.random_copy(model, a.seed).to(a.device), a.lens_layer, a.read_layer, a.device)
    import re
    bids = sorted((a.data / f"sub-{a.subject}").glob("ses-*/eeg/*_task-*_eeg.bdf"))
    files = bids or sorted(raw_dir(a).glob("ses-*/raw_eeg_*.npy"))
    if not files:
        raise SystemExit(f"No recordings under {a.data}; run fetch first")
    meta = load_meta(a) if (a.data / "image_metadata.npy").exists() else None
    for f in files:
        if bids:
            ses = re.search(r"ses-(\d+)", f.name).group(1)
            part = "test" if "task-test" in f.name else "training"
            run = re.search(r"run-(\d+)", f.name)
            stem = f"ses-{ses}" + (f"_run-{run.group(1)}" if run else "") + f"_{part}"
        else:
            stem = f.parent.name + "_" + f.stem.replace("raw_eeg_", "")
        if (rd(a) / f"{stem}_events.npz").exists():
            print("  [cached]", stem)
            continue
        rec = D.read_bids(f, meta) if bids else None
        D.encode_session(fe, enc, enc_r, f, rd(a), stem=stem, recording=rec)


def labels(a):
    meta = load_meta(a)
    return D.build_labels(meta, a.labels, min_count=a.min_concepts)


def training_arrays(a, L):
    real, cond = D.load_part(rd(a), "training", "real")
    if real is None:
        raise SystemExit("Nothing encoded for the training part; run encode")
    img = cond - 1                                     # 0-based image index
    Y = {k: np.asarray(v)[img] for k, v in L["train_y"].items()}
    rank = np.asarray(L["train_rank"])[img]
    test = np.isin(rank, a.heldout_ranks)              # held-out IMAGES (all their repetitions)
    return real, img, Y, np.nonzero(~test)[0], np.nonzero(test)[0]


def hk(a):
    return {"depth": a.head_depth, "width": a.head_width, "mlp": a.mlp}


def st_train(a):
    L = labels(a)
    ncls = {k: len(v) for k, v in L["classes"].items() if len(v) >= 2}
    print("  registers:", {k: v for k, v in ncls.items()})
    real, img, Y, tr, te = training_arrays(a, L)
    Y = {k: v for k, v in Y.items() if k in ncls}
    print(f"  {len(tr)} training trials, {len(te)} held-out trials "
          f"({len(np.unique(img[te]))} held-out images, every repetition kept together)")
    out, res = rd(a), {}
    arms = [("registers", lambda: H.Registers(real.shape[-1], ncls, **hk(a)), real)]
    if a.mix:
        arms.append(("registers_mix", lambda: H.Registers(real.shape[-1], ncls, mix=True, **hk(a)), real))
    arms.append(("probe", lambda: H.Probe(real.shape[-1], ncls), real))
    rnd, _ = D.load_part(out, "training", "rand")
    if rnd is not None:
        arms.append(("random_encoder_registers", lambda: H.Registers(rnd.shape[-1], ncls, **hk(a)), rnd))
    rawf, _ = D.load_part(out, "training", "raw")
    mu, sd = rawf[tr].astype(np.float32).mean(0), rawf[tr].astype(np.float32).std(0) + 1e-6
    rawz = ((rawf.astype(np.float32) - mu) / sd).astype(np.float16)
    arms.append(("raw_eeg_linear", lambda: H.Probe(rawz.shape[-1], ncls), rawz))
    for name, make, X in arms:
        t0 = time.time()
        m = H.train(make(), X, Y, tr, epochs=a.epochs, device=a.device, seed=a.seed, log=name,
                    smoothing=a.smoothing)
        torch.save(m.state_dict(), out / f"head_{name}.pt")
        pr = H.predict(m, X, te, device=a.device)
        res[name] = H.evaluate(pr, Y, te, groups=img)
        if name.startswith("registers"):           # save register activations (before the heads)
            with torch.no_grad():
                toks = [m.tokens(torch.as_tensor(X[te[i:i + 512]].astype(np.float32)).to(a.device)).cpu()
                        for i in range(0, len(te), 512)]
            np.savez_compressed(out / f"tokens_{name}.npz", tokens=torch.cat(toks).numpy().astype(np.float16),
                                trial_index=te, registers=np.array(m.names))
        print(f"  {name}: " + ", ".join(f"{k} {v['top1']:.3f} (chance {v['chance']:.3f}, majority {v['majority']:.3f})"
                                        for k, v in res[name].items()) + f"  [{time.time() - t0:.0f}s]")
    # bonus: category / kingdom on the 200 UNSEEN test concepts, 80 repetitions averaged
    te_real, te_cond = D.load_part(out, "test", "real")
    if te_real is not None:
        m = H.Registers(real.shape[-1], ncls, **hk(a))
        m.load_state_dict(torch.load(out / "head_registers.pt"))
        m.to(a.device)
        Yt = {k: np.asarray(v)[te_cond - 1] for k, v in L["test_y"].items() if k in ncls and k != "identity"}
        idx = np.arange(len(te_cond))
        pr = H.predict(m, te_real, idx, device=a.device)
        res["unseen_test_concepts"] = H.evaluate({k: pr[k] for k in Yt}, Yt, idx, groups=te_cond)
    save(out / "train.json", {"registers": ncls, "results": res,
                              "heldout_ranks": a.heldout_ranks, "classes": L["classes"]})


def head_for(a, name, ncls, d):
    m = (H.Registers(d, ncls, mix=name.endswith("_mix"), **hk(a)) if name.startswith("registers") or name.startswith("random")
         else H.Probe(d, ncls))
    m.load_state_dict(torch.load(rd(a) / f"head_{name}.pt", map_location="cpu"))
    return m.to(a.device).eval()


def st_lens(a):
    """J-lens through each head + the self-steering fuel gauge (per register)."""
    out = rd(a)
    tj = json.loads((out / "train.json").read_text())
    ncls = tj["registers"]
    fe, model = get_encoder(a)
    encs = {"real": D.EEGEncoder(model, a.lens_layer, a.read_layer, a.device),
            "random": D.EEGEncoder(D.random_copy(model, a.seed).to(a.device), a.lens_layer, a.read_layer, a.device)}
    part = "test" if list(out.glob("ses-*_test_x.npy")) else "training"
    lens_chunks = D.session_chunks(out, part, a.chunks, seed=a.seed)
    steer_chunks = D.session_chunks(out, part, a.chunks, seed=a.seed, skip=a.chunks)
    print(f"  {len(lens_chunks)} lens chunks, {len(steer_chunks)} disjoint steering chunks ({part} recordings)")
    d = encs["real"].capture(lens_chunks[0][0][None], a.lens_layer).shape[-1]
    arms = [n for n in ("registers", "registers_mix", "probe") if (out / f"head_{n}.pt").exists()]
    arms += ["random_encoder_registers"] if (out / "head_random_encoder_registers.pt").exists() else []
    res, saved = {"lens_layer": a.lens_layer, "read_layer": a.read_layer, "part": part}, {}
    norms = J.lens_norms(encs["real"], lens_chunks)
    res["norms"] = norms
    rng = np.random.default_rng(a.seed)
    for arm in arms:
        enc = encs["random"] if arm.startswith("random") else encs["real"]
        head = head_for(a, arm, ncls, d)
        res[arm] = {}
        for reg, C in ncls.items():
            t0 = time.time()
            classes = list(range(C))
            V = J.eeg_lens(enc, head, reg, classes, lens_chunks, batch=a.batch)
            saved[f"{arm}/{reg}"] = V.numpy()
            # fuel gauge: own-vector steering on disjoint chunks
            S = classes if C <= a.steer_classes else sorted(rng.choice(C, a.steer_classes, replace=False).tolist())
            base = J.eeg_steer(enc, head, reg, None, 0.0, steer_chunks, classes, batch=a.batch)
            st = J.eeg_steer(enc, head, reg, V[S], a.alpha * norms["median_norm"], steer_chunks, classes,
                             batch=a.batch)
            vh = V / V.norm(dim=1, keepdim=True).clamp(min=1e-12)
            pred = (vh[S] @ V.T).numpy()                       # first-order prediction (Eq. 6 analog)
            r, _ = J.score(st, base, S, reference=pred)
            r_null, _ = J.score(st, base, S, reference=pred[:, rng.permutation(C)])
            r["side_effect_spearman_shuffled"] = r_null["side_effect_spearman"]
            r["chance_top1"] = 1.0 / C
            res[arm][reg] = r
            print(f"  {arm:26s} {reg:9s}: own-vector top-1 {r['top1_by_shift']:.2f} (chance {1 / C:.3f}), "
                  f"rel-logit {r['rel_logit_change']:.2f}, side-effect rho {r['side_effect_spearman']:.2f} "
                  f"(shuffled {r_null['side_effect_spearman']:.2f})  [{time.time() - t0:.0f}s]", flush=True)
    np.savez_compressed(out / "eeg_jvectors.npz", **saved)
    # gate: identity register must decode above majority AND steer itself
    dec = tj["results"].get("registers", {}).get("identity", {})
    st = res.get("registers", {}).get("identity", {})
    passed = bool(dec and dec["p_vs_majority"] < 0.01 and st and st["top1_by_shift"] >= 0.5
                  and st["side_effect_spearman"] > st["side_effect_spearman_shuffled"] + 0.1)
    res["identity_fuel_gauge_passed"] = passed
    print(f"  identity fuel gauge: {'PASS' if passed else 'FAIL'}")
    save(out / "lens.json", res)


def st_transfer(a):
    out = rd(a)
    lj = json.loads((out / "lens.json").read_text())
    if not lj["identity_fuel_gauge_passed"] and not a.force:
        raise SystemExit("Identity fuel gauge failed (decoding or self-steering). Transfer would measure "
                         "nothing. Rerun lens with more data, or pass --force to run it anyway.")
    sys.path.insert(0, str(Path(a.fepa).resolve()))
    from fepa import arch, geometry as geo, maps, steer as fsteer
    run = Path(a.fepa) / a.fepa_run
    cfg = json.loads((run / "config.json").read_text())
    lm_name = cfg["en_model"]
    Llens = torch.load(run / "en" / "lens.pt")
    Lstats = torch.load(run / "en" / "stats.pt")
    prompts = torch.load(run / "en" / "passages.pt")["steer"]
    tj = json.loads((out / "train.json").read_text())
    classes = tj["classes"]["identity"]
    lm, tok = arch.load_model(lm_name, a.device, getattr(torch, cfg["dtype"]))
    _, norm = arch.find_parts(lm)
    # concepts usable on both sides: single-word names that are single LM tokens
    vocab = []
    for ci, name in enumerate(classes):
        if " " in name:
            continue
        ids = tok.encode(" " + name, add_special_tokens=False)
        if len(ids) == 1:
            vocab.append((ci, name, ids[0]))
    ids_used = set()
    vocab = [v for v in vocab if not (v[2] in ids_used or ids_used.add(v[2]))]
    print(f"  {len(vocab)} identity classes are single tokens in {lm_name}")
    cidx = np.array([v[0] for v in vocab]); tids = [v[2] for v in vocab]
    U = arch.folded_readout(lm, norm, tids)
    ev = np.load(out / "eeg_jvectors.npz")
    E = {arm: torch.tensor(ev[f"{arm}/identity"][cidx]) for arm in
         ("registers", "registers_mix", "probe", "random_encoder_registers") if f"{arm}/identity" in ev}
    fe, model = get_encoder(a)
    enc = D.EEGEncoder(model, a.lens_layer, a.read_layer, a.device)
    ncls = tj["registers"]
    d = E["registers"].shape[1]
    arm_main = "registers_mix" if a.arm == "mix" else "registers"
    head = head_for(a, arm_main, ncls, d)
    part = lj["part"]
    steer_chunks = D.session_chunks(out, part, a.chunks, seed=a.seed, skip=a.chunks)
    # stem-disjoint split of concepts
    rng = np.random.default_rng(a.seed)
    n = len(vocab)
    order = rng.permutation(n)
    n_test = min(a.n_test, n // 5)
    test = sorted(order[:n_test].tolist())
    stems = {vocab[i][1][:5] for i in test}
    fit = [i for i in range(n) if i not in set(test) and vocab[i][1][:5] not in stems]
    fit_t = torch.tensor(fit)
    print(f"  fit {len(fit)} concepts, test {len(test)} (stem-disjoint)")
    res = {"lm": lm_name, "n_vocab": n, "n_fit": len(fit), "n_test": len(test), "arm": arm_main, "depths": {}}
    Wst = head.heads["identity"].weight.detach().float().cpu()[cidx]   # static readout rows (J = I analog)
    for f, k in Llens["layers"].items():
        Vl = U @ Llens["M"][k].T
        r = {"map_free": {}}
        KL = geo.cos_kernel(Vl)
        for arm, Ve in E.items():
            r["map_free"][f"J_{arm}"] = geo.compare(geo.cos_kernel(Ve), KL)
        r["map_free"]["static_head_rows"] = geo.compare(geo.cos_kernel(Wst), KL)
        Xe, Xl = E[arm_main], Vl
        me, ml = Xe[fit_t].mean(0), Xl[fit_t].mean(0)
        e2l = maps.fit_all(Xe[fit_t] - me, Xl[fit_t] - ml, seed=a.seed)
        l2e = maps.fit_all(Xl[fit_t] - ml, Xe[fit_t] - me, seed=a.seed)
        ctrl = {}
        for arm in ("probe", "random_encoder_registers"):
            if arm in E:
                mc = E[arm][fit_t].mean(0)
                ctrl[arm] = (maps.procrustes(E[arm][fit_t] - mc, Xl[fit_t] - ml), mc)
        g = torch.Generator().manual_seed(7)
        # ---- EEG -> LM: does a held-out concept's brain-decoder vector steer the language model?
        src = Xe[test] - me
        deltas = {"receiver_own_vector": Xl[test] - ml, "rotation": src @ e2l["rotation"].T,
                  "whitened_rotation": src @ e2l["whitened_rotation"].T, "ridge": src @ e2l["ridge"].T,
                  "shuffled_rotation": src @ e2l["shuffled_rotation"].T,
                  "random_direction": torch.randn(len(test), Xl.shape[1], generator=g)}
        for arm, (R, mc) in ctrl.items():
            deltas[f"{arm}_rotation"] = (E[arm][test] - mc) @ R.T
        scale = Lstats[k]["median_centered_norm"]
        base = fsteer.steer_logprobs(lm, k, prompts, None, 0, tids, device=a.device)
        own = fsteer.steer_logprobs(lm, k, prompts, deltas["receiver_own_vector"], scale, tids, device=a.device)
        _, D_own = fsteer.score(own, base, test)
        r["eeg_to_lm"] = {}
        for name, dl in deltas.items():
            stv = own if name == "receiver_own_vector" else fsteer.steer_logprobs(lm, k, prompts, dl, scale, tids,
                                                                                   device=a.device)
            r["eeg_to_lm"][name], _ = fsteer.score(stv, base, test, reference=D_own)
        # ---- LM -> EEG: does a held-out word's LM vector steer the EEG identity register?
        srcl = Xl[test] - ml
        dlt = {"receiver_own_vector": Xe[test] - me, "rotation": srcl @ l2e["rotation"].T,
               "whitened_rotation": srcl @ l2e["whitened_rotation"].T, "ridge": srcl @ l2e["ridge"].T,
               "shuffled_rotation": srcl @ l2e["shuffled_rotation"].T,
               "random_direction": torch.randn(len(test), Xe.shape[1], generator=g)}
        sc = a.alpha * lj["norms"]["median_centered_norm"]
        cand = cidx.tolist()
        base_e = J.eeg_steer(enc, head, "identity", None, 0.0, steer_chunks, cand, batch=a.batch)
        own_e = J.eeg_steer(enc, head, "identity", dlt["receiver_own_vector"], sc, steer_chunks, cand, batch=a.batch)
        _, Dn = J.score(own_e, base_e, test)
        r["lm_to_eeg"] = {}
        for name, dl in dlt.items():
            stv = own_e if name == "receiver_own_vector" else J.eeg_steer(enc, head, "identity", dl, sc,
                                                                           steer_chunks, cand, batch=a.batch)
            r["lm_to_eeg"][name], _ = J.score(stv, base_e, test, reference=Dn)
        res["depths"][f] = r
        mf = r["map_free"][f"J_{arm_main}"]
        print(f"  LM depth {f}: map-free CKA {mf['cka']:.3f} (null95 {mf['cka_null95']:.3f}) | "
              f"EEG->LM rotation top-1 {r['eeg_to_lm']['rotation']['top1_by_shift']:.2f} vs shuffled "
              f"{r['eeg_to_lm']['shuffled_rotation']['top1_by_shift']:.2f} | LM->EEG rotation top-1 "
              f"{r['lm_to_eeg']['rotation']['top1_by_shift']:.2f} vs shuffled "
              f"{r['lm_to_eeg']['shuffled_rotation']['top1_by_shift']:.2f}  (chance {1 / len(tids):.3f})", flush=True)
    save(out / f"transfer_{arm_main}.json", res)


def st_report(a):
    from registers.report import write
    write(rd(a), a)


def st_fake(a):
    from registers import fake
    fake.build(a.data, planted=a.planted, lm_lens=a.fake_lm_lens, seed=a.seed)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["fetch", "encode", "train", "lens", "transfer", "report", "fake"])
    p.add_argument("--subject", default="01")
    p.add_argument("--data", type=Path, default=Path("data/things-eeg2"))
    p.add_argument("--out", type=Path, default=Path("runs_registers"))
    p.add_argument("--name", default="default")
    p.add_argument("--encoder", default=ENCODER)
    p.add_argument("--encoder-revision", default="7f07061")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--lens-layer", type=int, default=8, help="encoder layer whose INPUT is the J-lens point")
    p.add_argument("--read-layer", type=int, default=12, help="encoder layer whose input the heads read")
    p.add_argument("--labels", type=Path, default=None, help="optional labels.json instead of WordNet")
    p.add_argument("--min-concepts", type=int, default=15, help="smallest category kept (in concepts)")
    p.add_argument("--heldout-ranks", type=int, nargs="+", default=[8, 9],
                   help="which of each concept's 10 training images are held out (all repetitions)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--head-depth", type=int, default=1)
    p.add_argument("--head-width", type=int, default=128)
    p.add_argument("--mlp", action="store_true", help="add MLPs to the heads (flattens J-geometry; see heads.py)")
    p.add_argument("--smoothing", type=float, default=0.1)
    p.add_argument("--mix", action="store_true", help="also train the mixing arm (register self-attention)")
    p.add_argument("--arm", choices=["reg", "mix"], default="reg", help="which arm transfer uses")
    p.add_argument("--chunks", type=int, default=24, help="12 s chunks for the lens (and as many for steering)")
    p.add_argument("--steer-classes", type=int, default=150)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--n-test", type=int, default=150)
    p.add_argument("--fepa", default="../FinnishEnglishPlatonicAlignment")
    p.add_argument("--fepa-run", default="runs/default")
    p.add_argument("--force", action="store_true")
    p.add_argument("--list", action="store_true", help="fetch: only list what OSF has (peeks inside zips)")
    p.add_argument("--source", choices=["nemar", "osf"], default="nemar",
                   help="fetch: NEMAR BIDS (continuous BDF, default) or OSF (zips; only preprocessed epochs there)")
    p.add_argument("--zip-node", default=None, help="fetch: OSF component id of the zip to extract from")
    p.add_argument("--fake", action="store_true", help="use the synthetic world in --data")
    p.add_argument("--planted", action="store_true", help="fake: EEG patterns are a projection of LM J-vectors")
    p.add_argument("--fake-lm-lens", default=None, help="fake: FEPA-style lens.pt whose words become concepts")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    {"fetch": st_fetch, "encode": st_encode, "train": st_train, "lens": st_lens, "transfer": st_transfer,
     "report": st_report, "fake": st_fake}[a.stage](a)


if __name__ == "__main__":
    main()
