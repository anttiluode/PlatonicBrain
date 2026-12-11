"""PlatonicBrain: frozen EEG -> frozen Qwen, with held-out people and concepts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

EEG_MODEL = "Neuralace-AI/eeg-encoder-41ch-120hz"
LM_MODEL = "Qwen/Qwen3-1.7B"
LAYERS = (4, 8, 12, 16)
PROMPT = "The object is"
BASE = "https://s3.amazonaws.com/openneuro.org/ds003825"


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def rng(a):
    return np.random.default_rng(a.seed)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def gram(x):
    x = unit(x - x.mean(0))
    return x @ x.T


def corr(x, y):
    i = np.triu_indices(len(x), 1)
    x, y = x[i], y[i]
    if min(x.std(), y.std()) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def fit(x, y, method="ridge", alpha=1.0):
    """Reduced rank: never fill unsupported Procrustes directions."""
    xm, ym = x.mean(0), y.mean(0)
    x, y = x-xm, y-ym
    # SVD on the small sample matrix, not a feature x feature inverse.
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    keep = s > max(s[0]*1e-7, 1e-12)
    if not keep.any():
        raise ValueError("Degenerate training features")
    u, s, vt = u[:, keep], s[keep], vt[keep]
    if method == "ridge":
        w = (u.T @ y) * (s / (s*s + alpha*s[0]**2/len(s)))[:, None]
        return lambda z: (z-xm) @ vt.T @ w + ym
    uy, sy, vyt = np.linalg.svd(y, full_matrices=False)
    k = sy > max(sy[0]*1e-7, 1e-12)
    if not k.any():
        raise ValueError("Degenerate targets")
    left, _, right = np.linalg.svd((x @ vt.T).T @ (y @ vyt[k].T), full_matrices=False)
    scale = np.linalg.norm(y) / max(np.linalg.norm(x), 1e-12)
    return lambda z: (z-xm) @ vt.T @ left @ right @ vyt[k] * scale + ym


def ranks(scores, target):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    correct = scores[np.arange(len(target)), target]
    # pessimistic ties, avoiding false perfect retrieval
    return (scores >= correct[:, None]).sum(1)


def metrics(r):
    return dict(top1=float(np.mean(r == 1)), top5=float(np.mean(r <= 5)),
                median_rank=float(np.median(r)))


def smoke(a):
    r = rng(a)
    latent = r.normal(size=(80, 8))
    x = latent @ r.normal(size=(8, 20))
    y = latent @ r.normal(size=(8, 30))
    train, test = np.arange(60), np.arange(60, 80)
    pred = fit(x[train], y[train], alpha=.00001)(x[test])
    good = metrics(ranks(unit(pred) @ unit(y[test]).T, np.arange(20)))
    bad = fit(x[train], y[r.permutation(train)])(x[test])
    null = metrics(ranks(unit(bad) @ unit(y[test]).T, np.arange(20)))
    assert good["top1"] == 1.0
    assert np.all(ranks(np.ones((3, 3)), np.arange(3)) == 3)
    print("SYNTHETIC ONLY", good, "shuffled", null)


def get_file(url, dst):
    import requests
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    part = dst.with_suffix(dst.suffix+".part")
    n = part.stat().st_size if part.exists() else 0
    with requests.get(url, headers={"Range": f"bytes={n}-"} if n else {},
                      stream=True, timeout=(30,120)) as res:
        if res.status_code == 416 and n:
            total = res.headers.get("Content-Range", "").split("/")[-1]
            if total == str(n):
                part.replace(dst)
                return
        res.raise_for_status()
        resumed = n and res.status_code == 206
        if resumed and not res.headers.get("Content-Range","").startswith(f"bytes {n}-"):
            raise RuntimeError("Bad resume range")
        expected = int(res.headers.get("Content-Length", "0"))
        got = 0
        with part.open("ab" if resumed else "wb") as f:
            for chunk in res.iter_content(1024*1024):
                if chunk:
                    f.write(chunk)
                    got += len(chunk)
        if expected and got != expected:
            raise IOError("Incomplete download; rerun to resume")
    part.replace(dst)
    print("[download]", dst, flush=True)


def stem(a, s):
    return a.data / f"sub-{s}" / "eeg" / f"sub-{s}_task-rsvp"


def download(a):
    for s in a.subjects:
        p = stem(a,s)
        for suffix in ("_eeg.vhdr","_eeg.vmrk","_eeg.eeg","_events.tsv"):
            dst = p.with_name(p.name+suffix)
            get_file(BASE+"/"+dst.relative_to(a.data).as_posix(), dst)


def events(a,s):
    import pandas as pd
    p=stem(a,s)
    d=pd.read_csv(p.with_name(p.name+"_events.tsv"),sep="\t")
    d=d.dropna(subset=["object","onset"]).copy()
    if "istarget" in d:
        d=d[d.istarget==0]
    d["object"]=d.object.astype(str).str.strip().str.lower()
    d=d[d.object.str.fullmatch(r"[a-z][a-z -]*")]
    return d


def event_seconds(d, raw, override):
    x=d.onset.to_numpy(float)
    if override=="samples":
        t=x/raw.info["sfreq"]
    elif override=="seconds":
        t=x
    else:
        # Original ds003825 TSV uses 100-unit increments for 100 ms RSVP.
        diff=np.diff(np.sort(np.unique(x)))
        if not len(diff):
            raise ValueError("Too few events to infer units")
        step=np.quantile(diff,.1)
        if 90 <= step <= 110 and raw.info["sfreq"]==1000:
            t=x/1000
        elif .09 <= step <= .11:
            t=x
        else:
            raise ValueError(f"Unclear onset units (spacing {step}); inspect TSV")
    if t.min()<0 or t.max()>raw.times[-1]+.1:
        raise ValueError("Event times outside recording; inspect onset units")
    return t


def vocabulary(a):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.lm)
    ds=[events(a,s) for s in a.subjects]
    sets=[set(d.object.value_counts().loc[lambda z:z>=a.trials].index) for d in ds]
    common=set.intersection(*sets)
    if a.senses:
        with np.load(a.senses,allow_pickle=False) as z:
            common &= set(z["words_L"].astype(str))
    # A name must add exactly one token in the actual neutral prompt.
    base=tok.encode(PROMPT,add_special_tokens=False)
    pairs=[]
    for w in sorted(common):
        ids=tok.encode(PROMPT+" "+w,add_special_tokens=False)
        if ids[:-1]==base and len(ids)==len(base)+1:
            pairs.append((w,ids[-1]))
    counts={}
    for w,t in pairs:
        counts[t]=counts.get(t,0)+1
    pairs=[p for p in pairs if counts[p[1]]==1]
    if len(pairs)<20:
        raise ValueError(f"Only {len(pairs)} usable concepts; reduce --trials or omit --senses")
    sel=rng(a).choice(len(pairs),min(a.concepts,len(pairs)),replace=False)
    return sorted(pairs[i] for i in sel)


def extract(a):
    import mne
    import torch
    from transformers import AutoFeatureExtractor, AutoModel
    if not a.trust_remote_code:
        raise SystemExit("Inspect the model's Python files, then use --trust-remote-code")
    pairs=vocabulary(a)
    words=np.array([p[0] for p in pairs])
    ids=np.array([p[1] for p in pairs])
    device="cuda" if torch.cuda.is_available() else "cpu"
    fe=AutoFeatureExtractor.from_pretrained(a.encoder,trust_remote_code=True,revision=a.encoder_revision)
    model=AutoModel.from_pretrained(a.encoder,trust_remote_code=True,revision=a.encoder_revision).eval().to(device)
    model.requires_grad_(False)
    config=dict(words=words.tolist(),ids=ids.tolist(),subjects=a.subjects,trials=a.trials,seed=a.seed,
                encoder=a.encoder,revision=getattr(model.config,"_commit_hash",None),requested_revision=a.encoder_revision,cache_version=2,
                onset=a.onset,window_seconds=2.0,layers=list(LAYERS))
    stamp=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    all_subjects=[]
    for si,s in enumerate(a.subjects):
        cache=a.out/f"sub-{s}-{stamp}.npz"
        if cache.exists():
            with np.load(cache,allow_pickle=False) as f:
                all_subjects.append({k:f[k] for k in f.files})
            print("[cached]",s,flush=True)
            continue
        p=stem(a,s)
        raw=mne.io.read_raw_brainvision(p.with_name(p.name+"_eeg.vhdr"),preload=False,verbose="ERROR")
        d=events(a,s)
        d["seconds"]=event_seconds(d,raw,a.onset)
        # Published feature extractor handles montage, units and continuous preprocessing.
        batch=fe(raw,return_tensors="pt")
        mask=batch["site_mask"].cpu().numpy()
        if int(mask.sum()) < 5:
            raise ValueError(f"Only {mask.sum()} recognized EEG sites; inspect channel names: {raw.ch_names}")
        print(f"[montage {s}] {mask.sum()}/41 sites",flush=True)
        inp=batch["input_values"].cpu().float()
        del raw,batch
        if inp.ndim!=3 or inp.shape[:2]!=(1,41):
            raise ValueError(f"Unexpected EEG shape {inp.shape}")
        data=inp[0].numpy()
        del inp
        r=np.random.default_rng(a.seed+si)
        rows=[]
        for ci,w in enumerate(words):
            times=d.loc[d.object==w,"seconds"].to_numpy()
            centers=np.rint(times*120).astype(int)
            centers=centers[(centers>=240)&(centers+240<data.shape[-1])]
            if len(centers)<a.trials:
                raise ValueError(f"Too few valid trials: {s} {w}")
            for c in r.choice(centers,a.trials,replace=False):
                rows.append((ci,int(c)))
        # Save only aggregated per-concept vectors, keeping subjects independent.
        sums={}; individual={}; counts=np.zeros(len(words),int)
        for start in range(0,len(rows),a.batch):
            b=rows[start:start+a.batch]
            ci=np.array([v[0] for v in b])
            positive=np.stack([data[:,c-90:c+150] for _,c in b])
            negative=np.stack([data[:,c-240:c] for _,c in b])
            # Event-relative 100-500 ms raw baseline, 4 time bins.
            rawpos=positive[:,:,102:150].reshape(len(b),41,4,12).mean(-1).reshape(len(b),-1)
            rawneg=negative[:,:,180:228].reshape(len(b),41,4,12).mean(-1).reshape(len(b),-1)
            feats={"raw":rawpos,"pre_raw":rawneg}
            with torch.inference_mode():
                for prefix,arr,lo,hi in [("",positive,26,38),("pre_",negative,45,57)]:
                    z=model(torch.from_numpy(arr).to(device),output_hidden_states=True)
                    for li in LAYERS:
                        h=z.hidden_states[li]
                        if h.shape[1]<hi:
                            raise ValueError(f"Unexpected frame count {h.shape}")
                        feats[prefix+f"L{li}"]=h[:,lo:hi].mean(1).float().cpu().numpy()
            for k,v in feats.items():
                if not np.isfinite(v).all():
                    raise ValueError(f"Nonfinite {k}")
                if k not in sums:
                    sums[k]=np.zeros((len(words),v.shape[-1]),np.float64)
                np.add.at(sums[k],ci,v)
                individual.setdefault(k,[]).append(v.astype(np.float32))
            np.add.at(counts,ci,1)
            if start%(a.batch*20)==0:
                print(f"[EEG {s}] {start}/{len(rows)}",flush=True)
        agg={k:(v/counts[:,None]).astype(np.float32) for k,v in sums.items()}
        agg.update({"trials_"+k:np.concatenate(v).reshape(len(words),a.trials,-1) for k,v in individual.items()})
        np.savez_compressed(cache,**agg)
        all_subjects.append(agg)
        print("[saved]",cache,flush=True)
    np.savez_compressed(a.out/"eeg.npz",words=words,ids=ids,subjects=np.array(a.subjects),
                        **{k:np.stack([v[k] for v in all_subjects]) for k in all_subjects[0]})
    save_json(a.out/"eeg_meta.json",config)


def load_lm(a):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    device="cuda" if torch.cuda.is_available() else "cpu"
    tok=AutoTokenizer.from_pretrained(a.lm)
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device=="cuda" else torch.float32
    lm=AutoModelForCausalLM.from_pretrained(a.lm,torch_dtype=dtype).eval().to(device)
    lm.requires_grad_(False)
    prompt=tok(PROMPT,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
    return torch,tok,lm,prompt


def block(lm,a):
    return lm.model.layers[a.lm_layer-1]


def replace(out,h):
    return (h,*out[1:]) if isinstance(out,tuple) else h


def tensor(out):
    return out[0] if isinstance(out,tuple) else out


def lens(a):
    with np.load(a.out/"eeg.npz",allow_pickle=False) as z:
        words,ids=z["words"],z["ids"]
    torch,tok,lm,prompt=load_lm(a)
    for w,i in zip(words,ids):
        assert tok.encode(PROMPT+" "+w,add_special_tokens=False)==prompt[0].tolist()+[int(i)]
    saved={}
    def hook(m,args,out):
        h=tensor(out).detach().requires_grad_(True)
        saved["h"]=h
        return replace(out,h)
    handle=block(lm,a).register_forward_hook(hook)
    try:
        # All weights frozen; differentiate only through suffix from captured residual.
        logits=lm(prompt,use_cache=False).logits[0,-1].float()
        h=saved["h"]
        rows=[]
        for j,i in enumerate(ids):
            g=torch.autograd.grad(logits[int(i)],h,retain_graph=j<len(ids)-1)[0]
            rows.append(g[0,-1].float().cpu().numpy())
            if j%16==0: print("[J]",j,len(ids),flush=True)
    finally:
        handle.remove()
    np.savez_compressed(a.out/"lens.npz",words=words,ids=ids,J=np.stack(rows),
                        layer=a.lm_layer,model=a.lm,prompt=PROMPT,revision=str(getattr(lm.config,"_commit_hash","unknown")))
    print("[saved] lens.npz",flush=True)


def split(a,n):
    perm=rng(a).permutation(n)
    k=max(5,n//4)
    return np.sort(perm[k:]),np.sort(perm[:k])


def inputs(a):
    e=np.load(a.out/"eeg.npz",allow_pickle=False)
    l=np.load(a.out/"lens.npz",allow_pickle=False)
    if not np.array_equal(e["words"],l["words"]) or not np.array_equal(e["ids"],l["ids"]):
        raise ValueError("EEG and lens vocabularies differ; rerun lens")
    if str(l["model"])!=a.lm or int(l["layer"])!=a.lm_layer:
        raise ValueError("Lens model/layer mismatch")
    tr,te=split(a,len(e["words"]))
    return e,l,tr,te


def analyze(a):
    e,l,tr,te=inputs(a)
    y=l["J"].astype(float)
    test=e["subjects"][-1]
    r=rng(a)
    result=dict(train_subjects=e["subjects"][:-1].tolist(),test_subject=str(test),
                train_words=e["words"][tr].tolist(),test_words=e["words"][te].tolist(),
                candidate_count=len(te),null_repeats=a.permutations,arms={})
    for key in e.files:
        if key in ("words","ids","subjects") or key.startswith("trials_"): continue
        train=e[key][:-1].mean(0).astype(float)
        ev=e[key][-1].astype(float)
        gx,gy=gram(ev[te]),gram(y[te])
        observed=corr(gx,gy)
        null=[]
        for _ in range(a.permutations):
            p=r.permutation(len(te))
            null.append(corr(gx,gy[np.ix_(p,p)]))
        arm=dict(gram=observed,gram_null_mean=float(np.mean(null)),
                 gram_p=(1+sum(v>=observed for v in null))/(1+len(null)))
        # Independent subjects, unseen concept names, candidate set contains only unseen concepts.
        target=y[te]-y[tr].mean(0)
        for method in ("ridge","procrustes"):
            def evaluate(yy):
                pred=fit(train[tr],yy,method)(ev[te])-y[tr].mean(0)
                return metrics(ranks(unit(pred)@unit(target).T,np.arange(len(te))))
            real=evaluate(y[tr])
            sh=[evaluate(y[r.permutation(tr)]) for _ in range(a.permutations)]
            trial_key="trials_"+key
            trial_metrics=None
            if trial_key in e.files:
                individual=e[trial_key][-1,te].astype(float)
                trial_pred=fit(train[tr],y[tr],method)(individual.reshape(-1,individual.shape[-1]))-y[tr].mean(0)
                trial_metrics=metrics(ranks(unit(trial_pred)@unit(target).T,np.repeat(np.arange(len(te)),individual.shape[1])))
            arm[method]=dict(real=real,single_trial=trial_metrics,shuffled_top1=float(np.mean([m["top1"] for m in sh])),
                             shuffled_median_rank=float(np.mean([m["median_rank"] for m in sh])),
                             top1_p=(1+sum(m["top1"]>=real["top1"] for m in sh))/(1+len(sh)))
        if a.senses:
            with np.load(a.senses,allow_pickle=False) as s:
                for tag in ("L","V","A"):
                    lookup={str(w):i for i,w in enumerate(s["words_"+tag])}
                    ix=[i for i in te if str(e["words"][i]) in lookup]
                    if len(ix)<5: continue
                    v=s["V_"+tag][[lookup[str(e["words"][i])] for i in ix]]
                    g1,g2=gram(ev[ix]),gram(v)
                    obs=corr(g1,g2); ns=[]
                    for _ in range(a.permutations):
                        p=r.permutation(len(ix)); ns.append(corr(g1,g2[np.ix_(p,p)]))
                    arm["PlatonicSense_"+tag]=dict(n=len(ix),gram=obs,p=(1+sum(v>=obs for v in ns))/(1+len(ns)))
        result["arms"][key]=arm
        print(key,"Gram",round(observed,3),"ridge",arm["ridge"]["real"],flush=True)
    save_json(a.out/"analysis.json",result)


def steer(a):
    e,l,tr,te=inputs(a)
    y=l["J"].astype(float)
    if a.arm not in e.files or a.arm in ("words","ids","subjects") or a.arm.startswith("trials_"):
        raise ValueError(f"Unknown feature arm {a.arm}; available: {e.files}")
    train=e[a.arm][:-1].mean(0).astype(float)
    ev=e[a.arm][-1].astype(float)
    # Center target directions using only train concepts, preserving discriminative residue.
    mu=y[tr].mean(0)
    pred=fit(train[tr],y[tr])(ev[te])-mu
    r=rng(a)
    shuffled=[fit(train[tr],y[r.permutation(tr)])(ev[te])-mu for _ in range(a.steer_nulls)]
    torch,tok,lm,prompt=load_lm(a)
    if str(l["revision"])!=str(getattr(lm.config,"_commit_hash","unknown")):
        raise ValueError("Qwen revision changed; rerun lens")
    candidate=torch.as_tensor(e["ids"][te],device=prompt.device)
    captured={}
    def cap(m,args,out):
        captured["norm"]=tensor(out)[0,-1].float().norm().item()
    h=block(lm,a).register_forward_hook(cap)
    with torch.inference_mode():
        baseline=lm(prompt,use_cache=False).logits[0,-1,candidate].float().cpu().numpy()
    h.remove()
    strength=captured["norm"]*a.gain
    def measure(v):
        scores=[]
        v=unit(v)*strength
        with torch.inference_mode():
            for i in range(0,len(v),a.batch):
                dv=torch.as_tensor(v[i:i+a.batch],device=prompt.device)
                def patch(m,args,out):
                    z=tensor(out).clone()
                    z[:,-1]+=dv.to(z.dtype)
                    return replace(out,z)
                h=block(lm,a).register_forward_hook(patch)
                try:
                    logits=lm(prompt.expand(len(dv),-1),use_cache=False).logits[:,-1,candidate]
                    scores.append(logits.float().cpu().numpy())
                finally:
                    h.remove()
        absolute=np.concatenate(scores)
        delta=absolute-baseline
        n=len(delta); idx=np.arange(n)
        rel=delta[idx,idx]-(delta.sum(1)-delta[idx,idx])/(n-1)
        return dict(delta=metrics(ranks(delta,idx)),absolute=metrics(ranks(absolute,idx)),
                    mean_relative_logit_gain=float(rel.mean()),per_word_gain=rel.tolist())
    result=dict(arm=a.arm,layer=a.lm_layer,gain=a.gain,strength=strength,
                words=e["words"][te].tolist(),test_subject=str(e["subjects"][-1]),
                no_patch=metrics(ranks(np.broadcast_to(baseline,(len(te),len(te))),np.arange(len(te)))),
                mapped=measure(pred),oracle=measure(y[te]-mu),shuffled=[measure(v) for v in shuffled])
    save_json(a.out/"steer.json",result)
    print("[steer]",result["mapped"]["delta"],"oracle",result["oracle"]["delta"],flush=True)



def state(a):
    """Native activation transplant: a real text state is the oracle, never the EEG input."""
    e,l,tr,te=inputs(a)
    if a.arm not in e.files or a.arm in ("words","ids","subjects") or a.arm.startswith("trials_"):
        raise ValueError(f"Unknown feature arm {a.arm}; available: {e.files}")
    train=e[a.arm][:-1].mean(0).astype(float)
    ev=e[a.arm][-1].astype(float)
    torch,tok,lm,_=load_lm(a)
    prefix=tok.encode("Concept:",add_special_tokens=False)
    suffix=tok.encode("\nThe concept is",add_special_tokens=False)
    placeholder=tok.encode(" something",add_special_tokens=False)
    if len(placeholder)!=1:
        raise ValueError("Choose a one-token placeholder")
    pos=len(prefix)
    device=next(lm.parameters()).device
    def prompts(ids):
        return torch.tensor([prefix+[int(i)]+suffix for i in ids],device=device)
    neutral=prompts(placeholder)
    captured=[]
    def capture(m,args,out):
        captured.append(tensor(out)[:,pos].detach().float().cpu().numpy())
    h=block(lm,a).register_forward_hook(capture)
    try:
        with torch.inference_mode():
            for i in range(0,len(e["ids"]),a.batch):
                lm(prompts(e["ids"][i:i+a.batch]),use_cache=False)
    finally:
        h.remove()
    native=np.concatenate(captured)
    pred=fit(train[tr],native[tr])(ev[te])
    r=rng(a)
    sh=[fit(train[tr],native[r.permutation(tr)])(ev[te]) for _ in range(a.steer_nulls)]
    cand=torch.as_tensor(e["ids"][te],device=device)
    with torch.inference_mode():
        baseline=lm(neutral,use_cache=False).logits[0,-1,cand].float().cpu().numpy()
    def measure(v):
        scores=[]; top=[]
        with torch.inference_mode():
            for i in range(0,len(v),a.batch):
                z=torch.as_tensor(v[i:i+a.batch],device=device)
                def patch(m,args,out):
                    out2=tensor(out).clone()
                    out2[:,pos]=z.to(out2.dtype)
                    return replace(out,out2)
                h=block(lm,a).register_forward_hook(patch)
                try:
                    logits=lm(neutral.expand(len(z),-1),use_cache=False).logits[:,-1].float()
                    scores.append(logits[:,cand].cpu().numpy())
                    top.extend([tok.decode([int(j)]) for j in logits.argmax(-1)])
                finally:
                    h.remove()
        absolute=np.concatenate(scores)
        delta=absolute-baseline
        idx=np.arange(len(delta))
        return dict(absolute=metrics(ranks(absolute,idx)),delta=metrics(ranks(delta,idx)),
                    top_full_vocab=top)
    result=dict(arm=a.arm,layer=a.lm_layer,words=e["words"][te].tolist(),
                test_subject=str(e["subjects"][-1]),
                no_patch=metrics(ranks(np.broadcast_to(baseline,(len(te),len(te))),np.arange(len(te)))),
                mapped=measure(pred),oracle=measure(native[te]),shuffled=[measure(v) for v in sh])
    save_json(a.out/"state.json",result)
    print("[state]",result["mapped"]["absolute"],"oracle",result["oracle"]["absolute"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["smoke","download","extract","lens","analyze","steer","state","all"])
    p.add_argument("--data",type=Path,default=Path("data/ds003825"))
    p.add_argument("--out",type=Path,default=Path("runs"))
    p.add_argument("--subjects",default="01,02,03")
    p.add_argument("--concepts",type=int,default=80)
    p.add_argument("--trials",type=int,default=8)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--senses",type=Path)
    p.add_argument("--encoder",default=EEG_MODEL)
    p.add_argument("--encoder-revision",default="7f07061")
    p.add_argument("--trust-remote-code",action="store_true")
    p.add_argument("--onset",choices=["auto","samples","seconds"],default="auto")
    p.add_argument("--lm",default=LM_MODEL)
    p.add_argument("--lm-layer",type=int,default=8,help="1-based block output")
    p.add_argument("--permutations",type=int,default=99)
    p.add_argument("--steer-nulls",type=int,default=5)
    p.add_argument("--gain",type=float,default=.15)
    p.add_argument("--arm",default="L12",help="Feature key in eeg.npz (e.g. L12, ubm_1s, ubm_8s)")
    a=p.parse_args()
    a.subjects=[s.strip().zfill(2) for s in a.subjects.split(",")]
    if len(set(a.subjects))!=len(a.subjects) or len(a.subjects)<2:
        p.error("Need at least two distinct subjects")
    if min(a.batch,a.trials,a.concepts,a.permutations,a.steer_nulls,a.lm_layer)<1:
        p.error("Positive counts required")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.stage=="all":
        for fn in (smoke,download,extract,lens,analyze,steer,state): fn(a)
    else:
        globals()[a.stage](a)

if __name__=="__main__":
    main()

