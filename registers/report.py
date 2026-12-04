"""REPORT.md for the register stage."""
from __future__ import annotations

import json
from pathlib import Path


def _j(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def _f(x, n=3):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def write(out: Path, a):
    L = [f"# PlatonicBrain stage 2 — registers, sub-{a.subject} (`{a.name}`)\n",
         "Classification is the fuel gauge; causal J-space transfer is the experiment. "
         "The first experiment (run.py, runs/) is unchanged.\n"]
    T = _j(out / "train.json")
    if T:
        L.append("## 1. Fuel gauge A — decoding held-out images (every repetition of a held-out image is "
                 "on the test side)\n")
        L.append("| readout | register | classes | chance | majority | top-1 | top-1 (reps averaged) | balanced | p vs majority |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for arm, regs in T["results"].items():
            for reg, r in regs.items():
                L.append(f"| {arm} | {reg} | {r['classes']} | {_f(r['chance'])} | {_f(r['majority'])} | "
                         f"{_f(r['top1'])} | {_f(r.get('top1_averaged_reps'))} | {_f(r['balanced_acc'])} | "
                         f"{r['p_vs_majority']:.1e} |")
        L.append("")
    Lj = _j(out / "lens.json")
    if Lj:
        L.append(f"## 2. Fuel gauge B — each register steered by its own J-vector "
                 f"(lens at encoder layer {Lj['lens_layer']}, heads read layer {Lj['read_layer']})\n")
        L.append("Paper analog: own-vector top-1 92-100%, side-effect rho ~0.70 vs ~0 shuffled.\n")
        L.append("| readout | register | own-vector top-1 | chance | rel. logit change | side-effect rho | shuffled |")
        L.append("|---|---|---|---|---|---|---|")
        for arm, regs in Lj.items():
            if not isinstance(regs, dict) or arm in ("norms",):
                continue
            for reg, r in regs.items():
                L.append(f"| {arm} | {reg} | {_f(r['top1_by_shift'], 2)} | {_f(r['chance_top1'])} | "
                         f"{_f(r['rel_logit_change'], 2)} | {_f(r['side_effect_spearman'], 2)} | "
                         f"{_f(r['side_effect_spearman_shuffled'], 2)} |")
        L.append(f"\nIdentity fuel gauge: **{'PASS' if Lj['identity_fuel_gauge_passed'] else 'FAIL'}** "
                 "(identity decodes above majority at p<0.01, steers itself to top-1 >= 50%, "
                 "and its side effects beat the shuffled prediction by > 0.1).\n")
    for arm in ("registers", "registers_mix"):
        Tr = _j(out / f"transfer_{arm}.json")
        if not Tr:
            continue
        L.append(f"## 3. Transfer — EEG `{arm}` identity J-space vs {Tr['lm']} "
                 f"({Tr['n_fit']} fitting concepts, {Tr['n_test']} held-out)\n")
        for depth, r in Tr["depths"].items():
            L.append(f"**LM depth {depth} — map-free (debiased CKA, null95)**: " + ", ".join(
                f"{k} {_f(v['cka'])} ({_f(v['cka_null95'])})" for k, v in r["map_free"].items()) + "\n")
            for direc in ("eeg_to_lm", "lm_to_eeg"):
                L.append(f"*{direc.replace('_', ' ')}*\n")
                L.append("| map | top-1 (shift) | median rank | side-effect rho |")
                L.append("|---|---|---|---|")
                for name, m in r[direc].items():
                    L.append(f"| {name} | {_f(m['top1_by_shift'], 2)} | {_f(m['median_target_rank'], 0)} | "
                             f"{_f(m.get('side_effect_spearman'), 2)} |")
                L.append("")
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("[report]", out / "REPORT.md")
