# -*- coding: utf-8 -*-
"""Spike (exploratory, not frozen): target sweep for the matched-cost comparison of a10, with the
always-answer reference.

Questions.
1. From which risk target (alpha = rho * development error of the infinite-shot rule) does a staged ladder gain
   coverage over fixed budgets at matched expected cost, with and without a per-round charge chi?
2. At those targets, does the policy that answers every input with a fixed number of shots (no margin gate,
   no faithfulness guarantee) already meet the target? If it does, the gain of question 1 is a gain inside the
   family of margin-gated policies (the family that carries the shot-faithfulness guarantee) and not a gain
   over every conceivable policy.

Inputs. Development split only (`p_exact_dev`, `y_dev`) of `results/instances/cc_<tag>_seed<k>.npz`.
No calibration or test array is read. Nothing in `results/` is written. Oracle selection, exact expectations,
no certification step: a feasibility signal, not a result.

Run from the project root:
    python scripts/90_spike/a10b_spike_target_sweep.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a10_spike_shot_limited_regime as base  # noqa: E402

RHO_LIST = [0.8, 0.9, 1.0, 1.1, 1.2]
CHI_LIST = [0, 64]
F_LIST = [1.0, 0.5]
B_LIST = [256, 512]
ALWAYS_M = [64, 128, 256, 512, 1024]
SEEDS = 20


def always_answer_table():
    """(len(ALWAYS_M), G): probability that the majority label of M shots is 1 (ties to label 1)."""
    rows = []
    for M in ALWAYS_M:
        k = np.arange(M + 1)
        pm = binom.pmf(k[None, :], M, base.PG[:, None])
        rows.append(pm[:, (2 * k) >= M].sum(axis=1))
    return np.array(rows)


def main():
    t0 = time.time()
    lad, fa, fa1, fm = base.build_tables()
    aa = always_answer_table()
    print(f"tables built in {time.time() - t0:.1f} s", flush=True)

    out = {"note": "development split only, oracle selection, exact expectations",
           "rho": RHO_LIST, "chi": CHI_LIST, "f": F_LIST, "B": B_LIST, "always_M": ALWAYS_M,
           "always_answer": [], "cells": []}

    for tag in base.TAGS:
        data = []
        for seed in range(SEEDS):
            d = np.load(base.INST / f"cc_{tag}_seed{seed}.npz", allow_pickle=True)
            p = np.asarray(d["p_exact_dev"], dtype=float)[:, 1]
            y = np.asarray(d["y_dev"]).astype(int)
            data.append((p, y))
        for f in F_LIST:
            # per seed: base error, always-answer risks, family points
            pts = []
            ratios = []
            for (p, y) in data:
                err = float(((p >= 0.5).astype(int) != y).mean())
                pf = 0.5 + f * (p - 0.5)
                a1 = base.interp_rows(aa, pf)                              # (len(M), n)
                risk_all = np.where(y[None, :] == 1, 1.0 - a1, a1).mean(axis=1)
                ratios.append(risk_all / err)
                cov_f, risk_f = base.family_points(base.interp_rows(fa, pf), base.interp_rows(fa1, pf), y)
                fam = {}
                for name in base.DESIGNS:
                    T = lad[name]
                    a = base.interp_rows(T[:, 0, :], pf)
                    a1l = base.interp_rows(T[:, 1, :], pf)
                    cov_l, risk_l = base.family_points(a, a1l, y)
                    shots = base.interp_rows(T[:, 2, :], pf).mean(axis=1)
                    rounds = base.interp_rows(T[:, 3, :], pf).mean(axis=1)
                    fam[name] = (cov_l, risk_l, shots, rounds)
                pts.append((err, risk_all, cov_f, risk_f, fam))
            ratios = np.array(ratios)                                      # (seeds, len(M))
            rm = ratios.mean(axis=0)
            rx = ratios.max(axis=0)
            print(f"\n== {tag}  f={f}  always-answer risk / base error (mean, max over seeds): "
                  + "  ".join(f"M={M}: {a:.3f}, {b:.3f}" for M, a, b in zip(ALWAYS_M, rm, rx)), flush=True)
            out["always_answer"].append({"tag": tag, "f": f, "ratio_mean": rm.tolist(), "ratio_max": rx.tolist()})
            for chi in CHI_LIST:
                for B in B_LIST:
                    afford = [i for i, M in enumerate(ALWAYS_M) if M + chi <= B]
                    line = [f"  chi={chi:<3} B={B:<4}"]
                    for rho in RHO_LIST:
                        cf, gains = [], {k: [] for k in base.DESIGNS}
                        aa_ok = 0
                        for (err, risk_all, cov_f, risk_f, fam) in pts:
                            alpha = rho * err
                            if afford and risk_all[afford[-1]] <= alpha:
                                aa_ok += 1
                            c_fix = base.best_cov(cov_f, risk_f, fm + chi, alpha, B)
                            cf.append(c_fix)
                            for name, (cov_l, risk_l, shots, rounds) in fam.items():
                                gains[name].append(base.best_cov(cov_l, risk_l, shots + chi * rounds, alpha, B) - c_fix)
                        stats = {k: base.tci(v) for k, v in gains.items()}
                        best = max(stats, key=lambda k: stats[k][0])
                        mb, lo, hi = stats[best]
                        posb = int((np.array(gains[best]) > 0).sum())
                        line.append(f"rho={rho}: fix {np.mean(cf):.3f} | {best} {mb:+.3f}[{lo:+.3f},{hi:+.3f}]({posb}) | AA ok {aa_ok}/{SEEDS}")
                        out["cells"].append({"tag": tag, "f": f, "chi": chi, "B": B, "rho": rho,
                                             "fixed_cov_mean": float(np.mean(cf)), "best_design": best,
                                             "gain_mean": mb, "gain_lo": lo, "gain_hi": hi, "positive": posb,
                                             "always_answer_feasible_seeds": aa_ok,
                                             "gain": {k: {"mean": stats[k][0], "lo": stats[k][1], "hi": stats[k][2],
                                                          "positive": int((np.array(gains[k]) > 0).sum())}
                                                      for k in base.DESIGNS}})
                    print("\n      ".join(line), flush=True)
    dst = HERE / "outputs" / "a10b_spike_target_sweep.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {dst}  ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
