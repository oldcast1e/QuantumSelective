# -*- coding: utf-8 -*-
"""Spike (exploratory, not frozen): matched-cost coverage of staged ladders against fixed budgets when the
margins are contracted, with and without a per-round charge.

Question. Is there a regime in which adaptive measurement gains coverage at matched cost on the stored tasks,
and does the gain survive a per-round charge chi when the ladder has few stages?

Inputs. Development split only (`p_exact_dev`, `y_dev`) of the stored dumps `results/instances/cc_<tag>_seed<k>.npz`.
No calibration or test array is read. Nothing in `results/` is written.

Method. Exact expectations, no Monte Carlo. Every policy is tabulated on a grid of class-1 probabilities
(acceptance probability, probability of accepting with label 1, expected shots, expected rounds) and the
development inputs are evaluated by linear interpolation. Margin contraction: p' = 1/2 + f (p - 1/2) with the
labels unchanged (a uniform contraction, as produced by a global depolarizing channel on the readout).
Selection is an oracle on the development split: the largest expected coverage among the configurations of a
family whose expected selective risk is at most alpha = rho * (development error of the infinite-shot rule)
and whose expected cost (shots + chi * rounds) is at most B. There is no certification step, so the numbers
are a feasibility signal and not results.

Run from the project root:
    python scripts/90_spike/a10_spike_shot_limited_regime.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binom
from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))
from cc_risk_control import cp_bounds, margin_interval, LAMBDA_GRID, DSHOT_GRID  # noqa: E402

INST = ROOT / "results" / "instances"
PG = np.linspace(0.0, 1.0, 1001)

DESIGNS = {
    "L5": [64, 128, 256, 512, 1024],     # the manuscript ladder
    "L3": [64, 256, 1024],
    "L2": [64, 1024],
    "L4lo": [16, 64, 256, 1024],
    "L2lo": [32, 512],
}
FIXED_M = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
F_LIST = [1.0, 0.7, 0.5, 0.35, 0.25]
B_LIST = [64, 128, 256, 512, 1024]
CHI_LIST = [0, 64]
RHO_LIST = [0.8, 1.2]
TAGS = ["sb_ts", "mg_ts", "q12_ts"]


def stage_masks(M: int, lam: float, eta: float):
    k = np.arange(M + 1, dtype=float)
    lo, hi = cp_bounds(k, M, eta)
    und, ove = margin_interval(lo, hi)
    acc = und > lam
    dfr = (ove < lam) & ~acc
    lab1 = (2 * k) >= M
    return acc, dfr, lab1


def ladder_table(stages, lam: float, dshot: float):
    """Per grid probability: accept prob, accept-with-label-1 prob, expected shots, expected rounds."""
    eta = dshot / len(stages)
    G = len(PG)
    a = np.zeros(G)
    a1 = np.zeros(G)
    n = np.zeros(G)
    r = np.zeros(G)
    f = binom.pmf(np.arange(stages[0] + 1)[None, :], stages[0], PG[:, None])
    for s, M in enumerate(stages):
        acc, dfr, lab1 = stage_masks(M, lam, eta)
        pa = f[:, acc].sum(axis=1)
        pa1 = f[:, acc & lab1].sum(axis=1)
        pd = f[:, dfr].sum(axis=1)
        a += pa
        a1 += pa1
        cont = ~(acc | dfr)
        stop = pa + pd
        if s == len(stages) - 1:
            stop = stop + f[:, cont].sum(axis=1)
            n += M * stop
            r += (s + 1) * stop
            break
        n += M * stop
        r += (s + 1) * stop
        inc = stages[s + 1] - M
        pm = binom.pmf(np.arange(inc + 1)[None, :], inc, PG[:, None])
        fn = np.zeros((G, stages[s + 1] + 1))
        for k in np.nonzero(cont)[0]:
            fn[:, k:k + inc + 1] += f[:, k:k + 1] * pm
        f = fn
    return a, a1, n, r


def build_tables():
    lad = {}
    for name, stages in DESIGNS.items():
        rows = []
        for dshot in DSHOT_GRID:
            for lam in LAMBDA_GRID:
                rows.append(ladder_table(stages, float(lam), float(dshot)))
        lad[name] = np.array(rows)            # (60, 4, G)
    fa, fa1, fm = [], [], []
    for M in FIXED_M:
        pm = binom.pmf(np.arange(M + 1)[None, :], M, PG[:, None])
        for dshot in DSHOT_GRID:
            for lam in LAMBDA_GRID:
                acc, _, lab1 = stage_masks(M, float(lam), float(dshot))
                fa.append(pm[:, acc].sum(axis=1))
                fa1.append(pm[:, acc & lab1].sum(axis=1))
                fm.append(M)
    return lad, np.array(fa), np.array(fa1), np.array(fm, dtype=float)


def interp_rows(T, p):
    """T: (C, G) table on PG; p: (n,) -> (C, n) by linear interpolation."""
    x = np.clip(p, 0.0, 1.0) * (len(PG) - 1)
    i = np.minimum(np.floor(x).astype(int), len(PG) - 2)
    w = x - i
    return T[:, i] * (1.0 - w) + T[:, i + 1] * w


def family_points(a, a1, y):
    """a, a1: (C, n). Returns coverage (C,), selective risk (C,) (nan when nothing is accepted)."""
    err = np.where(y[None, :] == 1, a - a1, a1)
    cov = a.mean(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        risk = err.sum(axis=1) / a.sum(axis=1)
    return cov, risk


def best_cov(cov, risk, cost, alpha, B):
    ok = (risk <= alpha) & (cost <= B) & (cov > 0)
    return float(cov[ok].max()) if ok.any() else 0.0


def tci(x):
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    if len(x) < 2 or float(x.std(ddof=1)) == 0.0:
        return m, m, m
    h = float(tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", type=str, default=str(HERE / "outputs" / "a10_spike_shot_limited_regime.json"))
    args = ap.parse_args(argv)

    t0 = time.time()
    lad, fa, fa1, fm = build_tables()
    print(f"tables built in {time.time() - t0:.1f} s", flush=True)

    out = {"designs": DESIGNS, "fixed_M": FIXED_M, "note": "development split only, oracle selection, exact expectations",
           "cells": []}
    for tag in TAGS:
        per_seed = []
        for seed in range(args.seeds):
            d = np.load(INST / f"cc_{tag}_seed{seed}.npz", allow_pickle=True)
            p = np.asarray(d["p_exact_dev"], dtype=float)[:, 1]
            y = np.asarray(d["y_dev"]).astype(int)
            per_seed.append((p, y))
        for rho in RHO_LIST:
            for chi in CHI_LIST:
                print(f"\n== {tag}  rho={rho}  chi={chi}  (cell: fixed coverage | L5 gain (positive seeds) | "
                      f"best design gain [95% t] (positive seeds))")
                for f in F_LIST:
                    line = [f"f={f:<4}"]
                    for B in B_LIST:
                        cf, gains = [], {k: [] for k in DESIGNS}
                        for (p, y) in per_seed:
                            alpha = rho * float(((p >= 0.5).astype(int) != y).mean())
                            pf = 0.5 + f * (p - 0.5)
                            cov_f, risk_f = family_points(interp_rows(fa, pf), interp_rows(fa1, pf), y)
                            c_fix = best_cov(cov_f, risk_f, fm + chi, alpha, B)
                            cf.append(c_fix)
                            for name in DESIGNS:
                                T = lad[name]
                                a = interp_rows(T[:, 0, :], pf)
                                a1 = interp_rows(T[:, 1, :], pf)
                                cost = interp_rows(T[:, 2, :], pf).mean(axis=1) + chi * interp_rows(T[:, 3, :], pf).mean(axis=1)
                                cov_l, risk_l = family_points(a, a1, y)
                                gains[name].append(best_cov(cov_l, risk_l, cost, alpha, B) - c_fix)
                        stats = {k: tci(v) for k, v in gains.items()}
                        best = max(stats, key=lambda k: stats[k][0])
                        m5 = stats["L5"][0]
                        pos5 = int((np.array(gains["L5"]) > 0).sum())
                        mb, lo, hi = stats[best]
                        posb = int((np.array(gains[best]) > 0).sum())
                        line.append(f"B={B}: {np.mean(cf):.3f} | {m5:+.3f}({pos5}) | {best} {mb:+.3f}[{lo:+.3f},{hi:+.3f}]({posb})")
                        out["cells"].append({"tag": tag, "rho": rho, "chi": chi, "f": f, "B": B,
                                             "fixed_cov_mean": float(np.mean(cf)),
                                             "gain": {k: {"mean": stats[k][0], "lo": stats[k][1], "hi": stats[k][2],
                                                          "positive": int((np.array(gains[k]) > 0).sum())}
                                                      for k in DESIGNS}})
                    print("  " + "\n         ".join(line), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {args.out}  ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
