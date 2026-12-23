# -*- coding: utf-8 -*-
"""W2 verification: is the adaptive shot ladder dominated by a CERTIFIED FIXED-shot policy?

The audit (fable, 2026-11-10) claims a single-stage fixed M=128 Clopper-Pearson rule,
certified through the identical LTT pipeline, reaches ~97.6% of the ladder's coverage at
128 shots versus the ladder's ~323. If true, the headline "68.5% savings" is an artifact
of comparing against the ladder's own maximum (1024) rather than against a fair baseline.

This script reproduces that comparison independently.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cc_risk_control import (cp_bounds, margin_interval, simulate_trajectory, apply_rule,
                             LAMBDA_GRID, DSHOT_GRID, L_GRID, DELTA_FWER, STAGES, MMAX, RESULTS)


def fixed_rule(p_exact, M, lam, dshot, rng):
    """Single-stage fixed-M Clopper-Pearson rule (same accept/defer logic, no escalation)."""
    k = rng.binomial(M, p_exact[:, 1]).astype(float)
    lo, hi = cp_bounds(k, M, dshot)          # full delta budget: only one stage, no union bound
    und, _ = margin_interval(lo, hi)
    accept = und > lam
    pred = (k / M >= 0.5).astype(np.int8)
    return accept, pred


def certify(sim_cal, y_cal, alpha, n_grid):
    """LTT over the same (lambda x dshot) grid. sim_cal(lam, dshot) -> (accept, pred)."""
    thresh = DELTA_FWER / n_grid
    best = None
    for dsh in DSHOT_GRID:
        for lam in LAMBDA_GRID:
            acc, pred = sim_cal(lam, dsh)
            m = int(acc.sum())
            if m == 0:
                continue
            k = int((pred[acc] != y_cal[acc]).sum())
            if binom.cdf(k, m, alpha) <= thresh and (best is None or m > best[0]):
                best = (m, lam, dsh)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q12")
    ap.add_argument("--alpha-scale", type=float, default=0.8)
    a = ap.parse_args()

    files = sorted(glob.glob(str(RESULTS / "instances" / f"cc_{a.tag}_seed*.npz")))
    policies = [("fixed M=64", 64), ("fixed M=128", 128), ("fixed M=256", 256),
                ("fixed M=512", 512), ("fixed M=1024", 1024)]

    print(f"W2 VERIFICATION  ({len(files)} seeds, alpha = {a.alpha_scale} x dev risk, "
          f"grid L={L_GRID}, delta={DELTA_FWER})")
    print()
    agg = {name: {"cov": [], "risk": [], "shots": [], "cert": 0} for name, _ in policies}
    agg["adaptive ladder"] = {"cov": [], "risk": [], "shots": [], "cert": 0}

    for f in files:
        d = np.load(f)
        seed = int(d["seed"])
        yd, yc, yt = (d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int))
        alpha = a.alpha_scale * float((d["p_exact_dev"].argmax(1) != yd).mean())

        # --- fixed-M policies ---
        for name, M in policies:
            rc = np.random.default_rng(1000 + seed)
            best = certify(lambda lam, dsh: fixed_rule(d["p_exact_cal"], M, lam, dsh, rc),
                           yc, alpha, L_GRID)
            if best is None:
                continue
            rt = np.random.default_rng(2000 + seed)
            acc, pred = fixed_rule(d["p_exact_test"], M, best[1], best[2], rt)
            if not acc.any():
                continue
            agg[name]["cert"] += 1
            agg[name]["cov"].append(float(acc.mean()))
            agg[name]["risk"].append(float((pred[acc] != yt[acc]).mean()))
            agg[name]["shots"].append(float(M))

        # --- adaptive ladder (reference) ---
        rc = np.random.default_rng(1000 + seed)
        traj = simulate_trajectory(d["p_exact_cal"], rc)
        best = certify(lambda lam, dsh: apply_rule(traj, lam, dsh)[:2], yc, alpha, L_GRID)
        if best is not None:
            rt = np.random.default_rng(2000 + seed)
            acc, pred, sh = apply_rule(simulate_trajectory(d["p_exact_test"], rt), best[1], best[2])
            if acc.any():
                agg["adaptive ladder"]["cert"] += 1
                agg["adaptive ladder"]["cov"].append(float(acc.mean()))
                agg["adaptive ladder"]["risk"].append(float((pred[acc] != yt[acc]).mean()))
                agg["adaptive ladder"]["shots"].append(float(sh.mean()))

    print(f"  {'policy':>18} {'cert':>6} {'coverage':>10} {'test risk':>11} {'shots/inst':>11} "
          f"{'cov per 100 shots':>18}")
    print("  " + "-" * 80)
    order = [n for n, _ in policies] + ["adaptive ladder"]
    for name in order:
        g = agg[name]
        if not g["cov"]:
            print(f"  {name:>18} {g['cert']:>4}/20   -- none certified --")
            continue
        cov, sh = float(np.mean(g["cov"])), float(np.mean(g["shots"]))
        print(f"  {name:>18} {g['cert']:>4}/20 {cov:>10.3f} {np.mean(g['risk']):>11.4f} "
              f"{sh:>11.1f} {100*cov/sh:>18.4f}")

    out = {k: {kk: (float(np.mean(vv)) if isinstance(vv, list) and vv else vv)
               for kk, vv in g.items()} for k, g in agg.items()}
    (RESULTS / f"cc_fixed_shot_baseline_{a.tag}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  wrote {RESULTS / f'cc_fixed_shot_baseline_{a.tag}.json'}")


if __name__ == "__main__":
    main()
