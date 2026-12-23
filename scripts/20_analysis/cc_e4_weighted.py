# -*- coding: utf-8 -*-
"""E4 - cost-weighted selective loss with Hoeffding-Bentkus p-values.
Pre-registered in revision plan E4.

Loss per accepted instance, normalized to [0,1]:
    L = (c_FP * 1{yhat=1, y=0} + c_FN * 1{yhat=0, y=1}) / max(c_FP, c_FN),   c_FN > c_FP.
Weighted selective risk R_w = E[L | A=1]. LTT handles bounded non-binomial losses with the
Hoeffding-Bentkus p-value (Angelopoulos et al., LTT):
    p_HB = min( exp(-m * h1(min(Lhat, a), a)),  e * P(Bin(m, a) <= ceil(m * Lhat)) )
with h1(u, v) = u log(u/v) + (1-u) log((1-u)/(1-v)).

Question pre-registered: does the seed-15 pathology (broken model accepting above-average
coverage via majority-class margins) get CAUGHT once false negatives cost more? If at
c_FN/c_FP in {2, 5, 10} seed 15 fails to certify or loses substantial coverage relative
to healthy seeds, audit findings W3/W5 close together.

CPU only - no torch / pennylane.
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
from cc_risk_control import (LAMBDA_GRID, DSHOT_GRID, L_GRID, DELTA_FWER, RESULTS,
                             simulate_trajectory, apply_rule)

RATIOS = [1, 2, 5, 10]
FAIL_SEEDS = (9, 15)


def h1(u, v):
    u = np.clip(u, 1e-12, 1 - 1e-12); v = np.clip(v, 1e-12, 1 - 1e-12)
    return u * np.log(u / v) + (1 - u) * np.log((1 - u) / (1 - v))


def p_hb(lhat, m, a):
    """Hoeffding-Bentkus p-value for H0: E[L] > a, given mean lhat of m iid [0,1] losses."""
    if m == 0:
        return 1.0
    hoef = float(np.exp(-m * h1(min(lhat, a), a))) if lhat < a else 1.0
    bent = float(np.e * binom.cdf(int(np.ceil(m * lhat)), m, a))
    return min(hoef, bent, 1.0)


def wloss(pred, y, r):
    """Normalized weighted loss per instance: FP costs 1/r, FN costs 1 (r = c_FN/c_FP)."""
    fp = (pred == 1) & (y == 0)
    fn = (pred == 0) & (y == 1)
    return (fp * (1.0 / r) + fn * 1.0).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q12")
    ap.add_argument("--alpha-scale", type=float, default=0.8)
    a = ap.parse_args()

    files = sorted(glob.glob(str(RESULTS / "instances" / f"cc_{a.tag}_seed*.npz")))
    print(f"E4 cost-weighted selective loss  |  {len(files)} seeds, ratios {RATIOS}, "
          f"alpha_w = {a.alpha_scale} x dev full-coverage weighted loss, HB p-values")
    print()
    out = {"config": {"ratios": RATIOS, "alpha_scale": a.alpha_scale}, "by_ratio": {}}

    for r in RATIOS:
        rows = []
        for f in files:
            d = np.load(f); seed = int(d["seed"])
            yd, yc, yt = (d["y_dev"].astype(int), d["y_cal"].astype(int),
                          d["y_test"].astype(int))
            # alpha_w from dev (same derivation rule as the binary alpha, pre-registered)
            Ld = wloss(d["p_exact_dev"].argmax(1), yd, r)
            alpha_w = a.alpha_scale * float(Ld.mean())

            rng = np.random.default_rng(1000 + seed)
            traj = simulate_trajectory(d["p_exact_cal"], rng)
            th = DELTA_FWER / L_GRID
            best = None
            for dsh in DSHOT_GRID:
                for lam in LAMBDA_GRID:
                    acc, pred, _ = apply_rule(traj, lam, dsh)
                    m = int(acc.sum())
                    if m == 0:
                        continue
                    lhat = float(wloss(pred[acc], yc[acc], r).mean())
                    if p_hb(lhat, m, alpha_w) <= th and (best is None or m > best[0]):
                        best = (m, lam, dsh)
            if best is None:
                rows.append({"seed": seed, "alpha_w": alpha_w, "certified": False})
                continue
            rt = np.random.default_rng(2000 + seed)
            acc, pred, sh = apply_rule(simulate_trajectory(d["p_exact_test"], rt),
                                       best[1], best[2])
            lw = float(wloss(pred[acc], yt[acc], r).mean()) if acc.any() else float("nan")
            rows.append({"seed": seed, "alpha_w": alpha_w, "certified": True,
                         "test_cov": float(acc.mean()), "test_wloss": lw,
                         "held": bool(lw <= alpha_w)})
        ok = [x for x in rows if x["certified"]]
        fail9 = next((x for x in rows if x["seed"] == 9), None)
        fail15 = next((x for x in rows if x["seed"] == 15), None)
        healthy = [x for x in ok if x["seed"] not in FAIL_SEEDS]

        def fmt(x):
            if x is None:
                return "n/a"
            if not x["certified"]:
                return "NOT CERT"
            return f"cov {x['test_cov']:.3f}"

        print(f"  c_FN/c_FP = {r:>2}:  certified {len(ok)}/20  "
              f"held {sum(x.get('held', False) for x in ok)}/{len(ok)}  "
              f"healthy mean cov {np.mean([x['test_cov'] for x in healthy]):.3f}  |  "
              f"seed9: {fmt(fail9)}   seed15: {fmt(fail15)}")
        out["by_ratio"][str(r)] = rows

    (RESULTS / f"cc_e4_weighted_{a.tag}.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nwrote {RESULTS / f'cc_e4_weighted_{a.tag}.json'}")


if __name__ == "__main__":
    main()
