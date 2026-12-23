# -*- coding: utf-8 -*-
"""E3 - measure the drift boundary of assumption (A4). Pre-registered in revision plan E3.

Calibrate on the CLEAN distribution, deploy on a depolarized one:
    p' = (1 - eps) * p + eps * uniform
Exchangeability between calibration and deployment is then deliberately broken, which is
exactly the failure mode (A4) assumes away. Output: violation rate and risk inflation as a
function of eps - turning (A4) from an assumption into a measured boundary.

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
from cc_risk_control import (LAMBDA_GRID, DSHOT_GRID, L_GRID, DELTA_FWER, MMAX, RESULTS,
                             simulate_trajectory, apply_rule)

EPS_GRID = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q12")
    ap.add_argument("--alpha-scale", type=float, default=0.8)
    a = ap.parse_args()

    files = sorted(glob.glob(str(RESULTS / "instances" / f"cc_{a.tag}_seed*.npz")))
    print(f"E3 drift boundary  |  {len(files)} seeds, eps grid {EPS_GRID}, "
          f"alpha={a.alpha_scale} x dev")
    print()

    # certify once per seed on CLEAN calibration (identical to the Theorem-1 validation)
    configs = {}
    for f in files:
        d = np.load(f); seed = int(d["seed"])
        yd, yc = d["y_dev"].astype(int), d["y_cal"].astype(int)
        alpha = a.alpha_scale * float((d["p_exact_dev"].argmax(1) != yd).mean())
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
                if binom.cdf(int((pred[acc] != yc[acc]).sum()), m, alpha) <= th \
                   and (best is None or m > best[0]):
                    best = (m, lam, dsh)
        if best:
            configs[seed] = (alpha, best[1], best[2])

    print(f"certified on clean calibration: {len(configs)}/{len(files)} seeds")
    print()
    print(f"{'eps':>6} {'mean cov':>9} {'mean risk':>10} {'mean alpha':>11} "
          f"{'violations':>11} {'max risk-alpha':>15}")
    print("-" * 70)
    out = {"config": {"eps_grid": EPS_GRID, "alpha_scale": a.alpha_scale}, "by_eps": {}}
    for eps in EPS_GRID:
        rows = []
        for f in files:
            d = np.load(f); seed = int(d["seed"])
            if seed not in configs:
                continue
            alpha, lam, dsh = configs[seed]
            pt = (1 - eps) * d["p_exact_test"] + eps * 0.5
            yt = d["y_test"].astype(int)
            rt = np.random.default_rng(2000 + seed)
            acc, pred, sh = apply_rule(simulate_trajectory(pt, rt), lam, dsh)
            if not acc.any():
                rows.append({"seed": seed, "cov": 0.0, "risk": float("nan"),
                             "alpha": alpha, "violated": False})
                continue
            risk = float((pred[acc] != yt[acc]).mean())
            rows.append({"seed": seed, "cov": float(acc.mean()), "risk": risk,
                         "alpha": alpha, "violated": bool(risk > alpha)})
        cov = np.mean([r["cov"] for r in rows])
        rk = np.nanmean([r["risk"] for r in rows])
        al = np.mean([r["alpha"] for r in rows])
        vio = sum(r["violated"] for r in rows)
        gap = np.nanmax([r["risk"] - r["alpha"] for r in rows])
        print(f"{eps:>6.3f} {cov:>9.3f} {rk:>10.4f} {al:>11.4f} {vio:>8}/{len(rows):<3} {gap:>+15.4f}")
        out["by_eps"][str(eps)] = {"mean_cov": float(cov), "mean_risk": float(rk),
                                   "violations": int(vio), "n": len(rows),
                                   "max_gap": float(gap), "rows": rows}

    (RESULTS / f"cc_e3_drift_{a.tag}.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nwrote {RESULTS / f'cc_e3_drift_{a.tag}.json'}")


if __name__ == "__main__":
    main()
