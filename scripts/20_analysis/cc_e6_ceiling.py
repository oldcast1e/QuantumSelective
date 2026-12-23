# -*- coding: utf-8 -*-
"""E6 - re-measure the achievable-savings ceiling ON CREDIT CARD (not digits).
Pre-registered in revision plan E6. The earlier "70-78% ceiling" cited in docs 03/04 came
from the digits surrogate; this replaces it with the real-task number.

Ceiling = ladder run with the NORMAL-APPROXIMATION radius (z=1.96), which is NOT a valid
bound - it is the savings an oracle-calibrated stopping rule could reach. Compare with the
certified Clopper-Pearson ladder on the same seeds/configs.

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
from cc_risk_control import (LAMBDA_GRID, DSHOT_GRID, L_GRID, DELTA_FWER, STAGES, INCR,
                             MMAX, RESULTS, simulate_trajectory, apply_rule)


def normal_ladder(traj, lam):
    """Ladder with z=1.96 normal radius on the margin (ceiling, not a bound)."""
    n = len(traj[0])
    acc = np.zeros(n, bool); pred = np.zeros(n, np.int8)
    shots = np.full(n, float(MMAX)); done = np.zeros(n, bool)
    for M, k in zip(STAGES, traj):
        ph = k / M
        mg = np.abs(2 * ph - 1)
        eps = 1.959964 * 2 * np.sqrt(np.clip(ph * (1 - ph), 1e-9, None) / M)
        aa = (~done) & (mg - eps > lam)
        dd = (~done) & (mg + eps < lam)
        for mask, v in ((aa, True), (dd, False)):
            if mask.any():
                acc[mask] = v
                if v:
                    pred[mask] = (ph[mask] >= 0.5).astype(np.int8)
                shots[mask] = M; done[mask] = True
    acc[~done] = False
    return acc, pred, shots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q12")
    ap.add_argument("--alpha-scale", type=float, default=0.8)
    a = ap.parse_args()

    files = sorted(glob.glob(str(RESULTS / "instances" / f"cc_{a.tag}_seed*.npz")))
    cp_sav, nm_sav = [], []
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
        if best is None:
            continue
        rt = np.random.default_rng(2000 + seed)
        traj_t = simulate_trajectory(d["p_exact_test"], rt)
        _, _, sh_cp = apply_rule(traj_t, best[1], best[2])
        _, _, sh_nm = normal_ladder(traj_t, best[1])
        cp_sav.append(1 - sh_cp.mean() / MMAX)
        nm_sav.append(1 - sh_nm.mean() / MMAX)

    cp, nm = float(np.mean(cp_sav)), float(np.mean(nm_sav))
    print(f"E6 ceiling re-measurement on Credit Card ({len(cp_sav)} seeds)")
    print(f"  certified Clopper-Pearson ladder savings : {cp:.1%}")
    print(f"  normal-approx ceiling (NOT a bound)      : {nm:.1%}")
    print(f"  certified fraction of the ceiling        : {cp/nm:.1%}")
    print(f"  (digits-surrogate numbers 29-36% vs 70-78% are hereby superseded for CC)")
    (RESULTS / f"cc_e6_ceiling_{a.tag}.json").write_text(json.dumps(
        {"cp_savings": cp, "ceiling_savings": nm, "n_seeds": len(cp_sav),
         "per_seed_cp": cp_sav, "per_seed_ceiling": nm_sav}, indent=2), encoding="utf-8")
    print(f"\nwrote {RESULTS / f'cc_e6_ceiling_{a.tag}.json'}")


if __name__ == "__main__":
    main()
