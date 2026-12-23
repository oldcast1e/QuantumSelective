# -*- coding: utf-8 -*-
"""Empirical validation of Theorem 1 (selective risk control) and Theorem 2 (shot faithfulness).

Pipeline per seed:
  calibration -> simulate the adaptive Clopper-Pearson rule -> LTT p-values over the grid
             -> certify lambda_hat (max coverage among certified)
  test        -> apply the SAME rule at lambda_hat -> measure realised selective risk,
                 coverage, and shot savings; check the guarantee held.

Theory: docs/01_narrative/02_theory_guarantees_v01.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

STAGES = [64, 128, 256, 512, 1024]
INCR = [64, 64, 128, 256, 512]
MMAX = STAGES[-1]
DELTA_FWER = 0.10                      # delta in Theorem 1
LAMBDA_GRID = np.round(np.linspace(0.02, 0.60, 20), 4)
DSHOT_GRID = [0.01, 0.05, 0.10]        # delta_shot in Theorem 2
L_GRID = len(LAMBDA_GRID) * len(DSHOT_GRID)


def cp_bounds(k, M, eta):
    """Clopper-Pearson two-sided interval for a binomial proportion."""
    lo = np.where(k > 0, beta.ppf(eta / 2, np.maximum(k, 1e-12), M - k + 1), 0.0)
    hi = np.where(k < M, beta.ppf(1 - eta / 2, k + 1, np.maximum(M - k, 1e-12)), 1.0)
    return lo, hi


def margin_interval(lo, hi):
    """Push a CI for p1 through Delta = |2 p1 - 1| (piecewise monotone)."""
    a, b = np.abs(2 * lo - 1), np.abs(2 * hi - 1)
    straddles = (lo <= 0.5) & (hi >= 0.5)
    under = np.where(straddles, 0.0, np.minimum(a, b))
    over = np.maximum(a, b)
    return under, over


def simulate_trajectory(p_exact, rng):
    """Cumulative counts of class 1 at each stage (binary task)."""
    n = len(p_exact)
    cum = np.zeros(n)
    traj = []
    for inc in INCR:
        cum = cum + rng.binomial(inc, p_exact[:, 1])
        traj.append(cum.copy())
    return traj                                      # list of arrays, one per stage


def apply_rule(traj, lam, dshot):
    """Run A_lambda. Returns (accept, pred, shots_used)."""
    n = len(traj[0])
    accept = np.zeros(n, bool)
    pred = np.zeros(n, np.int8)
    shots = np.full(n, float(MMAX))
    done = np.zeros(n, bool)
    eta = dshot / len(STAGES)                        # union bound over stages
    for M, k in zip(STAGES, traj):
        lo, hi = cp_bounds(k, M, eta)
        und, ove = margin_interval(lo, hi)
        phat1 = k / M
        acc_now = (~done) & (und > lam)
        def_now = (~done) & (ove < lam) & (~acc_now)
        if acc_now.any():
            accept[acc_now] = True
            pred[acc_now] = (phat1[acc_now] >= 0.5).astype(np.int8)
            shots[acc_now] = M
            done[acc_now] = True
        if def_now.any():
            accept[def_now] = False
            shots[def_now] = M
            done[def_now] = True
    # rule 3: unresolved at M_max -> DEFER (conservative, makes Theorem 2 one-sided)
    accept[~done] = False
    return accept, pred, shots


def ltt_certify(p_cal, y_cal, rng, alpha):
    """Return the certified configuration with the largest calibration coverage."""
    traj = simulate_trajectory(p_cal, rng)
    thresh = DELTA_FWER / L_GRID
    rows, best = [], None
    for dshot in DSHOT_GRID:
        for lam in LAMBDA_GRID:
            acc, pred, shots = apply_rule(traj, lam, dshot)
            m = int(acc.sum())
            if m == 0:
                rows.append({"lambda": float(lam), "dshot": dshot, "m": 0, "p": 1.0,
                             "certified": False})
                continue
            k = int((pred[acc] != y_cal[acc]).sum())
            p = float(binom.cdf(k, m, alpha))
            cert = p <= thresh
            rows.append({"lambda": float(lam), "dshot": dshot, "m": m,
                         "cal_risk": k / m, "cal_cov": m / len(y_cal),
                         "mean_shots": float(shots.mean()), "p": p, "certified": bool(cert)})
            if cert and (best is None or m > best["m"]):
                best = rows[-1]
    return best, rows, thresh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10])
    a = ap.parse_args()

    files = sorted(glob.glob(str(RESULTS / "instances" / f"cc_{a.tag}_seed*.npz")))
    if not files:
        raise SystemExit(f"no dumps found for tag={a.tag}")
    print(f"dumps: {len(files)}   grid L={L_GRID} "
          f"({len(LAMBDA_GRID)} lambda x {len(DSHOT_GRID)} delta_shot)")
    floor = np.log(DELTA_FWER / L_GRID) / np.log(1 - min(a.alphas))
    print(f"certification floor (Corollary, alpha={min(a.alphas)}): m >= {int(np.ceil(floor))}\n")

    out = {"config": {"stages": STAGES, "delta_fwer": DELTA_FWER, "L": L_GRID,
                      "lambda_grid": LAMBDA_GRID.tolist(), "dshot_grid": DSHOT_GRID},
           "per_alpha": {}}

    for alpha in a.alphas:
        print("=" * 86)
        print(f"alpha = {alpha}   (target: selective risk <= {alpha} w.p. >= {1-DELTA_FWER})")
        print("=" * 86)
        print(f"{'seed':>4} {'lam':>6} {'dsh':>5} {'cal_cov':>8} {'cal_risk':>9} "
              f"{'TEST cov':>9} {'TEST risk':>10} {'held?':>6} {'shots':>7} {'save':>7}")
        print("-" * 86)
        per_seed = []
        for f in files:
            d = np.load(f)
            seed = int(d["seed"])
            rng = np.random.default_rng(1000 + seed)
            best, rows, thresh = ltt_certify(d["p_exact_cal"], d["y_cal"].astype(int), rng, alpha)
            if best is None:
                print(f"{seed:>4}  -- no configuration certified --")
                per_seed.append({"seed": seed, "certified": False})
                continue
            # deploy the SAME rule on test
            rng_t = np.random.default_rng(2000 + seed)
            traj_t = simulate_trajectory(d["p_exact_test"], rng_t)
            acc, pred, shots = apply_rule(traj_t, best["lambda"], best["dshot"])
            yt = d["y_test"].astype(int)
            m_t = int(acc.sum())
            risk_t = float((pred[acc] != yt[acc]).mean()) if m_t else float("nan")
            cov_t = m_t / len(yt)
            save = 1.0 - shots.mean() / MMAX
            held = risk_t <= alpha
            print(f"{seed:>4} {best['lambda']:>6.3f} {best['dshot']:>5.2f} "
                  f"{best['cal_cov']:>8.3f} {best['cal_risk']:>9.4f} "
                  f"{cov_t:>9.3f} {risk_t:>10.4f} {'YES' if held else 'NO':>6} "
                  f"{shots.mean():>7.1f} {save:>6.1%}")
            per_seed.append({"seed": seed, "certified": True, "lambda": best["lambda"],
                             "dshot": best["dshot"], "cal_cov": best["cal_cov"],
                             "cal_risk": best["cal_risk"], "test_cov": cov_t,
                             "test_risk": risk_t, "held": bool(held),
                             "mean_shots": float(shots.mean()), "savings": save,
                             "p_value": best["p"], "m_cal": best["m"]})
        ok = [r for r in per_seed if r.get("certified")]
        if ok:
            print("-" * 86)
            print(f"{'mean':>4} {'':>6} {'':>5} "
                  f"{np.mean([r['cal_cov'] for r in ok]):>8.3f} "
                  f"{np.mean([r['cal_risk'] for r in ok]):>9.4f} "
                  f"{np.mean([r['test_cov'] for r in ok]):>9.3f} "
                  f"{np.mean([r['test_risk'] for r in ok]):>10.4f} "
                  f"{sum(r['held'] for r in ok)}/{len(ok):<4} "
                  f"{np.mean([r['mean_shots'] for r in ok]):>7.1f} "
                  f"{np.mean([r['savings'] for r in ok]):>6.1%}")
        out["per_alpha"][str(alpha)] = per_seed
        print()

    (RESULTS / f"cc_risk_control_{a.tag}.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"wrote {RESULTS / f'cc_risk_control_{a.tag}.json'}")


if __name__ == "__main__":
    main()
