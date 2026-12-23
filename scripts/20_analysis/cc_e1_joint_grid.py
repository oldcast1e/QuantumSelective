# -*- coding: utf-8 -*-
"""E1 - certified measurement policy selection over the JOINT policy grid.

Pre-registered in docs/03_protocols/05_revision_plan_v01.md (section E1):
  policy space Pi = {fixed-M : M in {64,128,256,512,1024}} + {adaptive ladder}
  joint grid |Lambda| = 6 policies x 20 lambda x 3 delta_shot = 360
  ONE Bonferroni correction delta/360 across everything (the honest multiplicity price
  for letting the data choose the policy).

Output: for each shot-budget constraint B, the certified configuration with maximum
calibration coverage among those whose measured calibration cost <= B, then its test
coverage/risk/cost. This is the "which policy should I deploy under budget B" table
the paper leads with.

Pre-registered success criterion: all 20 seeds must still certify at |Lambda| = 360.
Fallback if certification collapses: fixed-sequence testing (allowed by LTT).

CPU only - no torch / pennylane imports.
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
from cc_risk_control import (cp_bounds, margin_interval, LAMBDA_GRID, DSHOT_GRID,
                             DELTA_FWER, STAGES, INCR, MMAX, RESULTS)

FIXED_MS = [64, 128, 256, 512, 1024]
N_POLICIES = len(FIXED_MS) + 1
L_JOINT = N_POLICIES * len(LAMBDA_GRID) * len(DSHOT_GRID)      # 6 x 20 x 3 = 360
BUDGETS = [64, 128, 256, 512, 1024]


def fixed_sim(p, M, rng):
    return rng.binomial(M, p[:, 1]).astype(float)


def fixed_decide(k, M, lam, dshot):
    lo, hi = cp_bounds(k, M, dshot)
    und, _ = margin_interval(lo, hi)
    return und > lam, (k / M >= 0.5).astype(np.int8)


def ladder_sim(p, rng):
    cum = np.zeros(len(p)); traj = []
    for inc in INCR:
        cum = cum + rng.binomial(inc, p[:, 1])
        traj.append(cum.copy())
    return traj


def ladder_decide(traj, lam, dshot):
    n = len(traj[0])
    acc = np.zeros(n, bool); pred = np.zeros(n, np.int8)
    shots = np.full(n, float(MMAX)); done = np.zeros(n, bool)
    eta = dshot / len(STAGES)
    for M, k in zip(STAGES, traj):
        lo, hi = cp_bounds(k, M, eta)
        und, ove = margin_interval(lo, hi)
        a = (~done) & (und > lam); d = (~done) & (ove < lam)
        for mask, v in ((a, True), (d, False)):
            if mask.any():
                acc[mask] = v
                if v:
                    pred[mask] = (k[mask] / M >= 0.5).astype(np.int8)
                shots[mask] = M; done[mask] = True
    acc[~done] = False
    return acc, pred, shots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q12")
    ap.add_argument("--alpha-scale", type=float, default=0.8)
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()

    files = sorted(glob.glob(str(RESULTS / "instances" / f"cc_{a.tag}_seed*.npz")))[:a.seeds]
    th = DELTA_FWER / L_JOINT
    print(f"E1 joint policy grid  |  {len(files)} seeds, |Lambda|={L_JOINT}, "
          f"Bonferroni p<= {th:.2e}, alpha={a.alpha_scale} x dev risk")
    print()

    out = {"config": {"L_joint": L_JOINT, "budgets": BUDGETS, "fixed_Ms": FIXED_MS,
                      "alpha_scale": a.alpha_scale}, "per_seed": [], "selection_counts": {}}
    n_cert_seeds = 0
    sel_counts = {str(B): {} for B in BUDGETS}

    for f in files:
        d = np.load(f); seed = int(d["seed"])
        yd, yc, yt = (d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int))
        alpha = a.alpha_scale * float((d["p_exact_dev"].argmax(1) != yd).mean())

        # certify everything under ONE joint Bonferroni threshold
        certified = []    # (policy, lam, dsh, cal_cov, cal_cost)
        for M in FIXED_MS:
            rc = np.random.default_rng(1000 + seed)
            kc = fixed_sim(d["p_exact_cal"], M, rc)
            for dsh in DSHOT_GRID:
                for lam in LAMBDA_GRID:
                    acc, pred = fixed_decide(kc, M, lam, dsh)
                    m = int(acc.sum())
                    if m == 0:
                        continue
                    k = int((pred[acc] != yc[acc]).sum())
                    if binom.cdf(k, m, alpha) <= th:
                        certified.append((f"M{M}", float(lam), float(dsh),
                                          m / len(yc), float(M)))
        rc = np.random.default_rng(1000 + seed)
        trc = ladder_sim(d["p_exact_cal"], rc)
        for dsh in DSHOT_GRID:
            for lam in LAMBDA_GRID:
                acc, pred, sh = ladder_decide(trc, lam, dsh)
                m = int(acc.sum())
                if m == 0:
                    continue
                k = int((pred[acc] != yc[acc]).sum())
                if binom.cdf(k, m, alpha) <= th:
                    certified.append(("ladder", float(lam), float(dsh),
                                      m / len(yc), float(sh.mean())))

        if not certified:
            out["per_seed"].append({"seed": seed, "alpha": alpha, "certified": 0})
            continue
        n_cert_seeds += 1

        # per-budget selection: max calibration coverage among certified with cal_cost <= B
        row = {"seed": seed, "alpha": alpha, "certified": len(certified), "by_budget": {}}
        for B in BUDGETS:
            cands = [c for c in certified if c[4] <= B + 1e-9]
            if not cands:
                row["by_budget"][str(B)] = None
                continue
            pol, lam, dsh, ccov, ccost = max(cands, key=lambda c: c[3])
            # deploy on test
            rt = np.random.default_rng(2000 + seed)
            if pol == "ladder":
                acc, pred, sh = ladder_decide(ladder_sim(d["p_exact_test"], rt), lam, dsh)
                tcost = float(sh.mean())
            else:
                M = int(pol[1:])
                kt = fixed_sim(d["p_exact_test"], M, rt)
                acc, pred = fixed_decide(kt, M, lam, dsh)
                tcost = float(M)
            tcov = float(acc.mean())
            trisk = float((pred[acc] != yt[acc]).mean()) if acc.any() else float("nan")
            row["by_budget"][str(B)] = {"policy": pol, "lambda": lam, "dshot": dsh,
                                        "test_cov": tcov, "test_risk": trisk,
                                        "test_cost": tcost, "held": bool(trisk <= alpha)}
            sel_counts[str(B)][pol] = sel_counts[str(B)].get(pol, 0) + 1
        out["per_seed"].append(row)

    out["selection_counts"] = sel_counts

    # ---- report ----
    print(f"seeds fully certified at L={L_JOINT}: {n_cert_seeds}/{len(files)}")
    print()
    print(f"{'budget B':>9} | {'selected policy (count over seeds)':>42} | "
          f"{'mean test cov':>13} {'mean risk':>10} {'held':>6}")
    print("-" * 94)
    for B in BUDGETS:
        rows = [r["by_budget"].get(str(B)) for r in out["per_seed"]
                if r.get("by_budget", {}).get(str(B))]
        if not rows:
            print(f"{B:>9} |  -- nothing certified under this budget --")
            continue
        cnt = sel_counts[str(B)]
        cs = ", ".join(f"{k}:{v}" for k, v in sorted(cnt.items(), key=lambda x: -x[1]))
        cov = np.mean([r["test_cov"] for r in rows])
        rk = np.mean([r["test_risk"] for r in rows])
        held = sum(r["held"] for r in rows)
        print(f"{B:>9} | {cs:>42} | {cov:>13.3f} {rk:>10.4f} {held:>4}/{len(rows)}")

    (RESULTS / f"cc_e1_joint_grid_{a.tag}.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nwrote {RESULTS / f'cc_e1_joint_grid_{a.tag}.json'}")


if __name__ == "__main__":
    main()
