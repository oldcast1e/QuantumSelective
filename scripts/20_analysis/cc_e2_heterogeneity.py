# -*- coding: utf-8 -*-
"""E2 - when does the adaptive shot ladder beat the best CERTIFIED fixed-M policy?

Pre-registered in docs/03_protocols/05_revision_plan_v01.md.

Hypothesis. The cost of resolving an instance scales as M ~ 1/(Delta - lambda)^2, so a
fixed budget must be sized for the hardest instance one still wants to accept, while the
ladder can spend 64 on the far-from-threshold crowd. Adaptivity should therefore pay only
when the margin distribution is HETEROGENEOUS: part of the population far above lambda,
part sitting just above it. Credit Card as trained is already concentrated high
(median margin 0.579), which is why fixed M=64..256 matched the ladder there.

Manipulation (no retraining). Temperature transform p_T ∝ p^(1/T) on the stored p_exact:
T<1 sharpens (easy, far from threshold), T>1 flattens (hard, crowded near threshold).
Heterogeneity h = fraction of the population drawn from the hard component.

Pre-registered decision rule. The ladder "wins" at h if NO fixed-M policy dominates it,
where A dominates B iff coverage(A) >= coverage(B) and shots(A) <= shots(B) with at least
one strict. If the ladder is dominated at every h, the adaptive mechanism is dropped from
the paper (plan section 2, E2 kill criterion).

Temperature transform (for reproduction). Implemented by temper(p, T) and mix(). For each
row of p_exact, q_k = clip(p_k, 1e-12)^(1/T) and temper(p, T)_k = q_k / sum_j q_j, so the
rows still sum to one. Each instance is drawn from the hard component independently with
probability h (Bernoulli, via rng.random(n) < h) and otherwise from the easy one. The
defaults are T_easy = 0.3 and T_hard = 2.5 (argparse --t-easy / --t-hard), and the
h grid is {0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0} (argparse --h). The mixture generator
np.random.default_rng(50000 + seed) is consumed in the order dev, cal, test, one draw
block per split (main, lines 158-161). The widened lambda grid (LAMBDA_GRID) has 28 points
in [0.02, 0.95]. The simulation streams are separate: default_rng(1000 + seed) for the
calibration counts and default_rng(2000 + seed) for the test counts.

CPU only - this module deliberately imports no torch / pennylane.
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
from cc_risk_control import (cp_bounds, margin_interval, DSHOT_GRID,
                             DELTA_FWER, STAGES, INCR, MMAX, RESULTS)

# The production grid stops at 0.60, which cannot be selective once the margin
# distribution is sharpened (smoke run: mean margin 0.854 -> M>=256 never certified).
# E2 therefore widens it for EVERY policy family so the comparison stays fair.
LAMBDA_GRID = np.round(np.linspace(0.02, 0.95, 28), 4)
L_FAMILY = len(LAMBDA_GRID) * len(DSHOT_GRID)     # each policy family certified on its own grid
FIXED_MS = [64, 128, 256, 512, 1024]


def temper(p, T):
    q = np.power(np.clip(p, 1e-12, None), 1.0 / T)
    return q / q.sum(axis=1, keepdims=True)


def mix(p, h, rng, t_easy, t_hard):
    """Draw each instance from the hard component w.p. h, else the easy one."""
    hard = rng.random(len(p)) < h
    out = temper(p, t_easy).copy()
    if hard.any():
        out[hard] = temper(p[hard], t_hard)
    return out


# ---- policies -------------------------------------------------------------------------
def fixed_sim(p, M, rng):
    """Counts for a single-stage fixed-M policy (drawn once, reused across the grid)."""
    return rng.binomial(M, p[:, 1]).astype(float)


def fixed_decide(k, M, lam, dshot):
    lo, hi = cp_bounds(k, M, dshot)
    und, _ = margin_interval(lo, hi)
    return und > lam, (k / M >= 0.5).astype(np.int8)


def ladder_sim(p, rng):
    cum = np.zeros(len(p))
    traj = []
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
        a = (~done) & (und > lam)
        d = (~done) & (ove < lam)
        for mask, v in ((a, True), (d, False)):
            if mask.any():
                acc[mask] = v
                if v:
                    pred[mask] = (k[mask] / M >= 0.5).astype(np.int8)
                shots[mask] = M; done[mask] = True
    acc[~done] = False
    return acc, pred, shots


def certify(decide_cal, y_cal, alpha):
    """LTT over (lambda x dshot) with Bonferroni at delta / L_FAMILY."""
    th = DELTA_FWER / L_FAMILY
    best = None
    for dsh in DSHOT_GRID:
        for lam in LAMBDA_GRID:
            acc, pred = decide_cal(lam, dsh)
            m = int(acc.sum())
            if m == 0:
                continue
            k = int((pred[acc] != y_cal[acc]).sum())
            if binom.cdf(k, m, alpha) <= th and (best is None or m > best[0]):
                best = (m, lam, dsh)
    return best


def dominated(cov, sh, others):
    """Is (cov, sh) dominated by any (c, s) in others?"""
    for c, s in others:
        if c != c:
            continue
        if c >= cov and s <= sh and (c > cov or s < sh):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q12")
    ap.add_argument("--t-easy", type=float, default=0.3)
    ap.add_argument("--t-hard", type=float, default=2.5)
    ap.add_argument("--h", type=float, nargs="+",
                    default=[0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0])
    ap.add_argument("--alpha-scale", type=float, default=0.8)
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()

    files = sorted(glob.glob(str(RESULTS / "instances" / f"cc_{a.tag}_seed*.npz")))[:a.seeds]
    print(f"E2 heterogeneity sweep  |  {len(files)} seeds, T_easy={a.t_easy}, T_hard={a.t_hard}, "
          f"alpha={a.alpha_scale}x dev, grid L={L_FAMILY} per family")
    print()
    out = {"config": {"t_easy": a.t_easy, "t_hard": a.t_hard, "h": a.h,
                      "alpha_scale": a.alpha_scale, "L_family": L_FAMILY,
                      "fixed_Ms": FIXED_MS}, "by_h": {}}

    hdr = f"{'h':>5} {'mean marg':>10} | " + " ".join(f"{'M=' + str(M):>13}" for M in FIXED_MS) \
          + f" | {'ladder':>14} {'verdict':>12}"
    print(hdr); print("-" * len(hdr))

    for h in a.h:
        acc_rec = {f"M{M}": {"cov": [], "sh": []} for M in FIXED_MS}
        acc_rec["ladder"] = {"cov": [], "sh": []}
        margs, wins = [], 0
        n_eval = 0
        for f in files:
            d = np.load(f); seed = int(d["seed"])
            rmix = np.random.default_rng(50_000 + seed)
            pd_, pc, pt = (mix(d["p_exact_dev"], h, rmix, a.t_easy, a.t_hard),
                           mix(d["p_exact_cal"], h, rmix, a.t_easy, a.t_hard),
                           mix(d["p_exact_test"], h, rmix, a.t_easy, a.t_hard))
            yd, yc, yt = (d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int))
            s = np.sort(pt, axis=1); margs.append(float((s[:, -1] - s[:, -2]).mean()))
            alpha = a.alpha_scale * float((pd_.argmax(1) != yd).mean())

            pts = []
            # fixed-M family
            for M in FIXED_MS:
                rc = np.random.default_rng(1000 + seed)
                kc = fixed_sim(pc, M, rc)
                b = certify(lambda lam, dsh, kc=kc, M=M: fixed_decide(kc, M, lam, dsh), yc, alpha)
                if b is None:
                    pts.append((float("nan"), float(M))); continue
                rt = np.random.default_rng(2000 + seed)
                kt = fixed_sim(pt, M, rt)
                ac, pr = fixed_decide(kt, M, b[1], b[2])
                cov = float(ac.mean()) if ac.any() else 0.0
                acc_rec[f"M{M}"]["cov"].append(cov); acc_rec[f"M{M}"]["sh"].append(float(M))
                pts.append((cov, float(M)))
            # ladder
            rc = np.random.default_rng(1000 + seed); trc = ladder_sim(pc, rc)
            b = certify(lambda lam, dsh: ladder_decide(trc, lam, dsh)[:2], yc, alpha)
            if b is None:
                continue
            rt = np.random.default_rng(2000 + seed)
            ac, pr, sh = ladder_decide(ladder_sim(pt, rt), b[1], b[2])
            lcov, lsh = float(ac.mean()), float(sh.mean())
            acc_rec["ladder"]["cov"].append(lcov); acc_rec["ladder"]["sh"].append(lsh)
            n_eval += 1
            if not dominated(lcov, lsh, pts):
                wins += 1

        def mn(key, fld):
            v = acc_rec[key][fld]
            return float(np.mean(v)) if v else float("nan")

        cells = " ".join(f"{mn('M'+str(M),'cov'):>6.3f}/{M:<6d}" for M in FIXED_MS)
        lc, ls = mn("ladder", "cov"), mn("ladder", "sh")
        verdict = f"{wins}/{n_eval} non-dom"
        print(f"{h:>5.2f} {np.mean(margs):>10.4f} | {cells} | {lc:>6.3f}/{ls:<7.1f} {verdict:>12}")
        out["by_h"][str(h)] = {
            "mean_margin": float(np.mean(margs)),
            "fixed": {f"M{M}": {"cov": mn("M" + str(M), "cov"), "shots": float(M)}
                      for M in FIXED_MS},
            "ladder": {"cov": lc, "shots": ls},
            "ladder_nondominated_seeds": wins, "seeds_evaluated": n_eval,
        }

    print()
    print("  cell = mean certified coverage / shots per instance")
    print("  verdict = seeds where the ladder is NOT dominated by any certified fixed-M policy")
    (RESULTS / f"cc_e2_heterogeneity_{a.tag}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  wrote {RESULTS / f'cc_e2_heterogeneity_{a.tag}.json'}")


if __name__ == "__main__":
    main()
