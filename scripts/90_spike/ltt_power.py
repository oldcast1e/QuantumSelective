# -*- coding: utf-8 -*-
"""LTT power analysis: can a FWER-corrected grid certify a non-vacuous operating point?

Kill criterion for the TNNLS design. Uses the MEASURED risk-coverage curve from the
existing digits dumps as the effect size, then computes binomial test power analytically
for arbitrary calibration sizes.

Test for H_0(lambda): R(lambda) > alpha
  Conditional on m accepted calibration points, error count ~ Binomial(m, R).
  Reject (certify) when observed errors k are implausibly few under R = alpha:
      p(lambda) = P(Bin(m, alpha) <= k)         [Clopper-Pearson style, one-sided]
  FWER over the grid via Bonferroni: certify iff p <= delta / |Lambda|.
"""
import numpy as np
import glob
import os
from scipy.stats import binom

ROOT = r"C:/AIMLAB/projects/QuantumSelective"
DELTA = 0.10

files = sorted(glob.glob(os.path.join(ROOT, "results/instances/p1_main_L3_s1024_noiseless_seed*_*.npz")))
files = [f for f in files if "llm13" not in os.path.basename(f)]
P, Y = [], []
for f in files:
    d = np.load(f, allow_pickle=True)
    P.append(d["p_exact"])
    Y.append(d["y_true"].astype(int))
P = np.concatenate(P, axis=0)
Y = np.concatenate(Y, axis=0)

rng = np.random.default_rng(0)
M = 1024
counts = np.array([rng.multinomial(M, p) for p in P], dtype=float)
phat = counts / M
srt = np.sort(phat, axis=1)
margin = srt[:, -1] - srt[:, -2]
correct = (phat.argmax(1) == Y)

# Measured risk-coverage curve (the "effect size" we extrapolate power from).
grid = np.linspace(0.0, 0.60, 61)
curve = []
for lam in grid:
    acc = margin >= lam
    n = int(acc.sum())
    if n < 20:
        continue
    curve.append((lam, n / len(margin), 1.0 - correct[acc].mean()))

print(f"measured curve from {P.shape[0]} real instances @ M={M}: {len(curve)} usable lambda points")
print(f"full-coverage risk = {curve[0][2]:.4f}\n")


def best_certified(n_cal, alpha, n_grid):
    """Largest coverage among lambda certified at FWER delta over n_grid configs."""
    thresh = DELTA / n_grid
    best = None
    for lam, cov, risk in curve:
        m = int(round(n_cal * cov))
        if m < 1:
            continue
        k = int(round(m * risk))
        p = binom.cdf(k, m, alpha)
        if p <= thresh and (best is None or cov > best[1]):
            best = (lam, cov, risk, m, p)
    return best


for n_grid, label in [(20, "1D grid (decision threshold only, 20 configs)"),
                      (200, "2D grid (stopping params x threshold, 200 configs)")]:
    print("=" * 78)
    print(f"{label}   [Bonferroni: p <= {DELTA}/{n_grid} = {DELTA/n_grid:.2e}]")
    print("=" * 78)
    for alpha in [0.05, 0.10]:
        print(f"\n  target selective risk alpha = {alpha:.2f}")
        print(f"  {'n_cal':>7} {'certified?':>11} {'best cov':>9} {'lambda':>7} {'risk':>7} {'m_acc':>6} {'p':>10}")
        print("  " + "-" * 64)
        for n_cal in [500, 1000, 1500, 3000, 5000, 10000, 20000]:
            b = best_certified(n_cal, alpha, n_grid)
            if b is None:
                print(f"  {n_cal:>7} {'NONE':>11} {'-':>9} {'-':>7} {'-':>7} {'-':>6} {'-':>10}")
            else:
                lam, cov, risk, m, p = b
                print(f"  {n_cal:>7} {'yes':>11} {cov:>9.3f} {lam:>7.3f} {risk:>7.4f} {m:>6d} {p:>10.2e}")
    print()
