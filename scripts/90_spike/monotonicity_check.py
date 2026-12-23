# -*- coding: utf-8 -*-
"""Check whether selective risk R(lambda) = P(err | margin >= lambda) is monotone.

Monotonicity decides CRC (needs monotone bounded loss) vs LTT (handles arbitrary risk).
Uses existing E0 instance dumps: p_exact (exact statevector probs) lets us resample
any shot count M exactly, with no circuit execution.
"""
import numpy as np
import glob
import os

ROOT = r"C:/AIMLAB/projects/QuantumSelective"

# Pool all 5 seeds, val + dev splits (digits 4-class, the ICOIN task).
files = sorted(glob.glob(os.path.join(ROOT, "results/instances/p1_main_L3_s1024_noiseless_seed*_*.npz")))
files = [f for f in files if "llm13" not in os.path.basename(f)]

P, Y = [], []
for f in files:
    d = np.load(f, allow_pickle=True)
    P.append(d["p_exact"])
    Y.append(d["y_true"].astype(int))
P = np.concatenate(P, axis=0)
Y = np.concatenate(Y, axis=0)
print(f"pooled instances: {P.shape[0]} from {len(files)} dumps, classes={P.shape[1]}")
print(f"exact-prob top1 accuracy (infinite shots): {(P.argmax(1) == Y).mean():.4f}")

rng = np.random.default_rng(0)


def simulate(M, rng):
    """Multinomial resample at M shots from exact probabilities."""
    counts = np.array([rng.multinomial(M, p) for p in P], dtype=float)
    phat = counts / M
    srt = np.sort(phat, axis=1)
    margin = srt[:, -1] - srt[:, -2]          # top1 - top2
    pred = phat.argmax(1)
    correct = (pred == Y)
    return margin, correct


def selective_risk_curve(margin, correct, grid):
    """R(lam) = P(err | margin >= lam); also return coverage."""
    rows = []
    for lam in grid:
        acc = margin >= lam
        n_acc = acc.sum()
        if n_acc == 0:
            rows.append((lam, 0.0, np.nan, 0))
            continue
        risk = 1.0 - correct[acc].mean()
        rows.append((lam, n_acc / len(margin), risk, n_acc))
    return rows


def count_violations(rows, min_n=30):
    """Count strict increases in risk as lambda increases (non-monotonicity)."""
    pts = [(lam, r, n) for lam, cov, r, n in rows if n >= min_n and not np.isnan(r)]
    viol, max_jump = 0, 0.0
    for i in range(1, len(pts)):
        d = pts[i][1] - pts[i - 1][1]
        if d > 1e-12:
            viol += 1
            max_jump = max(max_jump, d)
    return viol, max_jump, len(pts)


grid = np.linspace(0.0, 0.95, 40)
print()
print(f"{'M':>6} {'n_grid':>7} {'violations':>11} {'max_increase':>13}  monotone?")
print("-" * 58)
for M in [50, 100, 256, 512, 1024, 4096]:
    margin, correct = simulate(M, rng)
    rows = selective_risk_curve(margin, correct, grid)
    v, mx, npts = count_violations(rows)
    print(f"{M:>6} {npts:>7} {v:>11} {mx:>13.5f}  {'YES' if v == 0 else 'NO'}")

# Detail at a representative budget
print()
M = 1024
margin, correct = simulate(M, rng)
rows = selective_risk_curve(margin, correct, grid)
print(f"detail @ M={M}:  lambda  coverage  sel_risk   n_accepted")
prev = None
for lam, cov, r, n in rows:
    if n < 30 or np.isnan(r):
        continue
    flag = ""
    if prev is not None and r - prev > 1e-12:
        flag = "   <-- RISK INCREASED"
    print(f"           {lam:6.3f}  {cov:8.4f}  {r:8.5f}   {n:5d}{flag}")
    prev = r
