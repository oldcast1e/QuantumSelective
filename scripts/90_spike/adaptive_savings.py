# -*- coding: utf-8 -*-
"""Does adaptive sequential shot allocation actually save shots?

Pre-registered bar from the spike design: >= 20% shot reduction vs fixed M=1024,
while agreeing with the fixed-M decision.

Rule: escalate through cumulative stages; stop early when the margin confidence
interval at that stage lies entirely above or below the decision threshold lambda*.
Union bound over the 5 stages => delta' / 5 per stage.
"""
import numpy as np
import glob
import os

ROOT = r"C:/AIMLAB/projects/QuantumSelective"

files = [f for f in sorted(glob.glob(os.path.join(ROOT, "results/instances/p1_main_L3_s1024_noiseless_seed*_*.npz")))
         if "llm13" not in os.path.basename(f)]
P, Y = [], []
for f in files:
    d = np.load(f, allow_pickle=True)
    P.append(d["p_exact"]); Y.append(d["y_true"].astype(int))
P = np.concatenate(P); Y = np.concatenate(Y)
N, K = P.shape

STAGES = [64, 128, 256, 512, 1024]
INCR = [64, 64, 128, 256, 512]
MMAX = STAGES[-1]
DELTA_P = 0.05 / len(STAGES)      # union bound across stages


def radius(M, kind):
    if kind == "weissman":        # multiclass L1 bound, rigorous for K classes
        return np.sqrt(2.0 * (K * np.log(2.0) + np.log(1.0 / DELTA_P)) / M)
    if kind == "hoeffding":       # binary-style margin bound (optimistic, K ignored)
        return np.sqrt(2.0 * np.log(2.0 / DELTA_P) / M)
    if kind == "normal":          # empirical normal approx -- NOT a bound; upper limit on savings
        return 1.959963985 * np.sqrt(0.5 / M)
    raise ValueError(kind)


def run(lam, kind, seed=0):
    rng = np.random.default_rng(seed)
    cum = np.zeros((N, K))
    shots_used = np.full(N, MMAX, dtype=float)
    decided = np.zeros(N, dtype=bool)
    decision = np.zeros(N, dtype=bool)        # True = accept
    for si, (M, inc) in enumerate(zip(STAGES, INCR)):
        cum += np.array([rng.multinomial(inc, p) for p in P], dtype=float)
        ph = cum / M
        s = np.sort(ph, axis=1)
        mg = s[:, -1] - s[:, -2]
        eps = radius(M, kind)
        hi_conf = (~decided) & (mg - eps > lam)       # confidently accept
        lo_conf = (~decided) & (mg + eps < lam)       # confidently defer
        for mask, verdict in ((hi_conf, True), (lo_conf, False)):
            if mask.any():
                shots_used[mask] = M
                decision[mask] = verdict
                decided[mask] = True
        if si == len(STAGES) - 1:                      # forced decision at M_max
            rest = ~decided
            decision[rest] = mg[rest] >= lam
            decided[rest] = True
    return shots_used, decision


# Reference: fixed M=1024 decision
rng0 = np.random.default_rng(0)
c_fix = np.array([rng0.multinomial(MMAX, p) for p in P], dtype=float)
ph_fix = c_fix / MMAX
s_fix = np.sort(ph_fix, axis=1)
mg_fix = s_fix[:, -1] - s_fix[:, -2]
correct_fix = (ph_fix.argmax(1) == Y)

print(f"instances={N}, classes={K}, stages={STAGES}, per-stage delta'={DELTA_P:.3f}")
print(f"confidence radius at each stage:")
for kind in ["weissman", "hoeffding", "normal"]:
    r = [f"{radius(M, kind):.3f}" for M in STAGES]
    print(f"  {kind:>10}: " + "  ".join(f"M={M}:{v}" for M, v in zip(STAGES, r)))

print()
print(f"{'lambda*':>8} {'bound':>10} {'mean shots':>11} {'savings':>8} {'agree w/ fixed':>15} {'cov(adapt)':>11}")
print("-" * 72)
for lam in [0.10, 0.14, 0.24]:
    acc_fix = mg_fix >= lam
    for kind in ["weissman", "hoeffding", "normal"]:
        su, dec = run(lam, kind)
        sav = 1.0 - su.mean() / MMAX
        agree = (dec == acc_fix).mean()
        flag = "  <== BAR MET" if sav >= 0.20 else ""
        print(f"{lam:>8.2f} {kind:>10} {su.mean():>11.1f} {sav:>7.1%} {agree:>15.4f} {dec.mean():>11.3f}{flag}")
    print()
