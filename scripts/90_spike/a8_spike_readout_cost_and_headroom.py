"""Exploratory spike for two theory candidates (no training, no new results files; prints only).

Part A  "unresolved margin mass": for each seed, U = mean over test inputs of 1{margin > lambda} * P(fixed budget M
        does not accept | exact p1), at the certified fixed configuration used as the comparator of the ladder.
        Candidate statement: ladder gain at a common threshold <= U + delta_shot. Here: how large is U on the real
        tasks, and does it move with the measured gain g?  (descriptive, main seeds, already opened test split)
Part B  measurement cost to certify one decision "p1 > t" as a function of the gap, for (i) a sampling ladder with
        Clopper-Pearson intervals and (ii) iterative amplitude estimation (Grinko et al. style, simulated exactly:
        the outcome of Q^k A is Bernoulli(sin^2((2k+1) theta))). Cost unit: applications of the classifier circuit.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import beta, binom

ROOT = r"C:/AIMLAB/projects/QuantumSelective/results"
rng = np.random.default_rng(20261116)


def cp(k, n, eta):
    lo = np.where(k > 0, beta.ppf(eta / 2, k, n - k + 1), 0.0)
    hi = np.where(k < n, beta.ppf(1 - eta / 2, k + 1, n - k), 1.0)
    return lo, hi


def part_a(tag):
    a2 = json.load(open(os.path.join(ROOT, f"cc_a2_real_task_gain_{tag}.json"), encoding="utf-8"))
    U, G, cov_gap = [], [], []
    for r in a2["per_seed"]:
        lad = r["ladder"]
        if not lad["certified"]:
            continue
        fx = {int(M): v for M, v in r["fixed"].items() if v["certified"] and int(M) <= lad["test_shots"]}
        if not fx:
            continue
        M = max(fx, key=lambda m: fx[m]["test_cov"])
        lam, eta = fx[M]["lambda"], fx[M]["dshot"]
        d = np.load(os.path.join(ROOT, "instances", f"cc_{tag}_seed{r['seed']}.npz"), allow_pickle=True)
        p1 = d["p_exact_test"][:, 1]
        k = np.arange(M + 1)
        lo, hi = cp(k, M, eta)
        low_margin = np.maximum(np.maximum(2 * lo - 1, 1 - 2 * hi), 0.0)
        acc = low_margin > lam
        pacc = binom.pmf(k[None, :], M, p1[:, None])[:, acc].sum(1)
        above = np.abs(2 * p1 - 1) > lam
        U.append(float(np.mean(above * (1 - pacc))))
        G.append(r["g"])
        cov_gap.append(float(above.mean() - fx[M]["test_cov"]))
    U, G = np.array(U), np.array(G)
    print(f"  {tag:7s} seeds {len(U):2d} | unresolved mass U: mean {U.mean():.4f} (min {U.min():.4f}, max {U.max():.4f}) | "
          f"measured gain g: mean {G.mean():+.4f} | g <= U + 0.05 in {int((G <= U + 0.05).sum())}/{len(U)} | "
          f"g <= U in {int((G <= U).sum())}/{len(U)} | corr(g, U) {np.corrcoef(G, U)[0, 1]:+.2f}")


def sampling_cost(a, t, delta, m0=64, s_max=16):
    """Doubling ladder with cumulative counts; accept when the CP lower bound exceeds t."""
    k = 0
    m = 0
    for s in range(s_max):
        target = m0 * 2 ** s
        k += rng.binomial(target - m, a)
        m = target
        lo, _ = cp(np.array(k), m, delta / s_max)
        if lo > t:
            return m, True
    return m, False


def iqae_cost(a, t, delta, n_shots=32, rounds=14, r=2.0, cap=2e7):
    """Iterative amplitude estimation with early stopping once the interval for a clears t (a > t here)."""
    theta = np.arcsin(np.sqrt(a))
    th_l, th_u = 0.0, np.pi / 2
    k, upper = 0, True
    cost, shots_k, hits_k = 0.0, 0, 0
    alpha = delta / rounds
    for _ in range(rounds * 6):
        # FindNextK
        K_i = 4 * k + 2
        K_max = int(np.floor(np.pi / (th_u - th_l)))
        K = K_max - (K_max - 2) % 4
        found = None
        while K >= r * K_i:
            lo_s, hi_s = (K * th_l) % (2 * np.pi), (K * th_u) % (2 * np.pi)
            if lo_s <= hi_s <= np.pi:
                found = (K, True)
                break
            if np.pi <= lo_s <= hi_s:
                found = (K, False)
                break
            K -= 4
        if found is not None:
            k, upper = (found[0] - 2) // 4, found[1]
            shots_k, hits_k = 0, 0
        K = 4 * k + 2
        p_k = np.sin((2 * k + 1) * theta) ** 2
        hits_k += rng.binomial(n_shots, p_k)
        shots_k += n_shots
        cost += n_shots * (2 * k + 1)
        lo, hi = cp(np.array(hits_k), shots_k, alpha)
        lo, hi = float(lo), float(hi)
        if upper:
            ph_min, ph_max = np.arccos(1 - 2 * lo), np.arccos(1 - 2 * hi)
        else:
            ph_min, ph_max = 2 * np.pi - np.arccos(1 - 2 * hi), 2 * np.pi - np.arccos(1 - 2 * lo)
        base = np.floor(K * th_l / (2 * np.pi)) * 2 * np.pi
        th_l, th_u = max(th_l, (base + ph_min) / K), min(th_u, (base + ph_max) / K)
        if np.sin(th_l) ** 2 > t:
            return cost, True
        if cost > cap:
            break
    return cost, False


if __name__ == "__main__":
    print("Part A: unresolved margin mass at the comparator fixed configuration (test split, per seed)")
    for tag in ["sb", "sb_ts", "q12", "q12_ts"]:
        part_a(tag)
    print()
    print("Part B: mean cost (applications of the classifier circuit) to certify p1 > t, t = 0.65, delta = 0.05, 200 trials")
    print("   margin gap | sampling ladder (shots) | amplitude estimation (applications) | ratio | max Grover depth 2k+1 (median)")
    t, delta = 0.65, 0.05
    for gap in [0.40, 0.20, 0.10, 0.05, 0.02, 0.01, 0.005]:
        a = t + gap / 2
        sc = [sampling_cost(a, t, delta) for _ in range(200)]
        ic = [iqae_cost(a, t, delta) for _ in range(200)]
        s_mean = np.mean([c for c, ok in sc])
        i_mean = np.mean([c for c, ok in ic])
        s_ok = np.mean([ok for c, ok in sc])
        i_ok = np.mean([ok for c, ok in ic])
        print(f"   {gap:9.3f} | {s_mean:14.0f} (resolved {s_ok:.2f}) | {i_mean:14.0f} (resolved {i_ok:.2f}) | {s_mean / i_mean:6.1f}x")
