"""Exploratory spike (synthetic margins only; no project data, no result files): the coverage-budget frontier.

Checks three things for a synthetic margin distribution that roughly mimics a confident classifier:
 1. how the shots of the current one-sided ladder split between accepted and never-accepted inputs,
 2. what an early-deferral rule (stop and defer when the margin interval lies below the threshold) saves,
 3. how far these policies are from the converse bound of the candidate frontier theorem:
      any delta-faithful policy with mean budget B has coverage <= Phi((B + log2/kappa)/L) + P(0 < K < kappa) + delta,
    where K is the binary KL divergence from p to the nearest edge of the threshold band, L = log(1/delta), and
    Phi(b) is the fractional-knapsack value max E[a] subject to E[a / K] <= b.
"""
import numpy as np
from scipy.stats import beta

rng = np.random.default_rng(20261116)
N = 40000
LAM, DSHOT = 0.30, 0.05
STAGES = [64, 128, 256, 512, 1024]
S = len(STAGES)


def kl(p, q):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def cp_arr(k, n, eta):
    lo = np.where(k > 0, beta.ppf(eta / 2, np.maximum(k, 1), n - k + 1), 0.0)
    hi = np.where(k < n, beta.ppf(1 - eta / 2, k + 1, np.maximum(n - k, 1)), 1.0)
    return lo, hi


def run_ladder(p, futility_eta=None):
    """Returns accept flag and shots per input. futility_eta: level of the interval used for early deferral."""
    n = len(p)
    k = np.zeros(n, int)
    m_prev = 0
    done = np.zeros(n, bool)
    acc = np.zeros(n, bool)
    shots = np.zeros(n)
    for M in STAGES:
        act = ~done
        k[act] += rng.binomial(M - m_prev, p[act])
        m_prev = M
        lo, hi = cp_arr(k[act], M, DSHOT / S)
        low_margin = np.maximum(np.maximum(2 * lo - 1, 1 - 2 * hi), 0.0)
        a = low_margin > LAM
        idx = np.where(act)[0]
        acc[idx[a]] = True
        shots[idx[a]] = M
        done[idx[a]] = True
        if futility_eta is not None and M < STAGES[-1]:
            lo2, hi2 = cp_arr(k[act], M, futility_eta)
            up_margin = np.maximum(2 * hi2 - 1, 1 - 2 * lo2)
            f = (up_margin <= LAM) & ~a
            shots[idx[f]] = M
            done[idx[f]] = True
    shots[~done] = STAGES[-1]
    return acc, shots


def fixed(p, M):
    k = rng.binomial(M, p)
    lo, hi = cp_arr(k, M, DSHOT)
    return np.maximum(np.maximum(2 * lo - 1, 1 - 2 * hi), 0.0) > LAM


def knapsack(K, above, b):
    """Phi(b): accept inputs in decreasing K until the cost E[a/K] reaches b (fractional at the margin ignored)."""
    Ks = np.sort(K[above])[::-1]
    cost = np.cumsum(1.0 / Ks) / len(K)
    return np.searchsorted(cost, b, side="right") / len(K)


# synthetic margins: mean about 0.63, about 18% above 0.9 and about 10% below 0.2
d = rng.beta(1.25, 0.72, N)
p = 0.5 + 0.5 * d * rng.choice([-1, 1], N)
print(f"synthetic margins: mean {d.mean():.3f}, share > 0.9: {(d > 0.9).mean():.3f}, share < 0.2: {(d < 0.2).mean():.3f}, "
      f"oracle coverage P(margin > {LAM}) = {(d > LAM).mean():.3f}")
edge = np.where(p > 0.5, (1 + LAM) / 2, (1 - LAM) / 2)
above = d > LAM
K = np.where(above, kl(p, edge), 0.0)
L = np.log(1 / DSHOT)

print("\nfixed budgets:   " + "  ".join(f"M={M}: cov {fixed(p, M).mean():.3f}" for M in STAGES))
rows = [("one-sided ladder (current)", None), ("early deferral, same interval level", DSHOT / S),
        ("early deferral, level 0.2", 0.2), ("early deferral, level 0.5", 0.5)]
for name, fe in rows:
    acc, sh = run_ladder(p, fe)
    B = sh.mean()
    waste = sh[~acc].sum() / sh.sum()
    best = min((Phi := knapsack(K, above, (B + np.log(2) / kap) / L)) + ((K > 0) & (K < kap)).mean() + DSHOT
               for kap in np.geomspace(1e-4, 0.5, 60))
    print(f"{name:38s} | coverage {acc.mean():.3f} | mean shots {B:6.1f} | share of shots spent on never-accepted inputs "
          f"{waste:.2f} | asymptotic frontier at this budget {knapsack(K, above, B / L):.3f} | converse bound {min(best, 1):.3f}")
