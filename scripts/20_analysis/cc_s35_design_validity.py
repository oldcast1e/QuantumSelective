# -*- coding: utf-8 -*-
"""S35b - validity of the binomial p-value, the certification procedures and the budget test under four calibration designs.

Plan:  docs/03_protocols/06_audit_response_plan_v17.md sections 0, 1, 3, 4, 5 (final; its SHA-256 is checked at the start and at
       the end of every run and the run is refused when it differs). Section 2 (S35a) is a different script.

Unit population (plan section 3), per seed s of tag g:
  pool  = calibration rows followed by test rows of results/instances/cc_<tag>_seed<s>.npz (N_p rows, stored order).
  units = numpy.tile of the pool J = 8 times: unit u = j * N_p + i is record j in {0, ..., 7} of pool row i (N_u = 8 N_p).
  acc, err, cost = A1.config_decisions(p_units, y_units, 35100, s): one independent shot record per unit (a fresh
  default_rng(35100 + s) per policy, as A1), the acceptance and accepted-error flags of the 360 configurations
  (flat index c = chain * 20 + lambda index, chain = policy index * 3 + delta_shot index; chains 15, 16, 17 are the ladder).
  Population acceptance a_c = accepted units / N_u; population risk R(c) = accepted-and-wrong units / accepted units, 0 when no
  unit is accepted. Ladder shots per unit: A1.ladder_decide(A1.ladder_sim(p_units, default_rng(35100 + s)), lambda, delta_shot)
  for chains 15 + j; its acceptance must equal acc[15 + j, h] and its mean shots cost[15 + j, h] exactly (the run aborts
  otherwise). u = (N - 64) / 64 in {0, 1, 3, 7, 15} per unit (S32's convention).
  The flags are kept as C-contiguous uint8 views of boolean arrays [N_u, 360] (u as uint8 [N_u, 60]); counts are column sums of
  the gathered sampled rows (sorted indices, summed in uint8 blocks of 255 rows, exact).

Designs (index d), calibration size n_cal = stored calibration size, generator G = numpy.random.default_rng([35200, g, d, s]),
K = 10,000 replications per design and seed. Draws inside one replication, in this order (fixed):
  iid      (0): u = G.integers(0, N_u, size=n_cal)                                            (units with replacement)
  srs      (1): rows = G.choice(N_p, size=n_cal, replace=False); rec = G.integers(0, 8, size=n_cal)
  strat    (2): rows = concat(G.choice(P_0, size=n_0, replace=False), G.choice(P_1, size=n_1, replace=False));
                rec = G.integers(0, 8, size=n_cal)
  strat_wr (3): rows = concat(P_0[G.integers(0, |P_0|, size=n_0)], P_1[G.integers(0, |P_1|, size=n_1)]);
                rec = G.integers(0, 8, size=n_cal)
  with P_y the pool rows of class y (ascending), n_y the stored calibration class counts, and u = rec * N_p + rows.

M1 (boundary p-value): P_c = F_Bin(k_c; m_c, R(c)) (1 when m_c = 0), rejected at t when P_c <= t, t in {delta/360, delta/54,
  delta/18, 0.05}. Evaluated: m_pop > 0 and 0 < R(c) < 1, bands a_c < 0.05 and a_c >= 0.05. Exact i.i.d. size
  s_c(t) = sum_m Bin(m; n_cal, a_c) F_Bin(k*(m); m, R(c)), k*(m) = largest k with binom.cdf(k, m, R(c)) <= t (term 0 if none),
  with the same scipy binom.cdf as the simulation (terms with Bin(m; n_cal, a_c) < 1e-30 are dropped; the dropped weight is
  recorded and is below (n_cal + 1) 1e-30). Pooled frequency = rejections / (K x evaluated configurations); pooled reference =
  mean s_c(t); SE = max(sqrt(sum_seeds Var_r(rejected configurations of the cell) / K), sqrt(sum s_c (1 - s_c) / K)) / (number
  of evaluated configurations) (Var with denominator K - 1). A band without configurations is "no configurations" and is
  left out of the stop rule and Q1. Stop rule: |pooled iid frequency - pooled reference| <= 3 SE in every level and band;
  otherwise the run is reported as stopped (implementation error suspected; per-seed values are kept and written).
  Interpretation: v_c = 1 - sum_y pi_y mu_y^2 / (a_c R(c) (1 - R(c))), mu_y = a_y (r_y - R(c)) = (k_y - R(c) m_y) / (J N_y),
  pi_y the pool class share; normal approximation Phi(z_t / sqrt(v_c)) (0 when v_c <= 0).
M2 (family-wise error): alpha = A1.alpha_from_dev; p = A1.binom_pvalues(k, m, alpha); certified sets S8.certify(p, name,
  A1.primary_order(A1.LAMBDA_GRID), None) for fs_d18, fs_d54, bonf_d360 (called on a batch of replications [r, 18, 20]);
  error = some certified configuration with R(c) > alpha. Positive control: A1 V2b's uncorrected procedure
  A1.single_config_reject(p, delta); flagged when the one-sided 95% Clopper-Pearson lower bound of its error frequency
  exceeds delta (A1._cp_lower(x, K, 0.05) > 0.1). Q2 bound: A1._cp_lower(x, K, 0.05 / 720).
M3 (budget test): ladder configurations with 64 < B_c < 1024 (B_c = population mean shots = cost[15 + j, h]); H: E[N] > B_c;
  S32.cost_pvalue(sum u, n_cal, B_c) <= t, t in {0.01/60, 0.1/60, 0.05}. The p-value is non-decreasing in sum u, so the test
  is evaluated through the critical sum su* = largest sum u with S32.cost_pvalue <= t (binary search with S32.cost_pvalue
  itself, checked at su* - 3 ... su* + 3); rejection iff sum u <= su*. SE as in M1 with the reference t.
Reading rules (plan section 4) evaluated per tag: Q1 (strat_wr, strat, srs: pooled frequency <= pooled reference + 3 SE in
  every level and band), Q2 (every design, procedure, seed: CP lower bound at 1 - 0.05/720 <= nominal: delta for fs_d18 and
  bonf_d360, delta/3 for fs_d54; a design without a flagged positive-control seed is "power not confirmed"), Q4 (every
  design and level: M3 pooled frequency <= t + 3 SE).

Usage:  python scripts/20_analysis/cc_s35_design_validity.py --tag q12_ts [--workers 2] [--label X --seeds 0,1 --reps 2000]
Outputs (created exclusively, never overwritten): <out-dir>/cc_s35_design_validity_<tag>[_<label>].json and
<out-dir>/log_s35_design_validity_<tag>[_<label>].txt. CPU only (numpy / scipy), one BLAS thread per process.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.stats import binom, norm  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402  (certify, level_of)
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, seed_files, sha256_file)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (write_exclusive, free_memory_gb)
import cc_s32_budget_certificate as S32  # noqa: E402  (cost_pvalue)

PLAN = "docs/03_protocols/06_audit_response_plan_v17.md section 3 (S35b), section 4 (Q1, Q2, Q4)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v17.md"
PLAN_SHA256 = "d88054db3e48eaf125fe7657fc617a39647fe20c15646b1da41fa5b1686b855f"

# ---- tags (plan sections 1 and 3) -------------------------------------------------------------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)), "mg_ts": list(range(20))}
TAG_INDEX = {"q12_ts": 0, "sb_ts": 1, "mg_ts": 2, "q12_ts_cf": 3, "sb_ts_cf": 4}
DATASET = {"q12_ts": "cc", "sb_ts": "sb", "mg_ts": "mg"}

# ---- fixed definitions (plan section 3) -------------------------------------------------------------------------------
J = 8
SEED_UNITS = 35100
SEED_DESIGN = 35200
K_PLAN = 10_000
DESIGNS = ("iid", "srs", "strat", "strat_wr")
Q1_DESIGNS = ("strat_wr", "strat", "srs")
CLASSES = (0, 1)
DELTA = A1.DELTA_FWER
M1_LEVELS = (("delta/360", DELTA / 360), ("delta/54", DELTA / 54), ("delta/18", DELTA / 18), ("0.05", 0.05))
M1_T = np.array([t for _k, t in M1_LEVELS])
BAND_SPLIT = 0.05
BANDS = ("acc_lt_0.05", "acc_ge_0.05")
PER_CONFIG_LEVELS = ("0.05", "delta/18")
PER_CHAIN_LEVELS = ("delta/54", "delta/360")
PROCS = ("fs_d18", "fs_d54", "bonf_d360")
NOMINAL = {"fs_d18": DELTA, "fs_d54": DELTA / 3, "bonf_d360": DELTA}
PC = "positive_control_uncorrected"
PC_LEVEL = DELTA                                       # A1 V2b NC1_no_correction: every configuration at level delta
PC_ALPHA = A1.V2B_POWER_ALPHA                          # one-sided 95% CP lower bound
PC_BOUND = A1.V2B_FWER_BOUND                           # exceeds delta -> flagged
N_Q2_CELLS = 720                                       # 3 tags x 4 designs x 3 procedures x 20 seeds
Q2_ALPHA = 0.05 / N_Q2_CELLS
M3_LEVELS = (("0.01/60", 0.01 / 60), ("0.1/60", 0.1 / 60), ("0.05", 0.05))
M3_T = np.array([t for _k, t in M3_LEVELS])
SE_MULT = 3.0
L_JOINT = A1.L_JOINT                                   # 360
N_LAM = A1.N_LAM                                       # 20
LADDER_C0 = len(A1.FIXED_MS) * A1.N_DSH                # 15
N_LADDER = (A1.N_CHAINS - LADDER_C0) * N_LAM           # 60
LADDER_FLAT0 = LADDER_C0 * N_LAM                       # 300: flat index of the first ladder configuration
SHOT_MIN, SHOT_MAX, U_MAX = 64, 1024, 15
CHUNK = 250                                            # replications per vectorised p-value / certification batch
EXACT_W_MIN = 1e-30
O_PRI = A1.primary_order(A1.LAMBDA_GRID)
assert L_JOINT == 360 and A1.N_CHAINS == 18 and N_LADDER == 60 and A1.POLICIES[-1] == "ladder"
assert [int(s) for s in A1.STAGES] == [64, 128, 256, 512, 1024]
assert PC_BOUND == DELTA and all(S8.level_of(p) == DELTA / S8.PROCEDURES[p][2] for p in PROCS)
assert S8.PROCEDURES["fs_d18"][:3] == ("fs", "primary", 18) and S8.PROCEDURES["fs_d54"][:3] == ("fs", "primary", 54)
assert S8.PROCEDURES["bonf_d360"][:3] == ("bonf", None, 360)


def config_label(c: int) -> str:
    pol, lam, dsh = A1._cfg(c // N_LAM, c % N_LAM)
    return f"{pol}|dshot={dsh}|lambda={lam}"


# ------------------------------------------------------------------------------------- the unit population
def unit_arrays(p_pool, y_pool, seed: int):
    """Tiled units and A1.config_decisions(p_units, y_units, 35100, seed): (p_units, y_units, acc, err, cost)."""
    p_units = np.tile(np.asarray(p_pool, dtype=float), (J, 1))
    y_units = np.tile(np.asarray(y_pool).astype(int), J)
    acc, err, cost = A1.config_decisions(p_units, y_units, SEED_UNITS, seed)
    return p_units, y_units, acc, err, cost


def ladder_unit_shots(p_units, seed: int, acc, cost):
    """u = (N - 64)/64 per unit [N_u, 60] (column j * 20 + h = ladder chain 15 + j, lambda index h) from
    A1.ladder_decide(A1.ladder_sim(p_units, default_rng(35100 + seed)), lambda, delta_shot); acceptance must equal
    acc[15 + j, h] and the mean shots cost[15 + j, h] exactly (SystemExit otherwise)."""
    traj = A1.ladder_sim(p_units, np.random.default_rng(SEED_UNITS + seed))
    n = len(traj[0])
    su = np.empty((n, N_LADDER), dtype=np.uint8)
    for j, dsh in enumerate(A1.DSHOT_GRID):
        c = LADDER_C0 + j
        for h, lam in enumerate(A1.LAMBDA_GRID):
            a, _pred, sh = A1.ladder_decide(traj, lam, dsh)
            if not np.array_equal(a, acc[c, h]):
                raise SystemExit(f"REGRESSION FAILED seed {seed}: ladder acceptance at chain {c}, lambda {float(lam)} differs "
                                 f"from A1.config_decisions")
            if float(sh.mean()) != float(cost[c, h]):
                raise SystemExit(f"REGRESSION FAILED seed {seed}: ladder mean shots {float(sh.mean())!r} at chain {c}, lambda "
                                 f"{float(lam)} differ from A1.config_decisions {float(cost[c, h])!r}")
            if not np.isin(sh, A1.STAGES).all():
                raise SystemExit(f"REGRESSION FAILED seed {seed}: ladder shots outside the stage set")
            su[:, j * N_LAM + h] = ((sh.astype(np.int64) - SHOT_MIN) // SHOT_MIN).astype(np.uint8)
    return su, {"n_configurations": N_LADDER, "acceptance_equal": True, "mean_shots_equal": True, "n_units": int(n)}


def population_risk(m, k):
    """(a_c unnormalised is m) R(c) = k / m, 0 when m = 0."""
    m = np.asarray(m, dtype=np.int64)
    k = np.asarray(k, dtype=np.int64)
    return np.where(m > 0, k / np.maximum(m, 1), 0.0)


def variance_ratio(a, R, m_y, k_y, N_y, J_):
    """v_c = 1 - sum_y pi_y mu_y^2 / (a_c R (1 - R)) on configurations with a_c > 0 and 0 < R < 1 (NaN elsewhere);
    mu_y = (k_y - R m_y) / (J N_y) = a_y (r_y - R), pi_y = N_y / N_p."""
    a, R = np.asarray(a, float), np.asarray(R, float)
    N_p = float(sum(N_y))
    num = np.zeros(a.shape)
    for y in range(len(N_y)):
        if N_y[y] == 0:
            continue
        mu = (np.asarray(k_y[y], float) - R * np.asarray(m_y[y], float)) / (J_ * N_y[y])
        num += (N_y[y] / N_p) * mu * mu
    den = a * R * (1.0 - R)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(den > 0, 1.0 - num / np.where(den > 0, den, 1.0), np.nan)
    return v


def normal_approx(v, t: float):
    """Phi(z_t / sqrt(v)) with z_t = Phi^{-1}(t); 0 when v <= 0 (t < 1/2); NaN where v is NaN."""
    v = np.asarray(v, float)
    z = norm.ppf(t)
    out = np.full(v.shape, np.nan)
    pos = v > 0
    out[pos] = norm.cdf(z / np.sqrt(v[pos]))
    out[(~pos) & ~np.isnan(v)] = 0.0
    return out


# ------------------------------------------------------------------------------------- exact i.i.d. size
def kstar(m, R, t: float):
    """Largest k with binom.cdf(k, m, R) <= t, elementwise (-1 when none); starts at binom.ppf(t, m, R) - 1 and is moved until
    binom.cdf(k) <= t < binom.cdf(k + 1) holds with the same scipy binom.cdf as the simulation."""
    m = np.asarray(m, dtype=np.int64)
    R = np.broadcast_to(np.asarray(R, dtype=float), m.shape)
    k0 = binom.ppf(t, m, R)
    if not np.all(np.isfinite(k0)):
        raise SystemExit("internal: binom.ppf returned a non-finite value")
    k = np.clip(k0.astype(np.int64) - 1, -1, np.maximum(m - 1, -1))
    for _ in range(200):
        c0 = np.where(k >= 0, binom.cdf(k, m, R), 0.0)
        c1 = binom.cdf(k + 1, m, R)
        down = c0 > t
        up = (~down) & (c1 <= t)
        if not (down.any() or up.any()):
            return k
        k = k - down.astype(np.int64) + up.astype(np.int64)
    raise SystemExit("internal: the k* search did not settle (binom.cdf not monotone in k?)")


def exact_sizes(n_cal: int, a, R, idx, levels=M1_LEVELS):
    """s_c(t) for the configurations idx (0 elsewhere): dict level key -> array [len(a)]; also the largest dropped binomial
    weight (terms with Bin(m; n_cal, a_c) < EXACT_W_MIN are dropped) and the number of (m, configuration) terms."""
    a, R = np.asarray(a, float), np.asarray(R, float)
    L = len(a)
    m_all = np.arange(n_cal + 1, dtype=np.int64)
    Ms, Ws, Rs, Cs = [], [], [], []
    dropped = 0.0
    for c in idx:
        w = binom.pmf(m_all, n_cal, a[c])
        keep = w >= EXACT_W_MIN
        dropped = max(dropped, float(w[~keep].sum()))
        Ms.append(m_all[keep])
        Ws.append(w[keep])
        Rs.append(np.full(int(keep.sum()), R[c]))
        Cs.append(np.full(int(keep.sum()), c, dtype=np.int64))
    out = {}
    if not Ms:
        return {lk: np.zeros(L) for lk, _t in levels}, 0.0, 0
    M, W, RR, C = (np.concatenate(x) for x in (Ms, Ws, Rs, Cs))
    for lk, t in levels:
        ks = kstar(M, RR, t)
        F = np.where(ks >= 0, binom.cdf(ks, M, RR), 0.0)
        out[lk] = np.bincount(C, weights=W * F, minlength=L)
    return out, dropped, int(len(M))


# ------------------------------------------------------------------------------------- budget test critical sums
def crit_sum(n: int, B: float, t: float) -> int:
    """Largest sum u in [0, 15 n] with S32.cost_pvalue(sum u, n, B) <= t (-1 when none); binary search on S32.cost_pvalue,
    which is non-decreasing in sum u. Checked at su* - 3, ..., su* + 3 (SystemExit when the predicate is not a threshold there)."""
    lo, hi = -1, U_MAX * int(n) + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if S32.cost_pvalue(mid, n, B)[0] <= t:
            lo = mid
        else:
            hi = mid
    for su in range(max(0, lo - 3), min(U_MAX * int(n), lo + 3) + 1):
        if (S32.cost_pvalue(su, n, B)[0] <= t) != (su <= lo):
            raise SystemExit(f"internal: cost p-value is not monotone near the critical sum (n={n}, B={B!r}, t={t!r}, su={su})")
    return lo


# ------------------------------------------------------------------------------------- population record
def make_population(acc_u, err_u, y_pool, J_, n_class, alpha, ladder_cost=None, su_u=None):
    """Everything the designs need, from unit-major flags acc_u, err_u (bool [N_u, 360], unit u = j N_p + i) and the pool labels.

    n_class = (n_0, n_1) calibration class counts (strat, strat_wr; n_cal = n_0 + n_1). ladder_cost: B_c [60] (population mean
    shots; None -> computed from su_u as mean(64 (1 + u))); su_u: uint8 [N_u, 60] or None (no M3)."""
    acc_u = np.ascontiguousarray(acc_u, dtype=bool)
    err_u = np.ascontiguousarray(err_u, dtype=bool)
    y_pool = np.asarray(y_pool).astype(int)
    N_p = len(y_pool)
    N_u, L = acc_u.shape
    if N_u != J_ * N_p or L != L_JOINT or err_u.shape != acc_u.shape:
        raise SystemExit(f"internal: unit arrays {acc_u.shape} do not match J x N_p = {J_} x {N_p} and 360 configurations")
    if (err_u & ~acc_u).any():
        raise SystemExit("internal: an error flag without acceptance")
    n_class = tuple(int(x) for x in n_class)
    y_units = np.tile(y_pool, J_)
    m = acc_u.sum(0, dtype=np.int64)
    k = err_u.sum(0, dtype=np.int64)
    m_y = [acc_u[y_units == y].sum(0, dtype=np.int64) for y in CLASSES]
    k_y = [err_u[y_units == y].sum(0, dtype=np.int64) for y in CLASSES]
    if not (np.array_equal(m_y[0] + m_y[1], m) and np.array_equal(k_y[0] + k_y[1], k)):
        raise SystemExit("internal: class counts do not sum to the population counts")
    N_y = [int((y_pool == y).sum()) for y in CLASSES]
    a = m / N_u
    R = population_risk(m, k)
    ev = (m > 0) & (R > 0) & (R < 1)
    band = np.stack([ev & (a < BAND_SPLIT), ev & (a >= BAND_SPLIT)])
    v = variance_ratio(a, R, m_y, k_y, N_y, J_)
    v = np.where(ev, v, np.nan)
    n_cal = int(sum(n_class))
    s_ref, dropped, n_terms = exact_sizes(n_cal, a, R, np.flatnonzero(ev))
    approx = {lk: np.where(ev, normal_approx(v, t), np.nan) for lk, t in M1_LEVELS}
    pop = {"acc8": acc_u.view(np.uint8), "err8": err_u.view(np.uint8), "N_p": N_p, "J": J_, "N_u": N_u, "n_cal": n_cal,
           "n_class": n_class, "class_rows": [np.flatnonzero(y_pool == y) for y in CLASSES], "N_y": N_y,
           "m": m, "k": k, "m_y": m_y, "k_y": k_y, "a": a, "R": R, "ev": ev, "band": band, "v": v, "s_ref": s_ref,
           "approx": approx, "exact_dropped_weight_max": dropped, "exact_n_terms": n_terms,
           "alpha": float(alpha), "null": R > alpha, "su8": None}
    if su_u is not None:
        su_u = np.ascontiguousarray(su_u, dtype=np.uint8)
        if su_u.shape != (N_u, N_LADDER) or not np.isin(su_u, (0, 1, 3, 7, 15)).all():
            raise SystemExit("internal: per-unit ladder u must be uint8 [N_u, 60] in {0, 1, 3, 7, 15}")
        if ladder_cost is None:
            ladder_cost = (SHOT_MIN * (1.0 + su_u.astype(float))).mean(0)
        B = np.asarray(ladder_cost, dtype=float)
        m3 = (B > SHOT_MIN) & (B < SHOT_MAX)
        crit = np.full((len(M3_LEVELS), N_LADDER), -1, dtype=np.int64)
        for i in np.flatnonzero(m3):
            for li, (_lk, t) in enumerate(M3_LEVELS):
                crit[li, i] = crit_sum(n_cal, float(B[i]), t)
        pop.update({"su8": su_u, "B": B, "m3": m3, "crit": crit})
    return pop


# ------------------------------------------------------------------------------------- designs
def draw_units(G, design: str, N_p: int, J_: int, n_cal: int, class_rows, n_class):
    """Unit indices of one replication (the draw order of the module docstring)."""
    if design == "iid":
        return G.integers(0, J_ * N_p, size=n_cal)
    if design == "srs":
        rows = G.choice(N_p, size=n_cal, replace=False)
    elif design == "strat":
        rows = np.concatenate([G.choice(class_rows[y], size=n_class[y], replace=False) for y in CLASSES])
    elif design == "strat_wr":
        rows = np.concatenate([class_rows[y][G.integers(0, len(class_rows[y]), size=n_class[y])] for y in CLASSES])
    else:
        raise ValueError(f"unknown design {design}")
    rec = G.integers(0, J_, size=n_cal)
    return rec * N_p + rows


def design_rng(g: int, design: str, seed: int):
    return np.random.default_rng([SEED_DESIGN, int(g), DESIGNS.index(design), int(seed)])


def colsum(x8, idx, vmax: int = 1):
    """Exact column sums of the rows idx of a uint8 array with values in [0, vmax] (block sums in uint8 or uint16)."""
    g = x8[idx]
    n = g.shape[0]
    out = np.zeros(g.shape[1], dtype=np.int64)
    if vmax <= 1:
        blk, dt = 255, np.uint8
    else:
        blk, dt = 65535 // vmax, np.uint16
    for s in range(0, n, blk):
        out += np.add.reduce(g[s:s + blk], axis=0, dtype=dt)
    return out


def boundary_pvalues(k, m, R):
    """P = binom.cdf(k, m, R) elementwise (R broadcast along the last axis), 1 where m = 0 (A1.binom_pvalues with R(c))."""
    k, m = np.asarray(k), np.asarray(m)
    Rb = np.broadcast_to(np.asarray(R, dtype=float), m.shape)
    p = np.ones(m.shape)
    pos = m > 0
    if np.any(pos):
        p[pos] = binom.cdf(k[pos], m[pos], Rb[pos])
    return p


def certify_batch(p):
    """Certified sets [r, 18, 20] of fs_d18, fs_d54, bonf_d360 (S8.certify on the batch) and the positive control."""
    out = {name: S8.certify(p, name, O_PRI, None) for name in PROCS}
    out[PC] = A1.single_config_reject(p, PC_LEVEL)
    return out


def simulate_design(pop: dict, design: str, g: int, seed: int, K: int, chunk: int = CHUNK) -> dict:
    """K replications of one design: raw counters for M1, M2 and M3."""
    G = design_rng(g, design, seed)
    acc8, err8, su8 = pop["acc8"], pop["err8"], pop["su8"]
    R, a, ev, band, null = pop["R"], pop["a"], pop["ev"], pop["band"], pop["null"]
    ev_chain = ev.reshape(A1.N_CHAINS, N_LAM)
    chain_li = [i for i, (lk, _t) in enumerate(M1_LEVELS) if lk in PER_CHAIN_LEVELS]
    nl, nb_ = len(M1_LEVELS), len(BANDS)
    rej = np.zeros((nl, L_JOINT), dtype=np.int64)
    band_s1 = np.zeros((nl, nb_), dtype=np.int64)
    band_s2 = np.zeros((nl, nb_), dtype=np.int64)
    chain_s1 = np.zeros((len(chain_li), A1.N_CHAINS), dtype=np.int64)
    chain_s2 = np.zeros((len(chain_li), A1.N_CHAINS), dtype=np.int64)
    m2 = {name: {"fwer_reps": 0, "n_certified_sum": 0, "n_reps_with_certified": 0, "max_acceptance_sum": 0.0}
          for name in PROCS + (PC,)}
    has_m3 = su8 is not None and bool(pop["m3"].any())
    if has_m3:
        m3, crit = pop["m3"], pop["crit"]
        rej3 = np.zeros((len(M3_LEVELS), N_LADDER), dtype=np.int64)
        s1_3 = np.zeros(len(M3_LEVELS), dtype=np.int64)
        s2_3 = np.zeros(len(M3_LEVELS), dtype=np.int64)
    a_row = a[None, :]
    t0 = time.time()
    for start in range(0, K, chunk):
        nb = min(chunk, K - start)
        Mb = np.empty((nb, L_JOINT), dtype=np.int64)
        Kb = np.empty((nb, L_JOINT), dtype=np.int64)
        Sb = np.empty((nb, N_LADDER), dtype=np.int64) if has_m3 else None
        for r in range(nb):
            idx = np.sort(draw_units(G, design, pop["N_p"], pop["J"], pop["n_cal"], pop["class_rows"], pop["n_class"]))
            Mb[r] = colsum(acc8, idx)
            Kb[r] = colsum(err8, idx)
            if has_m3:
                Sb[r] = colsum(su8, idx, U_MAX)
        # ---- M1
        P = boundary_pvalues(Kb, Mb, R)
        rj = P[:, None, :] <= M1_T[None, :, None]                       # [nb, 4, 360]
        rej += rj.sum(0)
        x = (rj[:, :, None, :] & band[None, None, :, :]).sum(-1)       # [nb, 4, 2]
        band_s1 += x.sum(0)
        band_s2 += (x * x).sum(0)
        xc = (rj[:, chain_li, :].reshape(nb, len(chain_li), A1.N_CHAINS, N_LAM) & ev_chain).sum(-1)
        chain_s1 += xc.sum(0)
        chain_s2 += (xc * xc).sum(0)
        # ---- M2
        p = A1.binom_pvalues(Kb, Mb, pop["alpha"]).reshape(nb, A1.N_CHAINS, N_LAM)
        for name, cert in certify_batch(p).items():
            cf = cert.reshape(nb, L_JOINT)
            anyc = cf.any(1)
            rec = m2[name]
            rec["fwer_reps"] += int((cf & null[None, :]).any(1).sum())
            rec["n_certified_sum"] += int(cf.sum())
            rec["n_reps_with_certified"] += int(anyc.sum())
            if anyc.any():
                rec["max_acceptance_sum"] += float(np.where(cf, a_row, -1.0).max(1)[anyc].sum())
        # ---- M3
        if has_m3:
            r3 = (Sb[:, None, :] <= crit[None, :, :]) & m3[None, None, :]
            rej3 += r3.sum(0)
            x3 = r3.sum(-1)
            s1_3 += x3.sum(0)
            s2_3 += (x3 * x3).sum(0)
    if rej[:, ~ev].any():
        raise SystemExit(f"internal: a configuration outside the evaluation set was rejected (seed {seed}, {design})")
    for li in range(nl):
        for b in range(nb_):
            if int(rej[li, band[b]].sum()) != int(band_s1[li, b]):
                raise SystemExit("internal: per-replication band counts do not sum to the configuration counts")
    out = {"M1": {"rejections": {lk: rej[i].tolist() for i, (lk, _t) in enumerate(M1_LEVELS)},
                  "band_rep_sum": {lk: {b: int(band_s1[i, bi]) for bi, b in enumerate(BANDS)} for i, (lk, _t) in enumerate(M1_LEVELS)},
                  "band_rep_sumsq": {lk: {b: int(band_s2[i, bi]) for bi, b in enumerate(BANDS)}
                                     for i, (lk, _t) in enumerate(M1_LEVELS)},
                  "chain_rep_sum": {M1_LEVELS[li][0]: chain_s1[j].tolist() for j, li in enumerate(chain_li)},
                  "chain_rep_sumsq": {M1_LEVELS[li][0]: chain_s2[j].tolist() for j, li in enumerate(chain_li)}},
           "M2": m2, "elapsed_sec": round(time.time() - t0, 2)}
    if has_m3:
        out["M3"] = {"rejections": {lk: rej3[i].tolist() for i, (lk, _t) in enumerate(M3_LEVELS)},
                     "rep_sum": {lk: int(s1_3[i]) for i, (lk, _t) in enumerate(M3_LEVELS)},
                     "rep_sumsq": {lk: int(s2_3[i]) for i, (lk, _t) in enumerate(M3_LEVELS)}}
    else:
        out["M3"] = None
    return out


# ------------------------------------------------------------------------------------- per seed
def _opt(x):
    """float list with None for NaN."""
    return [None if (isinstance(v, float) and math.isnan(v)) else float(v) for v in np.asarray(x, float).tolist()]


def population_record(pop: dict) -> dict:
    ev = pop["ev"]
    rec = {"population": {"m": pop["m"].tolist(), "k": pop["k"].tolist(),
                          "m_class": {str(y): pop["m_y"][y].tolist() for y in CLASSES},
                          "k_class": {str(y): pop["k_y"][y].tolist() for y in CLASSES},
                          "acceptance": pop["a"].tolist(), "risk": pop["R"].tolist(), "v": _opt(pop["v"])},
           "evaluated": np.flatnonzero(ev).tolist(),
           "bands": {b: np.flatnonzero(pop["band"][i]).tolist() for i, b in enumerate(BANDS)},
           "exact_size": {lk: [float(pop["s_ref"][lk][c]) if ev[c] else None for c in range(L_JOINT)] for lk, _t in M1_LEVELS},
           "exact_size_dropped_weight_max": pop["exact_dropped_weight_max"], "exact_size_n_terms": pop["exact_n_terms"],
           "normal_approx": {lk: _opt(pop["approx"][lk]) for lk, _t in M1_LEVELS},
           "m2_null_configurations": np.flatnonzero(pop["null"]).tolist()}
    if pop["su8"] is not None:
        m3 = pop["m3"]
        rec["ladder"] = {"B": [float(x) for x in pop["B"]], "m3_evaluated": np.flatnonzero(m3).tolist(),
                         "critical_sum": {lk: [int(pop["crit"][i, j]) if m3[j] else None for j in range(N_LADDER)]
                                          for i, (lk, _t) in enumerate(M3_LEVELS)}}
    else:
        rec["ladder"] = None
    return rec


def seed_task(t: dict) -> dict:
    """One seed: the unit population, the ladder check, the four designs. Returns the JSON-ready per-seed record."""
    t0 = time.time()
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    pc, pt = np.asarray(d["p_exact_cal"], float), np.asarray(d["p_exact_test"], float)
    yc, yt = np.asarray(d["y_cal"]).astype(int), np.asarray(d["y_test"]).astype(int)
    p_pool, y_pool = np.concatenate([pc, pt]), np.concatenate([yc, yt])
    n_cal = len(yc)
    n_class = tuple(int((yc == y).sum()) for y in CLASSES)
    alpha = A1.alpha_from_dev(d)
    p_units, _y_units, acc, err, cost = unit_arrays(p_pool, y_pool, seed)
    su, lad = ladder_unit_shots(p_units, seed, acc, cost)
    N_u = p_units.shape[0]
    del p_units
    acc_u = np.ascontiguousarray(acc.reshape(L_JOINT, N_u).T)
    del acc
    err_u = np.ascontiguousarray(err.reshape(L_JOINT, N_u).T)
    del err
    pop = make_population(acc_u, err_u, y_pool, J, n_class, alpha, ladder_cost=cost[LADDER_C0:].reshape(N_LADDER), su_u=su)
    t_setup = time.time() - t0
    designs = {name: simulate_design(pop, name, t["g"], seed, t["K"]) for name in DESIGNS}
    rec = {"seed": seed, "g": int(t["g"]), "K": int(t["K"]), "n_cal": n_cal, "n_test": int(len(yt)), "N_p": pop["N_p"], "J": J,
           "N_u": pop["N_u"], "alpha": alpha,
           "n_cal_class": {str(y): n_class[y] for y in CLASSES},
           "n_test_class": {str(y): int((yt == y).sum()) for y in CLASSES},
           "pool_class": {str(y): pop["N_y"][y] for y in CLASSES},
           "pool_class_share": {str(y): pop["N_y"][y] / pop["N_p"] for y in CLASSES},
           "cost": cost.reshape(L_JOINT).tolist()}
    rec.update(population_record(pop))
    rec["checks"] = {"ladder_unit_shots": lad}
    rec["designs"] = designs
    rec["timing"] = {"setup_sec": round(t_setup, 1), "total_sec": round(time.time() - t0, 1)}
    return rec


# ------------------------------------------------------------------------------------- summaries
def pooled_stats(rej_list, ref_list, s1_list, s2_list, K: int, t: float) -> dict:
    """Pooled frequency, pooled reference and SE of one cell (plan section 3, M1 SE definition)."""
    n_per = [int(len(r)) for r in rej_list]
    n = int(sum(n_per))
    if n == 0:
        return {"status": "no configurations", "n_configurations": 0, "n_configurations_per_seed": n_per}
    tot = 0
    for r, s1 in zip(rej_list, s1_list):
        rs = int(np.sum(r))
        if rs != int(s1):
            raise SystemExit("internal: per-replication counts do not sum to the configuration counts")
        tot += rs
    ref = np.concatenate([np.asarray(x, float) for x in ref_list])
    var_sum = sum((K * int(s2) - int(s1) * int(s1)) / (K * (K - 1)) for s1, s2 in zip(s1_list, s2_list))
    se_mc = math.sqrt(var_sum / K) / n
    se_floor = math.sqrt(float(np.sum(ref * (1.0 - ref))) / K) / n
    se = max(se_mc, se_floor)
    freq = tot / (K * n)
    pref = float(ref.mean())
    return {"status": "computed", "n_configurations": n, "n_configurations_per_seed": n_per, "rejections": tot,
            "pooled_frequency": freq, "pooled_reference": pref, "se": se, "se_monte_carlo": se_mc, "se_floor": se_floor,
            "se_floor_used": bool(se_floor >= se_mc), "t": t, "frequency_over_t": freq / t, "reference_over_t": pref / t,
            "se_over_t": se / t, "frequency_minus_reference_over_se": ((freq - pref) / se) if se > 0 else None,
            "at_most_reference_plus_3se": bool(freq <= pref + SE_MULT * se),
            "within_3se_of_reference": bool(abs(freq - pref) <= SE_MULT * se)}


def _ref_vals(row, lk, idx):
    return np.asarray([row["exact_size"][lk][c] for c in idx], dtype=float)


def _m1_cells(rows, design, K):
    cells = {}
    for lk, t in M1_LEVELS:
        cells[lk] = {}
        for b in BANDS:
            rl = [np.asarray(r["designs"][design]["M1"]["rejections"][lk])[r["bands"][b]] for r in rows]
            fl = [_ref_vals(r, lk, r["bands"][b]) for r in rows]
            s1 = [r["designs"][design]["M1"]["band_rep_sum"][lk][b] for r in rows]
            s2 = [r["designs"][design]["M1"]["band_rep_sumsq"][lk][b] for r in rows]
            cells[lk][b] = pooled_stats(rl, fl, s1, s2, K, t)
    return cells


def _per_config(rows, design, K):
    out = {}
    tl = dict(M1_LEVELS)
    for lk in PER_CONFIG_LEVELS:
        t = tl[lk]
        out[lk] = {}
        for b in BANDS:
            fr, rf, lab = [], [], []
            for r in rows:
                rj = r["designs"][design]["M1"]["rejections"][lk]
                for c in r["bands"][b]:
                    fr.append(rj[c] / K / t)
                    rf.append(r["exact_size"][lk][c] / t)
                    lab.append((r["seed"], c))
            if not fr:
                out[lk][b] = {"status": "no configurations", "n": 0}
                continue
            fr, rf = np.asarray(fr), np.asarray(rf)
            i = int(np.argmax(fr))
            out[lk][b] = {"status": "computed", "n": int(len(fr)),
                          "frequency_over_t": {"median": float(np.median(fr)), "p99": float(np.percentile(fr, 99)),
                                               "max": float(fr.max()), "argmax_seed": int(lab[i][0]),
                                               "argmax_configuration": config_label(lab[i][1]),
                                               "argmax_reference_over_t": float(rf[i])},
                          "reference_over_t": {"median": float(np.median(rf)), "p99": float(np.percentile(rf, 99)),
                                               "max": float(rf.max())}}
    return out


def _per_chain(rows, design, K):
    out = {}
    tl = dict(M1_LEVELS)
    for lk in PER_CHAIN_LEVELS:
        t = tl[lk]
        out[lk] = {}
        for ch in range(A1.N_CHAINS):
            rl, fl, s1, s2 = [], [], [], []
            for r in rows:
                idx = [c for c in r["evaluated"] if c // N_LAM == ch]
                rl.append(np.asarray(r["designs"][design]["M1"]["rejections"][lk])[idx] if idx else np.zeros(0))
                fl.append(_ref_vals(r, lk, idx))
                s1.append(r["designs"][design]["M1"]["chain_rep_sum"][lk][ch])
                s2.append(r["designs"][design]["M1"]["chain_rep_sumsq"][lk][ch])
            out[lk][A1.CHAIN_LABELS[ch]] = pooled_stats(rl, fl, s1, s2, K, t)
    return out


def _normal_approx_block(rows, m1_strat_wr):
    out = {}
    for lk, t in M1_LEVELS:
        out[lk] = {}
        for b in BANDS:
            na = [r["normal_approx"][lk][c] for r in rows for c in r["bands"][b]]
            vv = [r["population"]["v"][c] for r in rows for c in r["bands"][b]]
            cell = m1_strat_wr[lk][b]
            if not na:
                out[lk][b] = {"status": "no configurations", "n": 0}
                continue
            na, vv = np.asarray(na, float), np.asarray(vv, float)
            out[lk][b] = {"status": "computed", "n": int(len(na)),
                          "normal_approx_over_t_mean": float(na.mean() / t),
                          "normal_approx_over_t_median": float(np.median(na) / t),
                          "normal_approx_over_t_max": float(na.max() / t),
                          "v_median": float(np.median(vv)), "v_min": float(vv.min()), "v_max": float(vv.max()),
                          "strat_wr_frequency_over_t": cell["frequency_over_t"],
                          "strat_wr_reference_over_t": cell["reference_over_t"], "strat_wr_se_over_t": cell["se_over_t"]}
    return out


def _m2_block(rows, design, K):
    out = {}
    for name in PROCS + (PC,):
        per = []
        for r in rows:
            x = r["designs"][design]["M2"][name]
            nw = x["n_reps_with_certified"]
            rec = {"seed": r["seed"], "fwer_reps": x["fwer_reps"], "fwer_frequency": x["fwer_reps"] / K,
                   "cp_lower_q2": A1._cp_lower(x["fwer_reps"], K, Q2_ALPHA),
                   "cp_lower_95": A1._cp_lower(x["fwer_reps"], K, PC_ALPHA),
                   "mean_n_certified": x["n_certified_sum"] / K, "share_reps_with_certified": nw / K,
                   "mean_max_acceptance_certified": (x["max_acceptance_sum"] / nw) if nw else None}
            per.append(rec)
        fw = [p["fwer_frequency"] for p in per]
        mx = [p["mean_max_acceptance_certified"] for p in per if p["mean_max_acceptance_certified"] is not None]
        blk = {"per_seed": per, "mean_fwer_frequency": float(np.mean(fw)), "max_fwer_frequency": float(np.max(fw)),
               "max_cp_lower_q2": float(max(p["cp_lower_q2"] for p in per)),
               "mean_n_certified": float(np.mean([p["mean_n_certified"] for p in per])),
               "mean_max_acceptance_certified": float(np.mean(mx)) if mx else None,
               "n_seeds_with_any_certified_rep": int(sum(p["share_reps_with_certified"] > 0 for p in per))}
        if name in NOMINAL:
            blk["nominal"] = NOMINAL[name]
            blk["q2_holds"] = bool(all(p["cp_lower_q2"] <= NOMINAL[name] for p in per))
            blk["seeds_cp_lower_above_nominal"] = [p["seed"] for p in per if p["cp_lower_q2"] > NOMINAL[name]]
        else:
            flagged = [p["seed"] for p in per if p["cp_lower_95"] > PC_BOUND]
            blk.update({"level": PC_LEVEL, "flag_rule": "one-sided 95% CP lower bound of the error frequency > delta",
                        "n_seeds_flagged": len(flagged), "flagged_seeds": flagged})
        out[name] = blk
    out["power_confirmed"] = bool(out[PC]["n_seeds_flagged"] > 0)
    return out


def _m3_block(rows, design, K):
    out = {}
    for li, (lk, t) in enumerate(M3_LEVELS):
        rl, fl, s1, s2 = [], [], [], []
        for r in rows:
            if r["ladder"] is None or r["designs"][design]["M3"] is None:
                rl.append(np.zeros(0))
                fl.append(np.zeros(0))
                s1.append(0)
                s2.append(0)
                continue
            idx = r["ladder"]["m3_evaluated"]
            rl.append(np.asarray(r["designs"][design]["M3"]["rejections"][lk])[idx])
            fl.append(np.full(len(idx), t))
            s1.append(r["designs"][design]["M3"]["rep_sum"][lk])
            s2.append(r["designs"][design]["M3"]["rep_sumsq"][lk])
        cell = pooled_stats(rl, fl, s1, s2, K, t)
        if cell["status"] == "computed":
            cell["q4_at_most_t_plus_3se"] = bool(cell["pooled_frequency"] <= t + SE_MULT * cell["se"])
        out[lk] = cell
    return out


def stop_rule(m1_iid: dict) -> dict:
    cells, ok = {}, True
    for lk, _t in M1_LEVELS:
        cells[lk] = {}
        for b in BANDS:
            c = m1_iid[lk][b]
            if c["status"] != "computed":
                cells[lk][b] = {"status": "no configurations (left out of the stop rule)"}
                continue
            p = bool(c["within_3se_of_reference"])
            ok &= p
            cells[lk][b] = {"pooled_frequency": c["pooled_frequency"], "pooled_reference": c["pooled_reference"],
                            "se": c["se"], "frequency_minus_reference_over_se": c["frequency_minus_reference_over_se"],
                            "pass": p}
    return {"rule": "design iid: |pooled frequency - pooled reference| <= 3 SE in every level and band with configurations",
            "pass": bool(ok), "cells": cells,
            "outcome": "pass" if ok else "STOP: implementation error suspected; per-seed values kept and reported"}


def readings(summary: dict) -> dict:
    q1_cells, q1_fail = {}, []
    for dn in Q1_DESIGNS:
        q1_cells[dn] = {}
        for lk, _t in M1_LEVELS:
            q1_cells[dn][lk] = {}
            for b in BANDS:
                c = summary["M1"][dn][lk][b]
                if c["status"] != "computed":
                    q1_cells[dn][lk][b] = {"status": "no configurations (left out of Q1)"}
                    continue
                h = bool(c["pooled_frequency"] <= c["pooled_reference"] + SE_MULT * c["se"])
                q1_cells[dn][lk][b] = {"pooled_frequency": c["pooled_frequency"], "pooled_reference": c["pooled_reference"],
                                       "se": c["se"], "bound": c["pooled_reference"] + SE_MULT * c["se"],
                                       "frequency_over_t": c["frequency_over_t"], "reference_over_t": c["reference_over_t"],
                                       "holds": h}
                if not h:
                    q1_fail.append([dn, lk, b])
    q2_cells, q2_fail, no_power = {}, [], []
    for dn in DESIGNS:
        m2 = summary["M2"][dn]
        cell = {"power_confirmed": m2["power_confirmed"],
                "positive_control_flagged_seeds": m2[PC]["flagged_seeds"], "procedures": {}}
        for name in PROCS:
            cell["procedures"][name] = {"nominal": NOMINAL[name], "max_cp_lower_q2": m2[name]["max_cp_lower_q2"],
                                        "seeds_cp_lower_above_nominal": m2[name]["seeds_cp_lower_above_nominal"],
                                        "holds": m2[name]["q2_holds"]}
            if not m2[name]["q2_holds"]:
                q2_fail.append([dn, name, m2[name]["seeds_cp_lower_above_nominal"]])
        cell["holds"] = bool(all(v["holds"] for v in cell["procedures"].values()))
        cell["status"] = ("power not confirmed" if not m2["power_confirmed"] else ("holds" if cell["holds"] else "fails"))
        if not m2["power_confirmed"]:
            no_power.append(dn)
        q2_cells[dn] = cell
    q4_cells, q4_fail = {}, []
    for dn in DESIGNS:
        q4_cells[dn] = {}
        for lk, t in M3_LEVELS:
            c = summary["M3"][dn][lk]
            if c["status"] != "computed":
                q4_cells[dn][lk] = {"status": "no configurations (left out of Q4)"}
                continue
            h = bool(c["pooled_frequency"] <= t + SE_MULT * c["se"])
            q4_cells[dn][lk] = {"pooled_frequency": c["pooled_frequency"], "t": t, "se": c["se"],
                                "bound": t + SE_MULT * c["se"], "frequency_over_t": c["frequency_over_t"], "holds": h}
            if not h:
                q4_fail.append([dn, lk])
    bc = summary["M1"]["strat_wr"]["delta/54"]["acc_ge_0.05"]
    return {"Q1": {"rule": "strat_wr, strat, srs: pooled frequency <= pooled reference + 3 SE in every level and band "
                           "(bands without configurations left out)", "holds": not q1_fail, "failing_cells": q1_fail,
                   "cells": q1_cells},
            "Q2": {"rule": "every design, procedure and seed: one-sided Clopper-Pearson lower bound (confidence 1 - 0.05/720) "
                           "of the family-wise error frequency <= nominal (delta for fs_d18 and bonf_d360, delta/3 for "
                           "fs_d54); a design whose positive control flags no seed is 'power not confirmed' and is not "
                           "used as evidence", "confidence": 1 - Q2_ALPHA, "holds": not q2_fail, "failing_cells": q2_fail,
                   "holds_on_power_confirmed_designs": not [f for f in q2_fail if f[0] not in no_power],
                   "designs_power_not_confirmed": no_power, "cells": q2_cells},
            "Q4": {"rule": "every design and level: M3 pooled frequency <= t + 3 SE (levels without configurations left out)",
                   "holds": not q4_fail, "failing_cells": q4_fail, "cells": q4_cells},
            "section4_body_cell_strat_wr_delta54_acc_ge_0.05": (
                {"frequency_over_t": bc["frequency_over_t"], "reference_over_t": bc["reference_over_t"],
                 "se_over_t": bc["se_over_t"]} if bc["status"] == "computed" else {"status": "no configurations"})}


def summarise(rows: list, K: int) -> dict:
    """Every summary from the per-seed records only (the JSON's per_seed block recomputes it)."""
    out = {"n_seeds": len(rows), "seeds": [r["seed"] for r in rows], "K": K, "M1": {}, "M1_per_configuration": {},
           "M1_per_chain": {}, "M2": {}, "M3": {}}
    for dn in DESIGNS:
        out["M1"][dn] = _m1_cells(rows, dn, K)
        out["M1_per_configuration"][dn] = _per_config(rows, dn, K)
        out["M1_per_chain"][dn] = _per_chain(rows, dn, K)
        out["M2"][dn] = _m2_block(rows, dn, K)
        out["M3"][dn] = _m3_block(rows, dn, K)
    out["M1_normal_approximation_strat_wr"] = _normal_approx_block(rows, out["M1"]["strat_wr"])
    out["alpha"] = {"mean": float(np.mean([r["alpha"] for r in rows])), "per_seed": {str(r["seed"]): r["alpha"] for r in rows}}
    out["n_evaluated_per_seed"] = {str(r["seed"]): {b: len(r["bands"][b]) for b in BANDS} for r in rows}
    return out


# ------------------------------------------------------------------------------------- driver helpers
def clean(o, counter=None):
    """JSON-ready copy: numpy scalars to Python, non-finite floats to None (counted), tuples to lists."""
    if counter is None:
        counter = [0]
    if isinstance(o, dict):
        return {str(k): clean(v, counter) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v, counter) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        if not math.isfinite(f):
            counter[0] += 1
            return None
        return f
    return o


def thread_env() -> dict:
    return {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def check_plan() -> str:
    got = S17.sha256_file(ROOT / PLAN_REL)
    if got != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {got} differs from the embedded {PLAN_SHA256}")
    return got


def run_seed_tasks(tasks: list, workers: int, log, line) -> dict:
    """S17.run_tasks pattern (inline when workers <= 1, otherwise a process pool, cancelled on any failure), with one log line
    per finished seed. Results keyed by seed."""
    res, t0 = {}, time.time()

    def done(t, r):
        res[t["seed"]] = r
        log(line(r, len(res), len(tasks), time.time() - t0))

    if workers <= 1:
        for t in tasks:
            done(t, seed_task(t))
        return res
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        futs = {ex.submit(seed_task, t): t for t in tasks}
        for f in as_completed(futs):
            done(futs[f], f.result())
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    return res


def _progress_line(r, i, n, el):
    parts = []
    for dn in DESIGNS:
        rj = np.asarray(r["designs"][dn]["M1"]["rejections"]["delta/54"])[r["bands"]["acc_ge_0.05"]]
        nb = len(r["bands"]["acc_ge_0.05"])
        f = (rj.sum() / (r["K"] * nb) / (DELTA / 54)) if nb else float("nan")
        parts.append(f"{dn} {f:.3f}")
    sref = [r["exact_size"]["delta/54"][c] for c in r["bands"]["acc_ge_0.05"]]
    ref = (float(np.mean(sref)) / (DELTA / 54)) if sref else float("nan")
    fw = " ".join(f"{dn}:{r['designs'][dn]['M2']['fs_d54']['fwer_reps'] / r['K']:.4f}" for dn in DESIGNS)
    return (f"  seed {r['seed']:2d} done ({i}/{n}, {el:.0f}s; setup {r['timing']['setup_sec']:.0f}s, total "
            f"{r['timing']['total_sec']:.0f}s) | M1 delta/54 acc>=0.05 freq/t: {', '.join(parts)} (ref/t {ref:.3f}) | "
            f"FWER fs_d54 {fw}")


def build_parser():
    ap = argparse.ArgumentParser(description="S35b: validity of the binomial p-value under four calibration designs")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="where the dumps (instances/) are read")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the JSON and the log are written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (at most 4)")
    ap.add_argument("--label", default=None, help="letters and digits, appended to the output names")
    ap.add_argument("--seeds", default=None, help="comma-separated subset of the plan seeds (needs --label; partial run)")
    ap.add_argument("--reps", type=int, default=K_PLAN, help="replications K per design and seed (other than 10000 needs "
                                                              "--label; partial run)")
    ap.add_argument("--min-free-gb", type=float, default=1.0, help="refuse to start with less free memory than this")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    tag = a.tag
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    K = int(a.reps)
    if K < 2:
        raise SystemExit("REFUSED: --reps must be at least 2")
    if K != K_PLAN and a.label is None:
        raise SystemExit(f"REFUSED: --reps other than {K_PLAN} is a partial run and needs --label")
    plan_seeds = list(TAG_SEEDS[tag])
    if a.seeds is not None:
        if a.label is None:
            raise SystemExit("REFUSED: --seeds is a partial run and needs --label")
        try:
            seeds = sorted({int(x) for x in a.seeds.split(",") if x.strip() != ""})
        except ValueError:
            raise SystemExit(f"REFUSED: --seeds {a.seeds!r} is not a comma-separated list of integers")
        if not seeds or any(s not in plan_seeds for s in seeds):
            raise SystemExit(f"REFUSED: --seeds {seeds} must be a non-empty subset of the plan seeds {plan_seeds}")
    else:
        seeds = plan_seeds
    partial = bool(a.seeds is not None or K != K_PLAN)
    rd, od = Path(a.results_dir), Path(a.out_dir)
    stem = tag + (f"_{a.label}" if a.label else "")
    out_path = od / f"cc_s35_design_validity_{stem}.json"
    log_path = od / f"log_s35_design_validity_{stem}.txt"
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    if log_path.exists():
        raise SystemExit(f"REFUSED: log {log_path} already exists")
    plan_sha = check_plan()
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    script_sha = S17.sha256_file(Path(__file__))
    dumps = S17.seed_files(rd / "instances", tag)
    missing = [s for s in seeds if s not in dumps]
    if missing:
        raise SystemExit(f"REFUSED: dumps missing for seeds {missing} of tag {tag} in {rd / 'instances'}")
    mem0 = S21.free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")
    od.mkdir(parents=True, exist_ok=True)
    try:
        logf = open(log_path, "x", encoding="utf-8")
    except FileExistsError:
        raise SystemExit(f"REFUSED: log {log_path} already exists")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    cmd = [Path(sys.executable).name] + (list(argv) if argv is not None else sys.argv[1:])
    try:
        t0 = time.time()
        t_start = _dt.datetime.now().isoformat(timespec="seconds")
        log(f"S35b [{tag}] g={TAG_INDEX[tag]} seeds {seeds} K={K} J={J} | workers={a.workers} threads={thread_env()} | free "
            f"memory {mem0} GB | plan SHA-256 matches | frozen files match | {'PARTIAL run' if partial else 'full run'} | "
            f"start {t_start}")
        log(f"  command: {' '.join(cmd)}")
        tasks = [{"seed": s, "dump": str(dumps[s]), "g": TAG_INDEX[tag], "K": K} for s in seeds]
        res = run_seed_tasks(tasks, a.workers, log, _progress_line)
        rows = [res[s] for s in seeds]
        summary = summarise(rows, K)
        stop = stop_rule(summary["M1"]["iid"])
        summary["status"] = "complete" if stop["pass"] else "stopped by the iid stop rule"
        summary["partial"] = partial
        summary["readings"] = readings(summary)
        summary["readings"]["valid"] = bool(stop["pass"])
        summary["readings"]["note"] = ("partial run: readings are descriptive only" if partial else
                                       ("full run" if stop["pass"] else
                                        "the iid stop rule failed: readings are reported but not to be used"))
        fz1 = S17.frozen_state()
        if not all(v_["match"] for v_ in fz1.values()):
            raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                             + ", ".join(k for k, v_ in fz1.items() if not v_["match"]))
        if S17.sha256_file(Path(__file__)) != script_sha or S17.sha256_file(ROOT / PLAN_REL) != PLAN_SHA256:
            raise SystemExit("ABORT (no output written): the script or the plan changed during the run")
        regression = {
            "ladder_unit_shots_equal_config_decisions": {
                "compared": "A1.ladder_decide on A1.ladder_sim(p_units, default_rng(35100 + seed)) for chains 15, 16, 17: "
                            "acceptance equals acc[15 + j, h] and mean shots equal cost[15 + j, h] (exact)",
                "n_seeds": len(rows), "n_configurations": N_LADDER * len(rows), "pass": True},
            "exact_size": {"k_star": "binom.cdf(k*) <= t < binom.cdf(k* + 1) checked for every (configuration, m) term",
                           "dropped_weight_max": max(r["exact_size_dropped_weight_max"] for r in rows),
                           "n_terms": int(sum(r["exact_size_n_terms"] for r in rows)), "pass": True},
            "m3_critical_sums": {"checked": "S32.cost_pvalue <= t iff sum u <= su* at su* - 3 ... su* + 3", "pass": True},
            "internal": {"per_replication_counts_sum_to_configuration_counts": True,
                         "no_rejection_outside_the_evaluation_set": True},
            "iid_stop_rule": stop,
            "frozen_files_sha256": {"before": fz0, "after": fz1, "all_equal_D21_before_and_after": True}}
        mh = S17.module_hashes()
        mh["sha256"][Path(__file__).name] = script_sha
        config = {
            "tag": tag, "g": TAG_INDEX[tag], "dataset": DATASET.get(tag), "plan": PLAN, "seeds": seeds,
            "plan_seeds": plan_seeds, "K": K, "K_plan": K_PLAN, "partial": partial, "J": J,
            "units": "pool = calibration rows then test rows (stored order); units = numpy.tile(pool, J): unit u = j * N_p + i "
                     "is record j of pool row i; A1.config_decisions(p_units, y_units, 35100, seed)",
            "population": "a_c = accepted units / N_u; R(c) = accepted-and-wrong / accepted units (0 when none accepted)",
            "designs": {"iid": {"d": 0, "draws": "u = G.integers(0, N_u, size=n_cal)"},
                        "srs": {"d": 1, "draws": "rows = G.choice(N_p, size=n_cal, replace=False); rec = G.integers(0, J, "
                                                  "size=n_cal); u = rec * N_p + rows"},
                        "strat": {"d": 2, "draws": "rows = concat(G.choice(P_0, n_0, replace=False), G.choice(P_1, n_1, "
                                                    "replace=False)); rec = G.integers(0, J, size=n_cal); u = rec * N_p + rows"},
                        "strat_wr": {"d": 3, "draws": "rows = concat(P_0[G.integers(0, |P_0|, n_0)], P_1[G.integers(0, |P_1|, "
                                                       "n_1)]); rec = G.integers(0, J, size=n_cal); u = rec * N_p + rows"}},
            "design_rng": "numpy.random.default_rng([35200, g, d, seed]), one generator per (design, seed) consumed over the K "
                          "replications in order; P_y = pool rows of class y ascending, n_y = stored calibration class counts",
            "counting": "column sums of the gathered rows (indices sorted) of uint8 views of bool [N_u, 360] (exact)",
            "M1": {"levels": dict(M1_LEVELS), "p_value": "binom.cdf(k, m, R(c)), 1 when m = 0; rejected when <= t",
                   "evaluated": "m_pop > 0 and 0 < R(c) < 1", "bands": {"acc_lt_0.05": "a_c < 0.05", "acc_ge_0.05": "a_c >= 0.05"},
                   "reference": "s_c(t) = sum_m Bin(m; n_cal, a_c) binom.cdf(k*(m); m, R(c)); terms with Bin(m; n_cal, a_c) "
                                f"< {EXACT_W_MIN} dropped (dropped weight recorded)",
                   "se": "max(sqrt(sum_seeds Var_r / K), sqrt(sum s_c(1 - s_c) / K)) / n_configurations; Var_r with "
                         "denominator K - 1 of the per-replication number of rejected configurations of the cell",
                   "per_configuration_levels": list(PER_CONFIG_LEVELS), "per_chain_levels": list(PER_CHAIN_LEVELS),
                   "normal_approximation": "Phi(z_t / sqrt(v_c)), v_c = 1 - sum_y pi_y mu_y^2 / (a_c R (1 - R)), "
                                           "mu_y = a_y (r_y - R), pi_y = pool class share"},
            "M2": {"alpha": "A1.alpha_from_dev", "p_value": "A1.binom_pvalues(k, m, alpha)",
                   "procedures": {n: {"certify": f"S8.certify(p, '{n}', A1.primary_order(A1.LAMBDA_GRID), None)",
                                      "level": S8.level_of(n), "nominal": NOMINAL[n]} for n in PROCS},
                   "family_wise_error": "some certified configuration with R(c) > alpha",
                   "positive_control": "A1.single_config_reject(p, delta) (A1 V2b NC1_no_correction); flagged when "
                                       "A1._cp_lower(x, K, 0.05) > delta",
                   "q2_bound": "A1._cp_lower(x, K, 0.05/720)"},
            "M3": {"levels": dict(M3_LEVELS), "evaluated": "ladder configurations with 64 < B_c < 1024",
                   "p_value": "S32.cost_pvalue(sum u, n_cal, B_c) (Hoeffding-Bentkus, Z = (N - 64)/960)",
                   "shortcut": "rejection iff sum u <= su*, su* = largest sum u with S32.cost_pvalue <= t (binary search)",
                   "se": "as M1 with the reference t"},
            "readings": {"Q1": "plan section 4", "Q2": "plan section 4", "Q4": "plan section 4"},
            "chunk": CHUNK}
        out = {"config": config,
               "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}", "script_sha256": script_sha,
                              "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
                              "command_line": cmd, "process_argv": [Path(sys.executable).name] + list(sys.argv),
                              "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                              "platform": platform.platform(), "thread_env": thread_env(), "workers": a.workers,
                              "free_memory_gb_at_start": mem0, "plan": PLAN_REL, "plan_sha256": plan_sha,
                              "plan_sha256_embedded": PLAN_SHA256, "frozen_state": fz0, "modules": mh,
                              "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                              "elapsed_sec": round(time.time() - t0, 1)},
               "regression": regression, "summary": summary, "per_seed": rows}
        counter = [0]
        out = clean(out, counter)
        out["provenance"]["non_finite_values_converted_to_null"] = counter[0]
        S21.write_exclusive(out_path, out)
        for dn in DESIGNS:
            cells = summary["M1"][dn]
            txt = " | ".join(
                f"{lk} {cells[lk]['acc_ge_0.05']['frequency_over_t']:.3f}/{cells[lk]['acc_ge_0.05']['reference_over_t']:.3f}"
                if cells[lk]["acc_ge_0.05"]["status"] == "computed" else f"{lk} none" for lk, _t in M1_LEVELS)
            log(f"  M1 {dn:<8} acc>=0.05 freq/t / ref/t: {txt}")
        for dn in DESIGNS:
            m2 = summary["M2"][dn]
            log(f"  M2 {dn:<8} FWER mean " + " ".join(f"{n} {m2[n]['mean_fwer_frequency']:.4f}" for n in PROCS)
                + f" | positive control flagged {m2[PC]['n_seeds_flagged']}/{len(rows)}")
            m3 = summary["M3"][dn]
            log(f"  M3 {dn:<8} freq/t " + " ".join(f"{lk} {m3[lk]['frequency_over_t']:.3f}" if m3[lk]["status"] == "computed"
                                                   else f"{lk} none" for lk, _t in M3_LEVELS))
        rd_ = summary["readings"]
        log(f"  iid stop rule: {stop['outcome']} | Q1 {rd_['Q1']['holds']} | Q2 {rd_['Q2']['holds']} (power not confirmed: "
            f"{rd_['Q2']['designs_power_not_confirmed']}) | Q4 {rd_['Q4']['holds']}")
        log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s){' [PARTIAL]' if partial else ''}")
        return 0 if stop["pass"] else 2
    except SystemExit as e:
        log(f"ABORT: {e}")
        raise
    finally:
        logf.close()


if __name__ == "__main__":
    sys.exit(main())
