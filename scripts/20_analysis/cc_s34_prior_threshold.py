# -*- coding: utf-8 -*-
"""S34 - decision threshold at the class prior and class-wise targets, certified on the joint grid.

Plan:  docs/03_protocols/06_audit_response_plan_v16.md section 3 (final; its SHA-256 is checked at the start and the end of every
       run and the run is refused when it differs)
Audit: docs/05_review/33_fable_audit_plan_v16.md (required changes R8 to R12, implementer traps 1 to 7 and 26 to 32, section 7.3)

Definitions (plan section 3, fixed before the run and not changed after the results):
  tau = share of class 1 among the dev inputs of the seed (a function of the dev split only; the run stops when tau is not in
  (0, 1)). Decision yhat_tau(x) = 1{p_1(x) >= tau}. tau-margin Delta_tau(q) = (q - tau) / (1 - tau) for q >= tau and
  (tau - q) / tau for q < tau, implemented as np.where(q >= tau, (q - tau) / (1 - tau), (tau - q) / tau). Image of a
  Clopper-Pearson interval [l, u]: a = Delta_tau(l), b = Delta_tau(u); lower end 0 when l <= tau <= u (inclusive on both sides),
  otherwise min(a, b); upper end max(a, b) (the tau generalisation of cc_risk_control.margin_interval).
  Policies: a fixed budget M accepts when the lower end > lambda and predicts 1{k/M >= tau}; the ladder accepts at stage s when
  the lower end > lambda (prediction 1{k/M >= tau} with that stage's k and M), defers when the upper end < lambda, otherwise goes
  on; CP level delta_shot for a fixed budget and delta_shot / 5 per ladder stage. Grid, chains, lambda grid and shot streams are
  those of the main procedure (A1.cp_bounds, A1.STAGES, A1.fixed_sim, A1.ladder_sim; calibration default_rng(1000 + seed) fresh
  per policy, test default_rng(2000 + seed) fresh per deployed configuration).
  Class-wise risk R_y(c) = Pr(Yhat != Y | A = 1, Y = y) by the true label. Target alpha_y = 0.8 x (share of the dev inputs of
  class y with yhat_tau != y); a seed with alpha_y = 0 has no deployment. p-value P_c = max_y A1.binom_pvalues(k_y, m_y, alpha_y)
  (intersection-union test); NaN when some class has no accepted input (never rejected, ends its chain).
  Certification: A1.fixed_sequence_reject(P, A1.primary_order(A1.LAMBDA_GRID), delta / 54) (primary) and delta / 18 (nominal);
  table-only rows: A1.single_config_reject(P, delta / 1080) and delta / 360. Deployment (deploy_tau): A1.select_and_deploy's
  enumeration order, first maximum of the calibration coverage over all inputs, calibration mean shots <= B + 1e-9, a fresh
  default_rng(2000 + seed) per configuration, test decisions at tau.
  Comparison at the threshold 1/2: the stored fs_d54 deployment (cc_s8_fs_levels_<tag>.json) redrawn with default_rng(2000 + seed)
  on A1's code path (prediction 1{k/M >= 1/2}); its test coverage, risk and mean shots must equal the stored values exactly.
  The stored S14 pooled counts (delta / 18, three main tags) are a reference column.

Regression (any difference stops the run without output; plan section 3):
  (1) at tau = 1/2 the acceptance, error and cost arrays of config_decisions_tau equal A1.config_decisions on the calibration
      split of every seed, exactly;
  (2) sb_ts, sb_ts_cf, mg_ts: tau = 1/2, targets S27.dev_class_targets (argmax), delta / 54 reproduce the stored
      cc_s27_classwise_certificate_<tag>.json per_seed[] (alpha_class, n_certified_class, chain_prefix_len_class and at
      B in {256, 1024} deployed, policy, lambda, dshot, cal_cov, cal_cost, test_cov, test_risk, test_cost, class[y].n_accepted,
      class[y].n_errors_accepted; reals within 1e-12, the rest exactly);
  (2b) every tag: tau = 1/2, overall counts and the overall target (one class) give n_certified, chain_prefix_len and the nine
      A1.select_and_deploy keys at the five budgets of the stored fs_d54 exactly;
  (3) class counts sum to the overall counts (calibration, every configuration, at tau and at 1/2; test, every deployment);
  (4) the prediction of every accepted input matches the side of its interval (l > tau -> 1, u < tau -> 0), calibration and test;
  (5) q12_ts, sb_ts, mg_ts: tau = 1/2, overall target, delta / 18, the B = 256 and 1024 deployments redrawn give pooled class
      counts equal to the stored cc_s14_classwise_<tag>.json summary.by_budget[B].class[y].pooled_accepted and
      pooled_errors_accepted.

Usage:  python scripts/20_analysis/cc_s34_prior_threshold.py --tag q12_ts [--workers 2] [--checks-only] [--label X]
Tag registration lives in TAG_SEEDS and DATASET so that a thin runner (run_s34.py) adds the third dataset before main().
Outputs are created exclusively and never overwritten. CPU only (numpy / scipy), one BLAS thread per process.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402  (compare_by_budget, exact)
import cc_s14_classwise as S14  # noqa: E402  (test_decisions, overall, classwise)
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, seed_files, sha256_file, run_tasks, summ, TOL)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (write_exclusive, free_memory_gb)
import cc_s27_classwise_certificate as S27  # noqa: E402  (dev_class_targets, class_certify)
from cc_s6_early_deferral import describe  # noqa: E402  (frozen)

PLAN = "docs/03_protocols/06_audit_response_plan_v16.md section 3 (S34)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v16.md"
PLAN_SHA256 = "c6e6656e95525ad95985266d388503c49fad023b8c30d2413d089e533ca21616"
AUDIT_REL = "docs/05_review/33_fable_audit_plan_v16.md"
AUDIT_SHA256 = "88824fe0b42ad6c15729e60c1cc7e5935007060395a13849a61c9523f8b73b48"

# ---- tag registration (a thin runner may add entries; nothing else needs to change) -----------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb"}
MAIN_TAGS = ("q12_ts", "sb_ts", "mg_ts")              # main seeds 0..19 of credit card, Spambase, MAGIC (plan section 5)
S27_TAGS = ("sb_ts", "sb_ts_cf", "mg_ts")             # regression (2): tags with a stored S27 file
S14_TAGS = ("q12_ts", "sb_ts", "mg_ts")               # regression (5) and the reference column: tags with a stored S14 file

# ---- fixed definitions (plan section 3) -------------------------------------------------------------------------------
CLASSES = (0, 1)
HALF = 0.5
BUDGETS = list(A1.BUDGETS)
S27_BUDGETS = (256, 1024)
S14_BUDGETS = (256, 1024)
SECTION5_BUDGETS = (256, 1024)
BODY_RULE_MIN = 18                                     # plan section 5 (main seeds deployed at B = 256); reported, not judged
# name -> (kind, divisor of delta, role); levels are made as the stored S8 makes them: DELTA_FWER / divisor (trap 5)
LEVELS = {"fs_d54": ("fs", 54, "primary: lambda-descending fixed sequence, delta/54 per chain"),
          "fs_d18": ("fs", 18, "nominal level: lambda-descending fixed sequence, delta/18 per chain"),
          "bonf_d1080": ("bonf", 1080, "table only: Bonferroni delta/1080 on the same intersection-union p-values"),
          "bonf_d360": ("bonf", 360, "table only: Bonferroni delta/360 on the same intersection-union p-values")}
PRIMARY = "fs_d54"
A1_KEYS = ("policy", "lambda", "dshot", "cal_cov", "cal_cost", "test_cov", "test_risk", "test_cost", "held")
S27_REAL_KEYS = ("lambda", "dshot", "cal_cov", "cal_cost", "test_cov", "test_risk", "test_cost")
TOL = S17.TOL
KEY = "-"
assert A1.N_CHAINS == 18 and A1.N_LAM == 20 and len(A1.POLICIES) == 6 and A1.STAGES[-1] == A1.MMAX


def level_of(name: str) -> float:
    return A1.DELTA_FWER / LEVELS[name][1]


LEVEL_54 = level_of("fs_d54")
LEVEL_18 = level_of("fs_d18")


# ------------------------------------------------------------------------------------- the tau definitions
def dev_prior(y_dev) -> float:
    """tau = share of class 1 among the dev inputs; the run stops when tau is not in (0, 1)."""
    yd = np.asarray(y_dev).astype(int)
    tau = float((yd == 1).mean())
    if not 0.0 < tau < 1.0:
        raise SystemExit(f"STOP: tau = {tau!r} is not in (0, 1)")
    return tau


def tau_margin(q, tau: float) -> np.ndarray:
    """Delta_tau(q): (q - tau) / (1 - tau) for q >= tau, (tau - q) / tau for q < tau (|2q - 1| at tau = 1/2, bit for bit)."""
    q = np.asarray(q, dtype=float)
    return np.where(q >= tau, (q - tau) / (1 - tau), (tau - q) / tau)


def margin_interval_tau(lo, hi, tau: float):
    """Image of [lo, hi] under Delta_tau: lower end 0 when lo <= tau <= hi (inclusive), else min of the two ends; upper end the
    max of the two ends (cc_risk_control.margin_interval at tau = 1/2)."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    a, b = tau_margin(lo, tau), tau_margin(hi, tau)
    straddles = (lo <= tau) & (hi >= tau)
    under = np.where(straddles, 0.0, np.minimum(a, b))
    over = np.maximum(a, b)
    return under, over


def _check_side(acc, pred, lo, hi, tau: float, where: str) -> None:
    """Regression (4): an accepted input predicts 1 iff its interval lies above tau (lo > tau) and 0 iff below (hi < tau)."""
    if not np.any(acc):
        return
    pa, la, ha = np.asarray(pred)[acc], np.asarray(lo)[acc], np.asarray(hi)[acc]
    ok = np.where(pa == 1, la > tau, ha < tau)
    if not ok.all():
        raise SystemExit(f"CHECK (4) FAILED ({where}, tau={tau!r}): {int((~ok).sum())} accepted inputs predict a class on the "
                         f"other side of their interval")


def fixed_decide_tau(k, M, lam, dshot, tau, cp=None, check_side=False):
    """A1.fixed_decide with the tau-margin and the prediction 1{k/M >= tau}. `cp` = A1.cp_bounds(k, M, dshot) when given (the
    bounds do not depend on lambda or tau)."""
    lo, hi = A1.cp_bounds(k, M, dshot) if cp is None else cp
    und, _ = margin_interval_tau(lo, hi, tau)
    acc = und > lam
    pred = (k / M >= tau).astype(np.int8)
    if check_side:
        _check_side(acc, pred, lo, hi, tau, f"fixed M={M}, lambda={float(lam)}, dshot={dshot}")
    return acc, pred


def ladder_decide_tau(traj, lam, dshot, tau, cp=None, check_side=False):
    """A1.ladder_decide with the tau-margin and the prediction 1{k/M >= tau} at the accepting stage. `cp[s]` =
    A1.cp_bounds(traj[s], STAGES[s], dshot / 5) when given."""
    n = len(traj[0])
    acc = np.zeros(n, bool)
    pred = np.zeros(n, np.int8)
    shots = np.full(n, float(A1.MMAX))
    done = np.zeros(n, bool)
    eta = dshot / len(A1.STAGES)
    for s, (M, k) in enumerate(zip(A1.STAGES, traj)):
        lo, hi = A1.cp_bounds(k, M, eta) if cp is None else cp[s]
        und, ove = margin_interval_tau(lo, hi, tau)
        a = (~done) & (und > lam)
        d = (~done) & (ove < lam)
        if check_side:
            _check_side(a, (k / M >= tau).astype(np.int8), lo, hi, tau, f"ladder stage {M}, lambda={float(lam)}, dshot={dshot}")
        for mask, v in ((a, True), (d, False)):
            if mask.any():
                acc[mask] = v
                if v:
                    pred[mask] = (k[mask] / M >= tau).astype(np.int8)
                shots[mask] = M
                done[mask] = True
    acc[~done] = False
    return acc, pred, shots


def config_decisions_tau(p_exact, y, seed_base, seed, tau, check_side=True):
    """A1.config_decisions at the threshold tau: acceptance, error, cost and prediction for the 360 configurations in the
    chain layout [18, 20, n] (chain = policy index x 3 + delta_shot index, hypothesis = lambda index ascending). Shots: a fresh
    default_rng(seed_base + seed) per policy, as A1. The CP bounds are computed once per (policy, delta_shot[, stage]) and reused
    over lambda (they do not depend on lambda or tau)."""
    y = np.asarray(y).astype(int)
    n = len(y)
    acc = np.zeros((A1.N_CHAINS, A1.N_LAM, n), dtype=bool)
    err = np.zeros((A1.N_CHAINS, A1.N_LAM, n), dtype=bool)
    pred = np.zeros((A1.N_CHAINS, A1.N_LAM, n), dtype=np.int8)
    cost = np.zeros((A1.N_CHAINS, A1.N_LAM))
    for pi, M in enumerate(A1.FIXED_MS):
        rng = np.random.default_rng(seed_base + seed)
        k = A1.fixed_sim(p_exact, M, rng)
        for j, dsh in enumerate(A1.DSHOT_GRID):
            c = pi * A1.N_DSH + j
            cp = A1.cp_bounds(k, M, dsh)
            for h, lam in enumerate(A1.LAMBDA_GRID):
                a, pr = fixed_decide_tau(k, M, lam, dsh, tau, cp=cp, check_side=check_side)
                acc[c, h] = a
                pred[c, h] = pr
                err[c, h] = a & (pr != y)
                cost[c, h] = float(M)
    rng = np.random.default_rng(seed_base + seed)
    traj = A1.ladder_sim(p_exact, rng)
    pi = len(A1.FIXED_MS)
    for j, dsh in enumerate(A1.DSHOT_GRID):
        c = pi * A1.N_DSH + j
        cps = [A1.cp_bounds(k, M, dsh / len(A1.STAGES)) for M, k in zip(A1.STAGES, traj)]
        for h, lam in enumerate(A1.LAMBDA_GRID):
            a, pr, sh = ladder_decide_tau(traj, lam, dsh, tau, cp=cps, check_side=check_side)
            acc[c, h] = a
            pred[c, h] = pr
            err[c, h] = a & (pr != y)
            cost[c, h] = float(sh.mean())
    return acc, err, cost, pred


def class_counts(acc, err, y):
    """(m [18, 20], k [18, 20], m_y [2, 18, 20], k_y [2, 18, 20]); regression (3): the class counts sum to the overall ones."""
    y = np.asarray(y).astype(int)
    m, k = acc.sum(-1), err.sum(-1)
    m_y = np.stack([acc[..., y == c].sum(-1) for c in CLASSES])
    k_y = np.stack([err[..., y == c].sum(-1) for c in CLASSES])
    if not (np.array_equal(m_y.sum(0), m) and np.array_equal(k_y.sum(0), k)):
        raise SystemExit("CHECK (3) FAILED: class counts do not sum to the overall counts")
    return m, k, m_y, k_y


def class_targets_tau(p_dev, y_dev, tau, scale: float = A1.ALPHA_SCALE) -> list:
    """alpha_y = scale x share of the dev inputs of true class y with 1{p_1 >= tau} != y (None when the class has no dev input)."""
    pred = (np.asarray(p_dev)[:, 1] >= tau).astype(int)
    yd = np.asarray(y_dev).astype(int)
    out = []
    for c in CLASSES:
        sel = yd == c
        out.append(float(scale * (pred[sel] != c).mean()) if sel.any() else None)
    return out


def full_coverage_class_errors(p, y, thr) -> dict:
    """Class-wise error rate of 1{p_1 >= thr} over all inputs of a split (exact probabilities, no shots)."""
    pred = (np.asarray(p)[:, 1] >= thr).astype(int)
    yy = np.asarray(y).astype(int)
    return {str(c): (float((pred[yy == c] != c).mean()) if (yy == c).any() else None) for c in CLASSES}


def iu_pvalues(m_y, k_y, alphas):
    """Intersection-union p-value. m_y, k_y: [K, C, H] accepted and error counts per class; alphas: K targets.

    Returns (p [C, H], P [K, C, H]) with P[i] = A1.binom_pvalues(k_y[i], m_y[i], alpha_i) and p = max_i P[i]; p is NaN where some
    class has no accepted input, and everywhere when a target is 0 or missing (the definition of S27.class_certify)."""
    m_y, k_y = np.asarray(m_y), np.asarray(k_y)
    K = m_y.shape[0]
    use = [0.0 if a is None else a for a in alphas]
    P = np.stack([A1.binom_pvalues(k_y[i], m_y[i], use[i]) for i in range(K)])
    p = P.max(axis=0)
    p = np.where((m_y == 0).any(axis=0), np.nan, p)
    if any(a is None or a == 0 for a in alphas):
        p = np.full(p.shape, np.nan)
    return p, P


def certify(p, name: str, order):
    """Rejection mask [18, 20] of level `name` on the intersection-union p-values (NaN never rejects)."""
    kind = LEVELS[name][0]
    if kind == "bonf":
        return A1.single_config_reject(p, level_of(name))
    return A1.fixed_sequence_reject(p, order, level_of(name))


def chain_prefix(cert) -> dict:
    return {A1.CHAIN_LABELS[c]: int(cert[c].sum()) for c in range(A1.N_CHAINS)}


def first_node_report(cert, p, P, m_y, alphas, order) -> dict:
    """Chains stopped at their first node (lambda = 0.60) and the class that gave the maximum there. A node whose p-value is NaN
    reports the class(es) without an accepted input (or with a zero target); equal class p-values report both classes."""
    chains = []
    zero_t = [str(y) for y, a in zip(CLASSES, alphas) if a is None or a == 0]
    for c in range(A1.N_CHAINS):
        h0 = int(order[c, 0])
        if cert[c, h0]:
            continue
        no_acc = [str(y) for i, y in enumerate(CLASSES) if int(m_y[i, c, h0]) == 0]
        pc = {str(y): (None if (int(m_y[i, c, h0]) == 0 or str(y) in zero_t) else float(P[i, c, h0]))
              for i, y in enumerate(CLASSES)}
        if zero_t:
            reason, mx = "zero_target", zero_t
        elif no_acc:
            reason, mx = "no_accepted_input", no_acc
        else:
            top = max(pc.values())
            reason, mx = "max_p", [y for y, v in pc.items() if v == top]
        pv = float(p[c, h0])
        chains.append({"chain": A1.CHAIN_LABELS[c], "lambda": float(A1.LAMBDA_GRID[h0]),
                       "p": None if math.isnan(pv) else pv, "p_class": pc,
                       "m_class": {str(y): int(m_y[i, c, h0]) for i, y in enumerate(CLASSES)},
                       "reason": reason, "max_class": mx})
    counts = {}
    for x in chains:
        key = f"{x['reason']}:{'+'.join(x['max_class'])}"
        counts[key] = counts.get(key, 0) + 1
    return {"n_chains_stopped_at_first_node": len(chains), "by_reason_and_class": counts, "chains": chains}


# ------------------------------------------------------------------------------------- deployment
def test_decisions_tau(p_test, pol: str, lam: float, dsh: float, seed: int, tau: float):
    """Test decisions of one configuration at tau from a fresh default_rng(2000 + seed) (A1.select_and_deploy's draw)."""
    rt = np.random.default_rng(A1.SEED_TEST + seed)
    if pol == "ladder":
        acc, pred, sh = ladder_decide_tau(A1.ladder_sim(p_test, rt), lam, dsh, tau, check_side=True)
        return acc, pred, float(sh.mean())
    M = int(pol[1:])
    kt = A1.fixed_sim(p_test, M, rt)
    acc, pred = fixed_decide_tau(kt, M, lam, dsh, tau, check_side=True)
    return acc, pred, float(M)


def deploy_tau(cert, m_cal, n_cal, cal_cost, p_test, y_test, seed, alpha, tau, alpha_class=None, cache=None):
    """A1.select_and_deploy with test decisions at tau: per budget B the certified configuration with the largest calibration
    coverage (all inputs) among those with calibration mean shots <= B + 1e-9, first maximum in A1's enumeration order (M64..M1024,
    ladder; delta_shot; lambda ascending); test shots from a fresh default_rng(2000 + seed) per configuration.

    Each record has A1's nine keys (held = overall test risk <= alpha, False when undefined), "test_risk_above_alpha", and
    "class" (S14.classwise per true class; with alpha_class also the target, held = defined and <= target) and
    "both_classes_held". Returns (certified list, by_budget)."""
    yt = np.asarray(y_test).astype(int)
    cache = {} if cache is None else cache
    certified = []
    for c in range(A1.N_CHAINS):
        for h in range(A1.N_LAM):
            if cert[c, h]:
                pol, lam, dsh = A1._cfg(c, h)
                certified.append((pol, lam, dsh, int(m_cal[c, h]) / n_cal, float(cal_cost[c, h])))
    by_budget = {}
    for B in BUDGETS:
        cands = [c for c in certified if c[4] <= B + 1e-9]
        if not cands:
            by_budget[str(B)] = None
            continue
        pol, lam, dsh, ccov, ccost = max(cands, key=lambda c: c[3])
        key = (float(tau), pol, lam, dsh)
        if key not in cache:
            cache[key] = test_decisions_tau(p_test, pol, lam, dsh, seed, tau)
        acc, pred, tcost = cache[key]
        tcov = float(acc.mean())
        trisk = float((pred[acc] != yt[acc]).mean()) if acc.any() else float("nan")
        rec = {"policy": pol, "lambda": lam, "dshot": dsh, "cal_cov": ccov, "cal_cost": ccost, "test_cov": tcov,
               "test_risk": A1._nn(trisk), "test_cost": tcost, "held": bool(trisk <= alpha)}
        cw = S14.classwise(acc, pred, yt)
        if sum(cw[str(y)]["n_accepted"] for y in CLASSES) != int(acc.sum()) or \
                sum(cw[str(y)]["n_errors_accepted"] for y in CLASSES) != int((acc & (pred != yt)).sum()):
            raise SystemExit(f"CHECK (3) FAILED seed {seed} B={B}: test class counts do not sum to the overall counts")
        if alpha_class is not None:
            for i, y in enumerate(CLASSES):
                e, tgt = cw[str(y)]["error_rate_accepted"], alpha_class[i]
                cw[str(y)]["target"] = tgt
                cw[str(y)]["held"] = bool(e is not None and tgt is not None and e <= tgt)
            rec["both_classes_held"] = bool(all(cw[str(y)]["held"] for y in CLASSES))
            rec["class_risk_undefined"] = [str(y) for y in CLASSES if cw[str(y)]["error_rate_accepted"] is None]
        rec["class"] = cw
        rec["test_risk_above_alpha"] = bool(rec["test_risk"] is not None and rec["test_risk"] > alpha)
        by_budget[str(B)] = rec
    return certified, by_budget


def nine_keys(by_budget: dict) -> dict:
    return {B: (None if x is None else {k: x[k] for k in A1_KEYS}) for B, x in by_budget.items()}


# ------------------------------------------------------------------------------------- regression helpers
def _close(a, b, path: str, bad: list, tol: float = TOL) -> float:
    if a is None or b is None:
        if not (a is None and b is None):
            bad.append(f"{path}: {a!r} vs stored {b!r}")
        return 0.0
    dif = abs(float(a) - float(b))
    if not dif <= tol:
        bad.append(f"{path}: {a!r} vs stored {b!r}")
    return dif


def compare_s27(seed: int, alpha_arg: list, n_cert: int, prefix: dict, by: dict, st: dict):
    """Regression (2): the argmax-target class-wise path at tau = 1/2 and delta/54 against one stored S27 per_seed[] row."""
    bad, mx = [], 0.0
    for i, y in enumerate(CLASSES):
        mx = max(mx, _close(alpha_arg[i], st["alpha_class"][str(y)], f"seed {seed} alpha_class[{y}]", bad))
    if n_cert != st["n_certified_class"]:
        bad.append(f"seed {seed} n_certified_class {n_cert} vs stored {st['n_certified_class']}")
    if prefix != st["chain_prefix_len_class"]:
        bad.append(f"seed {seed} chain_prefix_len_class differs from the stored one")
    for B in S27_BUDGETS:
        x, s = by.get(str(B)), st["by_budget"][str(B)]
        if bool(x is not None) != bool(s["deployed"]):
            bad.append(f"seed {seed} B={B} deployed {x is not None} vs stored {s['deployed']}")
            continue
        if x is None:
            continue
        if x["policy"] != s["policy"]:
            bad.append(f"seed {seed} B={B} policy {x['policy']} vs stored {s['policy']}")
        for key in S27_REAL_KEYS:
            mx = max(mx, _close(x[key], s[key], f"seed {seed} B={B} {key}", bad))
        for y in CLASSES:
            for key in ("n_accepted", "n_errors_accepted"):
                if x["class"][str(y)][key] != s["class"][str(y)][key]:
                    bad.append(f"seed {seed} B={B} class[{y}].{key} {x['class'][str(y)][key]} vs stored "
                               f"{s['class'][str(y)][key]}")
    return bad, mx


def half_redraw(pt, yt, st: dict, seed: int, alpha: float) -> dict:
    """The stored fs_d54 deployment redrawn on A1's path (S14.test_decisions, prediction 1{k/M >= 1/2}); test coverage, risk and
    mean shots must equal the stored values exactly."""
    acc, pred, cost = S14.test_decisions(pt, st["policy"], st["lambda"], st["dshot"], seed)
    cov, risk = S14.overall(acc, pred, yt)
    for key, ours in (("test_cov", cov), ("test_risk", risk), ("test_cost", cost)):
        if ours != st[key]:
            raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): redrawn stored fs_d54 {key} {ours!r} vs stored "
                             f"{st[key]!r}")
    return {**{k: st[k] for k in A1_KEYS}, "test_risk_above_alpha": bool(risk is not None and risk > alpha),
            "class": S14.classwise(acc, pred, yt)}


# ------------------------------------------------------------------------------------- worker task
def seed_task(t: dict) -> dict:
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    pc, yc = np.asarray(d["p_exact_cal"]), np.asarray(d["y_cal"]).astype(int)
    pt, yt = np.asarray(d["p_exact_test"]), np.asarray(d["y_test"]).astype(int)
    pdev, ydev = np.asarray(d["p_exact_dev"]), np.asarray(d["y_dev"]).astype(int)
    n_cal = len(yc)
    alpha = A1.alpha_from_dev(d)
    st8 = t["stored_s8"]
    s54 = st8["fs_d54"]
    bad = []
    if alpha != st8["alpha"]:
        bad.append(f"alpha {alpha!r} vs stored {st8['alpha']!r}")
    if n_cal != st8["n_cal"]:
        bad.append(f"n_cal {n_cal} vs stored {st8['n_cal']}")
    if float(s54["level"]) != LEVEL_54:
        bad.append(f"stored level {s54['level']} vs delta/54 {LEVEL_54}")
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): " + " | ".join(bad))
    tau = dev_prior(ydev)
    alpha_y = class_targets_tau(pdev, ydev, tau)
    order = A1.primary_order(A1.LAMBDA_GRID)
    cache = {}
    checks = {}

    # ---- (1) tau = 1/2 equals A1.config_decisions exactly
    acc_a, err_a, cost_a = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    acc_h, err_h, cost_h, _pred_h = config_decisions_tau(pc, yc, A1.SEED_CAL, seed, HALF)
    if not (np.array_equal(acc_h, acc_a) and np.array_equal(err_h, err_a) and np.array_equal(cost_h, cost_a)):
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): (1) config_decisions_tau at tau = 1/2 differs from "
                         f"A1.config_decisions")
    del acc_a, err_a, _pred_h
    checks["n_cal_accepted_side_checked_half"] = int(acc_h.sum())
    m_h, k_h, my_h, ky_h = class_counts(acc_h, err_h, yc)
    del acc_h, err_h

    # ---- (2b) overall target (one class) at tau = 1/2, delta/54, equals the stored fs_d54
    p_o, _ = iu_pvalues(m_h[None], k_h[None], [alpha])
    cert_o = A1.fixed_sequence_reject(p_o, order, LEVEL_54)
    certified_o, by_o = deploy_tau(cert_o, m_h, n_cal, cost_h, pt, yt, seed, alpha, HALF, None, cache)
    bad = [f"(2b) {x}" for x in S8.compare_by_budget(nine_keys(by_o), s54["by_budget"])]
    if len(certified_o) != s54["n_certified"]:
        bad.append(f"(2b) n_certified {len(certified_o)} vs stored {s54['n_certified']}")
    if chain_prefix(cert_o) != s54["chain_prefix_len"]:
        bad.append("(2b) chain_prefix_len differs from the stored one")
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): " + " | ".join(bad[:6]))

    # ---- threshold-1/2 comparison values: the stored fs_d54 deployments redrawn on A1's path
    half = {}
    for B in BUDGETS:
        st = s54["by_budget"].get(str(B))
        if st is None:
            half[str(B)] = None
            continue
        half[str(B)] = half_redraw(pt, yt, st, seed, alpha)
        mine = by_o[str(B)]["class"]
        if any(mine[str(y)][kk] != half[str(B)]["class"][str(y)][kk] for y in CLASSES
               for kk in ("n", "n_accepted", "n_errors_accepted")):
            raise SystemExit(f"INTERNAL CHECK FAILED seed {seed} B={B}: class counts of the (2b) deployment differ from the "
                             f"redrawn stored fs_d54")

    # ---- (2) argmax targets at tau = 1/2, delta/54, against the stored S27
    reg2 = None
    if t["stored_s27"] is not None:
        alpha_arg = S27.dev_class_targets(pdev, ydev)
        p_a, _ = iu_pvalues(my_h, ky_h, alpha_arg)
        cert_a = A1.fixed_sequence_reject(p_a, order, LEVEL_54)
        certified_a, by_a = deploy_tau(cert_a, m_h, n_cal, cost_h, pt, yt, seed, alpha, HALF, alpha_arg, cache)
        bad2, mx2 = compare_s27(seed, alpha_arg, len(certified_a), chain_prefix(cert_a), by_a, t["stored_s27"])
        if bad2:
            raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): (2) vs stored S27: " + " | ".join(bad2[:6]))
        reg2 = {"max_abs_diff": mx2, "n_budgets_compared": len(S27_BUDGETS)}

    # ---- (5) overall target at tau = 1/2, delta/18, B = 256 and 1024: class counts for the pooled comparison with S14
    s14_counts = None
    if t["s14"]:
        cert_o18 = A1.fixed_sequence_reject(p_o, order, LEVEL_18)
        _c18, by_o18 = deploy_tau(cert_o18, m_h, n_cal, cost_h, pt, yt, seed, alpha, HALF, None, cache)
        s14_counts = {str(B): (None if by_o18[str(B)] is None else
                               {str(y): [by_o18[str(B)]["class"][str(y)]["n_accepted"],
                                         by_o18[str(B)]["class"][str(y)]["n_errors_accepted"]] for y in CLASSES})
                      for B in S14_BUDGETS}

    # ---- S34 at tau
    acc, err, cost, _pred = config_decisions_tau(pc, yc, A1.SEED_CAL, seed, tau)
    checks["n_cal_accepted_side_checked_tau"] = int(acc.sum())
    m, k, my, ky = class_counts(acc, err, yc)
    del acc, err, _pred
    p, P = iu_pvalues(my, ky, alpha_y)
    _c, p_s27 = S27.class_certify(my, ky, alpha_y, LEVEL_54, order)
    if not np.array_equal(p, p_s27, equal_nan=True):
        raise SystemExit(f"INTERNAL CHECK FAILED seed {seed}: the intersection-union p-values differ from S27.class_certify")
    levels = {}
    for name, (kind, div, role) in LEVELS.items():
        cert = certify(p, name, order)
        certified, by = deploy_tau(cert, m, n_cal, cost, pt, yt, seed, alpha, tau, alpha_y, cache)
        rec = {"level": level_of(name), "kind": kind, "divisor": div, "n_certified": len(certified)}
        if kind == "fs":
            rec["chain_prefix_len"] = chain_prefix(cert)
            rec["first_node"] = first_node_report(cert, p, P, my, alpha_y, order)
        rec["by_budget"] = by
        levels[name] = rec
    checks["n_test_accepted_side_checked"] = int(sum(int(v[0].sum()) for v in cache.values()))
    checks["n_test_configurations_drawn"] = len(cache)
    row = {"seed": seed, "alpha": alpha, "tau": tau, "alpha_class": {str(y): alpha_y[i] for i, y in enumerate(CLASSES)},
           "alpha_zero_class": bool(any(a is None or a == 0 for a in alpha_y)),
           "n_cal": n_cal, "n_test": int(len(yt)), "n_dev": int(len(ydev)),
           "n_cal_class": {str(y): int((yc == y).sum()) for y in CLASSES},
           "n_test_class": {str(y): int((yt == y).sum()) for y in CLASSES},
           "n_dev_class": {str(y): int((ydev == y).sum()) for y in CLASSES},
           "full_coverage_class_error": {split: {"tau": full_coverage_class_errors(pp, yy, tau),
                                                 "half": full_coverage_class_errors(pp, yy, HALF)}
                                         for split, pp, yy in (("dev", pdev, ydev), ("test", pt, yt))},
           "levels": levels, "half_threshold_fs_d54": half, "checks": checks}
    return {"row": row, "s14_counts": s14_counts, "reg2": reg2}


# ------------------------------------------------------------------------------------- statistics
def _mean(v):
    v = [float(x) for x in v]
    return float(np.mean(v)) if v else None


def tsum(values) -> dict:
    """Seed mean with a two-sided 95% t interval (and median, min, max)."""
    x = [float(v) for v in values]
    out = S17.summ(x)
    if x:
        out.update(describe(np.asarray(x, float)))
    return out


def paired_summary(values) -> dict:
    """Same-seed differences: mean and 95% t interval; sd 0 -> no interval (plan section 0 item 8)."""
    x = [float(v) for v in values]
    if not x:
        return {"n": 0, "mean": None, "sd": None, "ci95_t": None, "status": "no seeds"}
    s = S17.summ(x)
    out = {"n": s["n"], "mean": s["mean"], "sd": s["sd"], "ci95_t": s["ci95_t"], "status": "computed",
           "n_positive": int(sum(v > 0 for v in x)), "n_negative": int(sum(v < 0 for v in x)),
           "n_zero": int(sum(v == 0 for v in x))}
    if s["n"] < 2:
        out.update({"ci95_t": None, "status": "n < 2: no interval"})
    elif s["sd"] == 0:
        out.update({"ci95_t": None, "status": ("all seeds: difference 0" if all(v == 0 for v in x)
                                                else f"all seeds: the same difference {x[0]!r}")})
    out["interval_side"] = S21.interval_side(out["ci95_t"]) if out["ci95_t"] is not None else None
    return out


def pooled_block(recs: list) -> dict:
    """Pooled class-wise and overall counts over deployment records (integer sums; rates from the pooled counts)."""
    out = {"n_deployments": len(recs), "class": {}}
    tot_a = tot_e = 0
    for y in CLASSES:
        cl = [x["class"][str(y)] for x in recs]
        n = int(sum(c["n"] for c in cl))
        na = int(sum(c["n_accepted"] for c in cl))
        ne = int(sum(c["n_errors_accepted"] for c in cl))
        tot_a, tot_e = tot_a + na, tot_e + ne
        defined = [c["error_rate_accepted"] for c in cl if c["error_rate_accepted"] is not None]
        blk = {"pooled_n": n, "pooled_accepted": na, "pooled_errors_accepted": ne,
               "pooled_coverage": (na / n) if n else None, "pooled_error_rate_accepted": (ne / na) if na else None,
               "n_deployments_class_has_accepted_input": len(defined),
               "seed_mean_error_rate_accepted": _mean(defined),
               "seed_mean_coverage": _mean([c["coverage"] for c in cl if c["coverage"] is not None])}
        if cl and "held" in cl[0]:
            blk["n_held"] = int(sum(bool(c["held"]) for c in cl))
        out["class"][str(y)] = blk
    out["pooled_overall"] = {"pooled_accepted": tot_a, "pooled_errors_accepted": tot_e,
                             "pooled_selective_risk": (tot_e / tot_a) if tot_a else None}
    out["n_test_risk_above_alpha"] = int(sum(bool(x["test_risk_above_alpha"]) for x in recs))
    out["n_test_risk_undefined"] = int(sum(x["test_risk"] is None for x in recs))
    out["mean_test_risk_defined"] = _mean([x["test_risk"] for x in recs if x["test_risk"] is not None])
    return out


def summarise_cell(rows: list, level: str, B: int) -> dict:
    n = len(rows)
    recs = [r["levels"][level]["by_budget"][str(B)] for r in rows]
    half = [r["half_threshold_fs_d54"][str(B)] for r in rows]
    dep = [i for i, x in enumerate(recs) if x is not None]
    cov_all = [recs[i]["test_cov"] if recs[i] is not None else 0.0 for i in range(n)]
    hcov_all = [half[i]["test_cov"] if half[i] is not None else 0.0 for i in range(n)]
    drecs = [recs[i] for i in dep]
    pol = {}
    for x in recs:
        kk = "none" if x is None else x["policy"]
        pol[kk] = pol.get(kk, 0) + 1
    hdep_all = [x for x in half if x is not None]
    hdep_same = [half[i] for i in dep if half[i] is not None]
    out = {"budget": B, "level": level, "n_seeds": n,
           "n_seeds_with_certified_configuration": int(sum(r["levels"][level]["n_certified"] > 0 for r in rows)),
           "n_seeds_alpha_zero_class": int(sum(r["alpha_zero_class"] for r in rows)),
           "n_deployed": len(dep), "seeds_deployed": [rows[i]["seed"] for i in dep],
           "seeds_undeployed": [rows[i]["seed"] for i in range(n) if recs[i] is None],
           "policy_counts": pol,
           "test_cov_all_seeds_undeployed_as_0": tsum(cov_all),
           "test_cov_deployed_seeds": tsum([cov_all[i] for i in dep]),
           "n_both_class_risks_at_or_below_target": int(sum(x["both_classes_held"] for x in drecs)),
           "n_deployments_with_undefined_class_risk": int(sum(bool(x["class_risk_undefined"]) for x in drecs)),
           "pooled": pooled_block(drecs),
           "alpha_mean_all_seeds": _mean([r["alpha"] for r in rows]),
           "alpha_mean_deployed_seeds": _mean([rows[i]["alpha"] for i in dep]),
           "alpha_class_mean_all_seeds": {str(y): _mean([r["alpha_class"][str(y)] for r in rows
                                                         if r["alpha_class"][str(y)] is not None]) for y in CLASSES},
           "alpha_class_mean_deployed_seeds": {str(y): _mean([rows[i]["alpha_class"][str(y)] for i in dep
                                                              if rows[i]["alpha_class"][str(y)] is not None])
                                               for y in CLASSES},
           "mean_test_cost_deployed": _mean([x["test_cost"] for x in drecs]),
           "mean_cal_cost_deployed": _mean([x["cal_cost"] for x in drecs]),
           "mean_cal_cov_deployed": _mean([x["cal_cov"] for x in drecs]),
           "half_threshold_fs_d54": {
               "source": "stored cc_s8_fs_levels_<tag>.json fs_d54 (delta/54, overall target, threshold 1/2), redrawn with "
                         "default_rng(2000 + seed)",
               "all_seeds": {"n_seeds": n, "n_deployed": len(hdep_all),
                             "test_cov_all_seeds_undeployed_as_0": tsum(hcov_all),
                             "test_cov_deployed_seeds": tsum([x["test_cov"] for x in hdep_all]),
                             "pooled": pooled_block(hdep_all)},
               "same_seeds_as_s34_deployments": {"n_seeds": len(dep), "n_deployed": len(hdep_same),
                                                 "test_cov_deployed_seeds": tsum([x["test_cov"] for x in hdep_same]),
                                                 "pooled": pooled_block(hdep_same)}},
           "test_cov_difference_minus_fs_d54_same_seed": {
               "all_seeds_undeployed_as_0": paired_summary([cov_all[i] - hcov_all[i] for i in range(n)]),
               "deployed_by_both": paired_summary([cov_all[i] - half[i]["test_cov"] for i in dep if half[i] is not None])}}
    return out


def summarise_first_node(rows: list, level: str) -> dict:
    per = [r["levels"][level]["first_node"] for r in rows]
    nst = [x["n_chains_stopped_at_first_node"] for x in per]
    tot = {}
    for x in per:
        for kk, v in x["by_reason_and_class"].items():
            tot[kk] = tot.get(kk, 0) + v
    return {"n_chains_stopped_at_first_node": tsum(nst), "total_chains_stopped": int(sum(nst)),
            "n_seeds_all_18_chains_stopped": int(sum(v == A1.N_CHAINS for v in nst)),
            "per_seed": {str(r["seed"]): v for r, v in zip(rows, nst)}, "by_reason_and_class_total": tot}


def section5_values(cells: dict, tag: str) -> dict:
    """Values of the plan section 5 sentence for this tag at the primary level (integer pooling, trap 32)."""
    out = {"applies_to_plan_sentence": tag in MAIN_TAGS, "level": PRIMARY, "body_rule_min_deployed_B256": BODY_RULE_MIN}
    for B in SECTION5_BUDGETS:
        c = cells[str(B)]
        po, ph = c["pooled"]["class"], c["half_threshold_fs_d54"]["same_seeds_as_s34_deployments"]
        out[str(B)] = {"a_n_deployed": c["n_deployed"], "n_seeds": c["n_seeds"],
                       "p1_error_rate_class1_pooled": po["1"]["pooled_error_rate_accepted"],
                       "p0_error_rate_class0_pooled": po["0"]["pooled_error_rate_accepted"],
                       "x_mean_test_cov_deployed": c["test_cov_deployed_seeds"]["mean"],
                       "u1_fs_d54_same_seeds_error_rate_class1_pooled": ph["pooled"]["class"]["1"]["pooled_error_rate_accepted"],
                       "u0_fs_d54_same_seeds_error_rate_class0_pooled": ph["pooled"]["class"]["0"]["pooled_error_rate_accepted"],
                       "x_prime_fs_d54_same_seeds_mean_test_cov": ph["test_cov_deployed_seeds"]["mean"],
                       "mean_test_cov_all_seeds_undeployed_as_0": c["test_cov_all_seeds_undeployed_as_0"]["mean"]}
    return out


def s14_reference(blob: dict) -> dict:
    out = {"level": "delta/18 per chain (A1 primary), overall target, threshold 1/2, all seeds of the tag (stored S14)",
           "by_budget": {}}
    for B in S14_BUDGETS:
        s = blob["summary"]["by_budget"][str(B)]
        cl = {}
        for y in CLASSES:
            c = s["class"][str(y)]
            cl[str(y)] = {"pooled_accepted": c["pooled_accepted"], "pooled_errors_accepted": c["pooled_errors_accepted"],
                          "pooled_error_rate_accepted": (c["pooled_errors_accepted"] / c["pooled_accepted"]
                                                         if c["pooled_accepted"] else None),
                          "coverage_seed_mean": c["coverage_mean"], "error_rate_accepted_seed_mean": c["error_rate_accepted_mean"]}
        out["by_budget"][str(B)] = {"deployed_seeds": s["deployed_seeds"], "overall_coverage_mean": s["overall_coverage_mean"],
                                    "overall_risk_mean": s["overall_risk_mean"], "class": cl}
    return out


def summarise(rows: list, tag: str, s14_blob) -> dict:
    out = {"n_seeds": len(rows), "tau": tsum([r["tau"] for r in rows]), "alpha": tsum([r["alpha"] for r in rows]),
           "alpha_class": {str(y): tsum([r["alpha_class"][str(y)] for r in rows if r["alpha_class"][str(y)] is not None])
                           for y in CLASSES},
           "n_seeds_alpha_zero_class": int(sum(r["alpha_zero_class"] for r in rows)),
           "full_coverage_class_error": {
               split: {thr: {str(y): tsum([r["full_coverage_class_error"][split][thr][str(y)] for r in rows
                                           if r["full_coverage_class_error"][split][thr][str(y)] is not None])
                             for y in CLASSES} for thr in ("tau", "half")} for split in ("dev", "test")},
           "levels": {}}
    for name, (kind, div, role) in LEVELS.items():
        blk = {"level": level_of(name), "kind": kind, "divisor": div, "role": role,
               "n_seeds_with_certified_configuration": int(sum(r["levels"][name]["n_certified"] > 0 for r in rows)),
               "n_certified": tsum([r["levels"][name]["n_certified"] for r in rows])}
        if kind == "fs":
            blk["first_node"] = summarise_first_node(rows, name)
        blk["by_budget"] = {str(B): summarise_cell(rows, name, B) for B in BUDGETS}
        out["levels"][name] = blk
    out["section5_values"] = section5_values(out["levels"][PRIMARY]["by_budget"], tag)
    out["stored_s14_reference"] = s14_reference(s14_blob) if s14_blob is not None else None
    return out


# ------------------------------------------------------------------------------------- driver helpers
def clean(o):
    """JSON-ready copy: numpy scalars to Python, NaN and infinities to None, tuples to lists."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


def thread_env() -> dict:
    return {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def check_plan() -> str:
    got = S17.sha256_file(ROOT / PLAN_REL)
    if got != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {got} differs from the embedded {PLAN_SHA256}")
    return got


def _stored_rows(path: Path, seeds: list):
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = {int(r["seed"]): r for r in blob["per_seed"]}
    if sorted(rows) != list(seeds):
        raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {path.name} differ from the plan {list(seeds)}")
    return blob, rows


def build_parser():
    ap = argparse.ArgumentParser(description="S34: decision threshold at the class prior, class-wise targets")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S8, S14, S27 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (at most 4)")
    ap.add_argument("--min-free-gb", type=float, default=1.0, help="refuse to start with less free memory than this")
    ap.add_argument("--label", default=None, help="writes cc_s34_prior_threshold_<tag>_<label>.json (a repeated run)")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression checks (1) to (5) only; nothing new is printed and nothing is written")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    out_path = od / (f"cc_s34_prior_threshold_{tag}" + (f"_{a.label}" if a.label else "") + ".json")
    if out_path.exists() and not a.checks_only:
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    plan_sha = check_plan()
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    script_sha = S17.sha256_file(Path(__file__))
    seeds = list(TAG_SEEDS[tag])
    dumps = S17.seed_files(rd / "instances", tag)
    if sorted(dumps) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {seeds}")
    paths = {"s8": rd / f"cc_s8_fs_levels_{tag}.json"}
    _b8, s8_rows = _stored_rows(paths["s8"], seeds)
    s27_rows = None
    if tag in S27_TAGS:
        paths["s27"] = rd / f"cc_s27_classwise_certificate_{tag}.json"
        _b27, s27_rows = _stored_rows(paths["s27"], seeds)
    s14_blob = None
    if tag in S14_TAGS:
        paths["s14"] = rd / f"cc_s14_classwise_{tag}.json"
        s14_blob, _r14 = _stored_rows(paths["s14"], seeds)
    mem0 = S21.free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")

    def log(msg):
        print(msg, flush=True)

    t0 = time.time()
    t_start = _dt.datetime.now().isoformat(timespec="seconds")
    log(f"S34 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads={thread_env()} | free memory "
        f"{mem0} GB | plan SHA-256 matches | regression (2) {'applies' if tag in S27_TAGS else 'does not apply'}, (5) "
        f"{'applies' if tag in S14_TAGS else 'does not apply'} | {'CHECKS ONLY' if a.checks_only else 'full run'} | "
        f"start {t_start}")
    tasks = [{"h": KEY, "seed": s, "dump": str(dumps[s]),
              "stored_s8": {"alpha": s8_rows[s]["alpha"], "n_cal": s8_rows[s]["n_cal"],
                            "fs_d54": s8_rows[s]["procedures"]["fs_d54"]},
              "stored_s27": (s27_rows[s] if s27_rows is not None else None),
              "s14": s14_blob is not None} for s in seeds]
    res = S17.run_tasks(seed_task, tasks, a.workers, "seeds", log)
    out_rows = [res[(KEY, s)] for s in seeds]
    rows = [x["row"] for x in out_rows]
    # ---- (5) pooled class counts against the stored S14
    reg5 = {"applies": s14_blob is not None}
    if s14_blob is not None:
        bad, rec5 = [], {}
        for B in S14_BUDGETS:
            st = s14_blob["summary"]["by_budget"][str(B)]
            ours = {"n_deployed": int(sum(x["s14_counts"][str(B)] is not None for x in out_rows)), "class": {}}
            for y in CLASSES:
                pa = int(sum(x["s14_counts"][str(B)][str(y)][0] for x in out_rows if x["s14_counts"][str(B)] is not None))
                pe = int(sum(x["s14_counts"][str(B)][str(y)][1] for x in out_rows if x["s14_counts"][str(B)] is not None))
                sa, se = st["class"][str(y)]["pooled_accepted"], st["class"][str(y)]["pooled_errors_accepted"]
                ours["class"][str(y)] = {"pooled_accepted": pa, "pooled_errors_accepted": pe,
                                         "stored_pooled_accepted": sa, "stored_pooled_errors_accepted": se}
                if (pa, pe) != (sa, se):
                    bad.append(f"B={B} class {y}: pooled ({pa}, {pe}) vs stored S14 ({sa}, {se})")
            rec5[str(B)] = ours
        if bad:
            raise SystemExit("REGRESSION FAILED (no output written): (5) vs stored S14: " + " | ".join(bad))
        reg5.update({"by_budget": rec5, "pass": True})
    # ---- every per-seed check has passed (a failed check raised before this line)
    n_cells_2b = int(sum(1 for r in rows for B in BUDGETS))
    regression = {
        "1_half_threshold_decisions_equal_A1_config_decisions": {
            "compared": "acceptance, error and cost arrays [18, 20, n] of config_decisions_tau(tau = 1/2) vs A1.config_decisions "
                        "on the calibration split", "n_seeds": len(rows), "exact": True, "pass": True},
        "2_argmax_targets_equal_stored_S27": (
            {"applies": True, "compared": "alpha_class, n_certified_class, chain_prefix_len_class; at B = 256 and 1024 deployed, "
                                          "policy, lambda, dshot, cal_cov, cal_cost, test_cov, test_risk, test_cost, "
                                          "class[y].n_accepted, class[y].n_errors_accepted vs cc_s27_classwise_certificate_"
                                          "<tag>.json per_seed[] (reals within 1e-12, the rest exact)",
             "n_seeds": len(rows), "max_abs_diff": max(x["reg2"]["max_abs_diff"] for x in out_rows), "tolerance": TOL,
             "pass": True} if s27_rows is not None else
            {"applies": False, "reason": "no stored S27 file for this tag (plan section 3: sb_ts, sb_ts_cf, mg_ts)"}),
        "2b_overall_target_equals_stored_S8_fs_d54": {
            "compared": "tau = 1/2, overall counts, overall target (one class): n_certified, chain_prefix_len, the nine "
                        "A1.select_and_deploy keys at the five budgets (exact) vs cc_s8_fs_levels_<tag>.json fs_d54; alpha, "
                        "n_cal, level", "n_seeds": len(rows), "n_cells": n_cells_2b, "exact": True, "pass": True},
        "3_class_counts_sum_to_overall": {
            "compared": "accepted and error counts of the two classes vs the overall counts on every configuration of the "
                        "calibration split (tau and 1/2) and on every deployed configuration of the test split",
            "n_seed_configurations": 2 * len(rows) * A1.L_JOINT, "pass": True},
        "4_prediction_side_of_the_interval": {
            "compared": "every accepted input: prediction 1 iff lo > tau, 0 iff hi < tau (calibration: all configurations at tau "
                        "and 1/2; test: every drawn configuration)",
            "n_calibration_accepted_checked": int(sum(r["checks"]["n_cal_accepted_side_checked_tau"]
                                                      + r["checks"]["n_cal_accepted_side_checked_half"] for r in rows)),
            "n_test_accepted_checked": int(sum(r["checks"]["n_test_accepted_side_checked"] for r in rows)), "pass": True},
        "5_pooled_class_counts_equal_stored_S14": (
            {**reg5, "compared": "tau = 1/2, overall target, delta/18, B = 256 and 1024: class-wise accepted and error counts "
                                 "pooled over the seeds vs cc_s14_classwise_<tag>.json summary.by_budget[B].class[y]"}
            if s14_blob is not None else
            {"applies": False, "reason": "no stored S14 file for this tag (plan section 3: q12_ts, sb_ts, mg_ts)"}),
        "half_threshold_fs_d54_redraw_equals_stored": {
            "compared": "test_cov, test_risk, test_cost of the stored fs_d54 deployment redrawn with default_rng(2000 + seed) on "
                        "A1's path (S14.test_decisions) vs the stored values, exact", "n_cells": n_cells_2b, "pass": True},
        "internal": {"iu_pvalues_equal_S27_class_certify_at_tau": True,
                     "class_counts_of_2b_deployment_equal_the_redrawn_stored_fs_d54": True}}
    log(f"  PASS (1) config_decisions_tau at tau = 1/2 equals A1.config_decisions exactly ({len(rows)} seeds)")
    log("  PASS (2) argmax targets at tau = 1/2 equal the stored S27 (max abs diff "
        f"{regression['2_argmax_targets_equal_stored_S27']['max_abs_diff']:.3e})" if s27_rows is not None
        else "  (2) does not apply to this tag")
    log(f"  PASS (2b) overall target at tau = 1/2 equals the stored S8 fs_d54 exactly ({n_cells_2b} seed x budget cells)")
    log("  PASS (3) class counts sum to the overall counts")
    log(f"  PASS (4) prediction side: {regression['4_prediction_side_of_the_interval']['n_calibration_accepted_checked']} "
        f"calibration and {regression['4_prediction_side_of_the_interval']['n_test_accepted_checked']} test accepted inputs")
    log("  PASS (5) pooled class counts at delta/18 equal the stored S14" if s14_blob is not None
        else "  (5) does not apply to this tag")
    log("  PASS stored fs_d54 redraws equal the stored test coverage, risk and mean shots")
    if a.checks_only:
        log(f"checks only: all checks pass ({time.time() - t0:.1f}s); nothing new printed, nothing written")
        return {"regression": regression}
    summary = summarise(rows, tag, s14_blob)
    fz1 = S17.frozen_state()
    if not all(v_["match"] for v_ in fz1.values()):
        raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                         + ", ".join(k for k, v_ in fz1.items() if not v_["match"]))
    if S17.sha256_file(Path(__file__)) != script_sha or S17.sha256_file(ROOT / PLAN_REL) != PLAN_SHA256:
        raise SystemExit("ABORT (no output written): the script or the plan changed during the run")
    regression["frozen_files_sha256"] = {"before": fz0, "after": fz1, "all_equal_D21_before_and_after": True}
    mh = S17.module_hashes()
    mh["sha256"][Path(__file__).name] = script_sha
    audit_sha = S17.sha256_file(ROOT / AUDIT_REL) if (ROOT / AUDIT_REL).exists() else None
    config = {
        "tag": tag, "dataset": DATASET.get(tag), "plan": PLAN, "audit": AUDIT_REL, "seeds": seeds,
        "role": ("confirmation seeds: descriptive values (already opened test split)" if tag.endswith("_cf") else
                 ("third dataset, main seeds of the task: descriptive values (plan section 5 values)" if tag == "mg_ts" else
                  ("main seeds of the task (plan section 5 values)" if tag in MAIN_TAGS else "descriptive values"))),
        "delta": A1.DELTA_FWER, "alpha_scale": A1.ALPHA_SCALE, "budgets": BUDGETS,
        "levels": {k: {"kind": v[0], "divisor": v[1], "level": level_of(k), "role": v[2]} for k, v in LEVELS.items()},
        "definition": {
            "tau": "share of class 1 among the dev inputs of the seed (fixed before the calibration and test data; the run "
                   "stops when tau is not in (0, 1))",
            "decision": "yhat_tau(x) = 1{p_1(x) >= tau}; shot prediction 1{k/M >= tau} with the accepting stage's k and M",
            "tau_margin": "Delta_tau(q) = np.where(q >= tau, (q - tau) / (1 - tau), (tau - q) / tau)",
            "image": "[l, u] -> lower end 0 if l <= tau <= u (inclusive), else min(Delta_tau(l), Delta_tau(u)); upper end max",
            "policies": "fixed budget: accept when the lower end > lambda (CP level delta_shot); ladder: accept at stage s when "
                        "the lower end > lambda, defer when the upper end < lambda, else continue (CP level delta_shot / 5 "
                        "per stage); unresolved at 1024 deferred",
            "class_risk": "R_y(c) = Pr(Yhat != Y | A = 1, Y = y), classes by the true label",
            "class_target": "alpha_y = 0.8 x share of the dev inputs of class y with yhat_tau != y; alpha_y = 0 -> no deployment",
            "p_value": "max over y of A1.binom_pvalues(k_y, m_y, alpha_y) (intersection-union, LTT Proposition 6); NaN when a "
                       "class has no accepted input (never rejected, ends its chain)",
            "certified_target": "the class-wise targets alpha_y, not the overall target alpha of the main procedure; the "
                                "overall selective risk is bounded by max_y alpha_y only",
            "deployment": "deploy_tau: A1.select_and_deploy's enumeration order and first maximum of the calibration coverage "
                          "(all inputs), calibration mean shots <= B + 1e-9, fresh default_rng(2000 + seed) per configuration",
            "held_keys": "'held' is A1's key (overall test risk <= the main alpha); class[y].held = class risk defined and <= "
                         "alpha_y; both_classes_held = both class risks defined and at or below their targets",
            "threshold_half": "comparison values use the stored fs_d54 deployments (delta/54, overall target) with the "
                              "prediction 1{k/M >= 1/2} (main text eq. (1)); S27's argmax targets are used only in regression "
                              "(2)",
            "pooling": "integer sums of accepted and error counts over the deployments; rates from the pooled counts",
            "coverage_mean": "seed mean with a 95% t interval over all seeds (undeployed coverage 0) and over the deployed seeds",
            "first_node": "chains whose first hypothesis (lambda = 0.60) is not rejected; the class of the larger class p-value "
                          "there (both when equal; the class(es) without an accepted input, or with a zero target, when the "
                          "p-value is NaN)"},
        "streams": {"cal": "fresh default_rng(1000 + seed) per policy (as A1.config_decisions)",
                    "test": "fresh default_rng(2000 + seed) per deployed configuration"},
        "implementation": "CP bounds computed once per (policy, delta_shot[, stage]) and reused over lambda and tau (they "
                          "depend on k, M and the CP level only); regression (1) checks the result against A1.config_decisions"}
    read_files = {p_.name: S17.sha256_file(p_) for p_ in paths.values()}
    out = {"config": config,
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}", "script_sha256": script_sha,
                          "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
                          "command_line": [Path(sys.executable).name] + (list(argv) if argv is not None else sys.argv[1:]),
                          "process_argv": [Path(sys.executable).name] + list(sys.argv),
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "thread_env": thread_env(), "workers": a.workers,
                          "free_memory_gb_at_start": mem0,
                          "plan_sha256": plan_sha, "plan_sha256_embedded": PLAN_SHA256,
                          "audit_sha256": audit_sha, "audit_sha256_embedded": AUDIT_SHA256,
                          "audit_sha256_matches_embedded": bool(audit_sha == AUDIT_SHA256),
                          "modules": mh, "stored_file_sha256": read_files,
                          "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": regression, "summary": summary, "per_seed": rows}
    out = clean(out)
    S21.write_exclusive(out_path, out)
    p5 = summary["section5_values"]
    for B in SECTION5_BUDGETS:
        v = p5[str(B)]
        c = summary["levels"][PRIMARY]["by_budget"][str(B)]
        log(f"  delta/54 B={B:>4}: deployed {v['a_n_deployed']}/{v['n_seeds']} | cov(all) "
            f"{c['test_cov_all_seeds_undeployed_as_0']['mean']:.4f} | both classes held {c['n_both_class_risks_at_or_below_target']}")
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
