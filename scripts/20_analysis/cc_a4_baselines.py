# -*- coding: utf-8 -*-
"""A4-b - external baselines B1 (AS-VQC-beta), B2 (budget shuffle), B3 (conformal reject)
and the comparisons (i) resolution-mode CP ladder and (ii) certified E1/A1 configurations.

Pre-registered in docs/03_protocols/06_audit_response_plan_v03.md, section 4.4 (A4-b).
Evidence document: docs/02_evidence/12_a4_baselines_v01.md.

Primary sources (local full text, thesis/raw/):
  * AS-VQC (Sudipto et al., arXiv:2610.05835v1): eqs. (9)-(13) on p.5 (validation margins and
    the cumulative 128 -> 256 -> 512 -> 1024 stopping rule), section 3.6 on p.5 (Budget-Shuffled-
    AS95), eqs. (14)-(16) on pp.5-6 (disagreement, mean shots, savings), eq. (8) on p.4 (Youden).
  * QCP (Park & Simeone, IEEE TQE 2023): classification score eq. (19) p.10, set predictor
    eq. (21) p.11, quantile = ceil((1-alpha)(|Dcal|+1))-th smallest score (p.5 and p.11),
    Theorem 1 (marginal coverage) p.11.
  * Szabadvary et al. (MLWA 2025): CP rejector eq. (14) printed p.5, singleton error
    eqs. (15)-(16) printed p.6, offline ICP eq. (39) printed p.14, training-conditional
    validity eq. (48) printed p.15, singleton estimate eqs. (54)-(55) printed p.17.

Random streams (plan section 1). A fresh generator per policy:
  calibration shots 1000+seed, TEST shots 2000+seed, AS-VQC validation replicates 4000+seed,
  budget shuffle 5000+seed.
Shared test stream: the test shot trajectory is ONE call of cc_e1_joint_grid.ladder_sim on
np.random.default_rng(2000+seed) (increments 64, 64, 128, 256, 512). Every new method in
this file (Fixed-M plug-in, AS-VQC, shuffles, CP ladder in both stage sets, B3) reads the
cumulative class-1 count after S shots from that one trajectory, so all methods see the very
same shot outcomes. The trajectory is bit-identical to E1's ladder deployment. For the
comparison (ii) fixed-M configurations we reproduce E1/A1's own deployment exactly
(cc_e1_joint_grid.fixed_sim on a fresh default_rng(2000+seed)) so that the recorded E1/A1
test numbers are reproduced; this is checked and reported.

AS-VQC authors' code (verified by the coordinator, commit be03597f5c7e10dc8786ae35c45a3f6fcedf8595
of github.com/msudipto/AdaptiveShot_HybridQAD_Framework): R = 20 (config/adaptive_shots.yaml:60),
np.quantile default method (src/adaptive_shots.py:239), Youden = first argmax of tpr - fpr over the
sklearn roc_curve thresholds (src/train_qnn.py:79-81). See VERIFIED_AUTHOR_CODE.

CLI:
  python cc_a4_baselines.py --tag q12 --R 20 --r-source "AS-VQC authors' code, commit ..."
Writes results/cc_a4_baselines_<tag>.json once; refuses to overwrite.
CPU only - no torch / pennylane imports.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import math
import platform
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from cc_risk_control import cp_bounds, margin_interval, DELTA_FWER  # noqa: E402
from cc_e1_joint_grid import (fixed_sim, fixed_decide, ladder_sim,  # noqa: E402
                              STAGES, MMAX, BUDGETS, RESULTS)

# ------------------------------------------------------------------ fixed design constants
SEED_CAL, SEED_TEST, SEED_VAL, SEED_SHUF = 1000, 2000, 4000, 5000
OUR_STAGES = tuple(int(s) for s in STAGES)            # 64, 128, 256, 512, 1024
AS_STAGES = (128, 256, 512, 1024)                     # AS-VQC eq. (13)
AS_MARGIN_STAGES = (128, 256, 512)                    # AS-VQC eq. (9)-(10): S in {128,256,512}
BETAS = (0.90, 0.95, 0.99)                            # AS-VQC-90/95/99
DSHOTS = (0.01, 0.05, 0.10)                           # comparison (i)
N_SHUFFLE = 20                                        # B2
FIXED_MS = (64, 128, 256, 512, 1024)
B3_MS = FIXED_MS                                      # B3 fixed M
B3_EPS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)         # B3 significance levels
B3_DELTA_TC = DELTA_FWER                              # delta for Szabadvary eq. (48)
assert MMAX == 1024 and OUR_STAGES[-1] == 1024


# ------------------------------------------------------------------ shared test stream
class ShotStream:
    """Cumulative class-1 counts of one shot trajectory at the stages 64..1024."""

    def __init__(self, traj):
        self.counts = np.stack([np.asarray(t, float) for t in traj])   # (5, n)
        self.index = {s: i for i, s in enumerate(OUR_STAGES)}
        self.n = self.counts.shape[1]

    def at(self, S):
        """Count after S cumulative shots for every record (S a stage)."""
        return self.counts[self.index[int(S)]]

    def at_shots(self, shots):
        """Per-record count after shots[i] cumulative shots (each a stage)."""
        shots = np.asarray(shots)
        idx = np.array([self.index[int(s)] for s in np.unique(shots)])
        out = np.empty(self.n)
        for s, i in zip(np.unique(shots), idx):
            m = shots == s
            out[m] = self.counts[i, m]
        return out


def make_stream(p, seed_base, seed):
    """One trajectory from a fresh default_rng(seed_base+seed) (E1 ladder_sim)."""
    return ShotStream(ladder_sim(np.asarray(p), np.random.default_rng(seed_base + seed)))


def test_stream(p_test, seed):
    return make_stream(p_test, SEED_TEST, seed)


# ------------------------------------------------------------------ B1: AS-VQC-beta
def asvqc_validation_errors(p1_val, R, rng):
    """AS-VQC eq. (9): e_{i,S}^{(r)} = |p_hat^{(r)}_{i,S} - p_i| for S in 128, 256, 512.

    Each replicate r is a cumulative trajectory 128 -> 256 -> 512 (increments 128, 128, 256),
    drawn stage by stage as binomial arrays of shape (R, n). Only the per-stage marginal
    Bin(S, p_i)/S enters eq. (10).
    """
    p1 = np.asarray(p1_val, float)
    k = np.zeros((R, len(p1)))
    prev, errs = 0, {}
    for S in AS_MARGIN_STAGES:
        k = k + rng.binomial(S - prev, np.broadcast_to(p1, (R, len(p1))))
        errs[S] = np.abs(k / S - p1[None, :]).ravel()
        prev = S
    return errs


def asvqc_margins(p1_val, R, rng, betas=BETAS):
    """AS-VQC eq. (10): delta_{S,beta} = empirical beta-quantile over all (i, r).

    Quantile estimator = numpy default (linear), as in the authors' code
    (src/adaptive_shots.py line 239, np.quantile without a method argument).
    """
    errs = asvqc_validation_errors(p1_val, R, rng)
    return {float(b): {int(S): float(np.quantile(errs[S], b)) for S in AS_MARGIN_STAGES}
            for b in betas}


def asvqc_decide(stream, margins_b, tau):
    """AS-VQC eqs. (11)-(13): stop at S in {128,256,512} when |p_hat - tau| > delta_S,
    otherwise acquire up to the next cumulative stage; remaining records stop at 1024.
    Decision: 1{p_hat >= tau} (eq. (14)). Returns pred, shots, early (stopped before 1024)."""
    n = stream.n
    pred = np.zeros(n, np.int8)
    shots = np.full(n, 1024.0)
    done = np.zeros(n, bool)
    for S in AS_MARGIN_STAGES:
        ph = stream.at(S) / S
        stop = (~done) & (np.abs(ph - tau) > margins_b[int(S)])
        pred[stop] = (ph[stop] >= tau).astype(np.int8)
        shots[stop] = S
        done |= stop
    rem = ~done
    ph = stream.at(1024) / 1024
    pred[rem] = (ph[rem] >= tau).astype(np.int8)
    return pred, shots, done


def youden_threshold(p1, y):
    """AS-VQC eq. (8) on analytic dev probabilities: argmax_tau TPR(tau) - FPR(tau), with the
    decision 1{p >= tau}. Candidate tau = distinct dev probabilities; ties -> largest tau, the
    same as the authors' thr[argmax(tpr - fpr)] on sklearn roc_curve (src/train_qnn.py:79-81)."""
    p1 = np.asarray(p1, float)
    y = np.asarray(y).astype(int)
    order = np.argsort(-p1, kind="mergesort")
    ps, ys = p1[order], y[order]
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    last = np.r_[ps[1:] != ps[:-1], True]                # last index of each distinct value
    P, N = max(int((y == 1).sum()), 1), max(int((y == 0).sum()), 1)
    J = tp[last].astype(np.int64) * N - fp[last].astype(np.int64) * P   # (P*N) x J, exact ties
    return float(ps[last][int(np.argmax(J))])


# ------------------------------------------------------------------ B2: budget shuffle
def budget_shuffle(shots, rng, n_perm=N_SHUFFLE):
    """AS-VQC section 3.6: random reallocation of the realised final-shot vector."""
    shots = np.asarray(shots)
    return [shots[rng.permutation(len(shots))] for _ in range(n_perm)]


def plugin_decide(stream, shots, tau):
    """Decision 1{k_i(S_i)/S_i >= tau} at imposed per-record budgets S_i."""
    shots = np.asarray(shots, float)
    return (stream.at_shots(shots) / shots >= tau).astype(np.int8)


# ------------------------------------------------------------------ comparison (i): CP ladder
def cp_ladder(stream, stages, lam, dshot):
    """A_lambda of cc_risk_control / cc_e1_joint_grid on an arbitrary stage set.

    eta = dshot / |stages| (union bound over stages). Accept when the CP margin lower bound
    exceeds lam, defer when the upper bound is below lam. Returns acc, pred (1{k/M >= 1/2},
    defined for every record: accepted -> at acceptance, otherwise at the stop / last stage),
    shots, done.
    """
    n = stream.n
    acc = np.zeros(n, bool)
    done = np.zeros(n, bool)
    pred = np.zeros(n, np.int8)
    shots = np.full(n, float(stages[-1]))
    eta = dshot / len(stages)
    for M in stages:
        k = stream.at(M)
        lo, hi = cp_bounds(k, M, eta)
        und, ove = margin_interval(lo, hi)
        a = (~done) & (und > lam)
        d = (~done) & (ove < lam) & (~a)
        stop = a | d
        acc[a] = True
        pred[stop] = (k[stop] / M >= 0.5).astype(np.int8)
        shots[stop] = M
        done |= stop
    rem = ~done
    kM = stream.at(stages[-1])
    pred[rem] = (kM[rem] / stages[-1] >= 0.5).astype(np.int8)   # forced 1{k/1024 >= 1/2}
    return acc, pred, shots, done


def cp_ladder_resolution(stream, stages, dshot):
    """Resolution mode lambda -> 0: accept as soon as the CP interval for p excludes 1/2
    (und > 0). Unresolved at 1024 -> forced 1{k/1024 >= 1/2}."""
    acc, pred, shots, _ = cp_ladder(stream, stages, 0.0, dshot)
    return acc, pred, shots


# ------------------------------------------------------------------ B3: conformal reject
def qcp_score(k, M, y):
    """QCP histogram score eq. (19) with w_m = 1 and binary shot outcomes (outcome = class):
    s((x, y) | y_hat_{1:M}) = M / #{m : y_hat_m = y}; +inf when y was never observed."""
    k = np.asarray(k, float)
    cnt = np.where(np.asarray(y) == 1, k, M - k)
    with np.errstate(divide="ignore"):
        return np.where(cnt > 0, M / np.maximum(cnt, 1e-300), np.inf)


def conformal_quantile(scores_cal, eps):
    """ceil((1-eps)(n+1))-th smallest calibration score (QCP p.5 and p.11), exact rational
    index; +inf when the index exceeds n."""
    s = np.sort(np.asarray(scores_cal, float))
    n = len(s)
    r = math.ceil((1 - Fraction(eps).limit_denominator(10 ** 6)) * (n + 1))
    return float("inf") if r > n else float(s[r - 1])


def conformal_sets(k_test, M, Q):
    """QCP set predictor eq. (21): y in Gamma iff s((x, y)) <= Q. Returns (in0, in1)."""
    return qcp_score(k_test, M, 0) <= Q, qcp_score(k_test, M, 1) <= Q


def conformal_pvalue(scores_cal, s):
    """Szabadvary eq. (39): (#{j: alpha_j >= alpha_i} + 1)/(h + 1). Used only in tests to
    check the equivalence {p > eps} == {s <= Q} with the QCP quantile."""
    sc = np.sort(np.asarray(scores_cal, float))
    ge = len(sc) - np.searchsorted(sc, np.asarray(s, float), side="left")
    return (ge + 1) / (len(sc) + 1)


def b3_conformal(k_cal, y_cal, k_test, M, eps):
    """Split conformal with the QCP score at fixed M; accept singletons only (CP rejector,
    Szabadvary eq. (14)). Returns dict with Q, sets and the accepted prediction."""
    Q = conformal_quantile(qcp_score(k_cal, M, y_cal), eps)
    in0, in1 = conformal_sets(k_test, M, Q)
    size = in0.astype(int) + in1.astype(int)
    single = size == 1
    pred_single = np.where(in1, 1, 0).astype(np.int8)
    return {"Q": Q, "in0": in0, "in1": in1, "size": size, "accept": single,
            "pred": pred_single}


# ------------------------------------------------------------------ metrics
def _f(x):
    x = float(x)
    return None if (math.isnan(x) or math.isinf(x)) else x


def metrics(pred, shots, ref, y, accept=None, early=None):
    """Common metric block. ref = infinite-shot decision. NaN -> None."""
    pred = np.asarray(pred).astype(int)
    shots = np.asarray(shots, float)
    out = {"mean_shots": _f(shots.mean()),
           "savings_vs_fixed1024": _f(1.0 - shots.mean() / 1024.0),
           "disagree_all": _f((pred != ref).mean()),
           "error_vs_label_all": _f((pred != y).mean())}
    if early is not None:
        e = np.asarray(early, bool)
        out["frac_early"] = _f(e.mean())
        out["n_early"] = int(e.sum())
        out["disagree_early"] = _f((pred[e] != ref[e]).mean()) if e.any() else None
    if accept is not None:
        a = np.asarray(accept, bool)
        out["coverage"] = _f(a.mean())
        out["selective_risk"] = _f((pred[a] != y[a]).mean()) if a.any() else None
        out["disagree_accepted"] = _f((pred[a] != ref[a]).mean()) if a.any() else None
    return out


GUARANTEE = {
    "fixed": "none (no reject option; plug-in decision 1{k/M >= 1/2})",
    "asvqc": "none: margins are empirical validation quantiles; the source states they "
             "'are not presented as formal finite-sample coverage guarantees' (AS-VQC p.5)",
    "shuffle": "none (matched-budget control, AS-VQC section 3.6)",
    "cp_res": "per record, over shots: P(resolved decision != infinite-shot decision) <= "
              "delta_shot (Clopper-Pearson, union bound over stages; shot faithfulness). "
              "Records unresolved at 1024 are forced and carry no guarantee",
    "b3": "split conformal, w.r.t. the true label, as stated by the papers only: marginal "
          "P(y in Gamma) >= 1-eps (QCP Theorem 1, eq. (24), p.11); offline ICP: 'the probability "
          "of making an error is bounded by eps' (Szabadvary, text after eq. (39), printed p.14); "
          "running at eps~ = eps - sqrt(ln(1/delta)/(2h)) gives (eps, delta)-validity "
          "(Szabadvary eq. (48), printed p.15). No singleton-error guarantee is claimed here; see "
          "derived_singleton_bound_label",
    "e1": "selective risk <= alpha w.p. >= 1-delta over calibration (LTT, Bonferroni delta/360)",
    "a1": "selective risk <= alpha w.p. >= 1-delta over calibration (LTT, fixed-sequence "
          "delta/18 per chain, Bonferroni across 18 chains)",
}


# ------------------------------------------------------------------ comparison (ii)
def deploy_config(pol, lam, dsh, p_test, stream, seed):
    """Deploy one E1/A1 configuration exactly as E1/A1 do. Ladder -> shared stream (identical
    to E1's ladder_sim on default_rng(2000+seed)); fixed M -> fixed_sim on a fresh
    default_rng(2000+seed) (E1/A1 convention). Deferred records get the plug-in decision at
    their stop shots for the all-records disagreement."""
    if pol == "ladder":
        acc, pred, shots, _ = cp_ladder(stream, OUR_STAGES, lam, dsh)
        return acc, pred, shots
    M = int(pol[1:])
    k = fixed_sim(np.asarray(p_test), M, np.random.default_rng(SEED_TEST + seed))
    acc, pred = fixed_decide(k, M, lam, dsh)
    return acc, pred.astype(np.int8), np.full(len(k), float(M))


def comparison_ii_seed(row_by_budget, p_test, y, ref, stream, seed, alpha):
    out = {}
    for B in BUDGETS:
        cfg = (row_by_budget or {}).get(str(B))
        if not cfg:
            out[str(B)] = None
            continue
        acc, pred, shots = deploy_config(cfg["policy"], cfg["lambda"], cfg["dshot"],
                                         p_test, stream, seed)
        m = metrics(pred, shots, ref, y, accept=acc, early=shots < 1024)
        rec_risk = cfg.get("test_risk")
        m.update({"policy": cfg["policy"], "lambda": cfg["lambda"], "dshot": cfg["dshot"],
                  "alpha": alpha,
                  "recorded_test_cov": cfg.get("test_cov"), "recorded_test_risk": rec_risk,
                  "recorded_test_cost": cfg.get("test_cost"),
                  "reproduces_recorded": bool(
                      abs(m["coverage"] - cfg["test_cov"]) < 1e-12
                      and abs(m["mean_shots"] - cfg["test_cost"]) < 1e-9
                      and ((rec_risk is None and m["selective_risk"] is None)
                           or (rec_risk is not None and m["selective_risk"] is not None
                               and abs(m["selective_risk"] - rec_risk) < 1e-12)))})
        out[str(B)] = m
    return out


# ------------------------------------------------------------------ per seed
def analyse_seed(d, R, e1_row=None, a1_row=None):
    seed = int(d["seed"])
    p_test = np.asarray(d["p_exact_test"], float)
    p1 = p_test[:, 1]
    y = np.asarray(d["y_test"]).astype(int)
    ref_half = (p1 >= 0.5).astype(int)                 # infinite-shot decision at 1/2
    stream = test_stream(p_test, seed)
    methods, shots_for_shuffle = {}, {}

    # Fixed-M plug-in references (AS-VQC section 3.6 fixed baselines)
    for M in FIXED_MS:
        pred = (stream.at(M) / M >= 0.5).astype(np.int8)
        methods[f"Fixed-{M}"] = metrics(pred, np.full(stream.n, float(M)), ref_half, y)

    # B1 AS-VQC-beta, tau* = 0.5 (primary) and Youden (sensitivity)
    tau_y = youden_threshold(np.asarray(d["p_exact_dev"])[:, 1], d["y_dev"])
    margins = asvqc_margins(np.asarray(d["p_exact_dev"])[:, 1], R,
                            np.random.default_rng(SEED_VAL + seed))
    for tau_name, tau in (("tau=0.5", 0.5), ("tau=Youden", tau_y)):
        ref = (p1 >= tau).astype(int)                  # AS-VQC eq. (14) reference
        for b in BETAS:
            pred, shots, early = asvqc_decide(stream, margins[float(b)], tau)
            name = f"AS-VQC-{int(round(b * 100))} ({tau_name})"
            methods[name] = metrics(pred, shots, ref, y, early=early)
            methods[name]["stop_frac_by_stage"] = {
                str(S): _f((shots == S).mean()) for S in AS_STAGES}
            if b == 0.95:
                shots_for_shuffle[name] = (shots, tau, ref)

    # Comparison (i): CP ladder in resolution mode, both stage sets
    for dsh in DSHOTS:
        for st_name, stages in (("ours", OUR_STAGES), ("AS-VQC", AS_STAGES)):
            acc, pred, shots = cp_ladder_resolution(stream, stages, dsh)
            name = f"CP-ladder-res (dshot={dsh}, stages={st_name})"
            methods[name] = metrics(pred, shots, ref_half, y, accept=acc, early=shots < 1024)
            methods[name]["unresolved_at_1024"] = _f((~acc).mean())
            shots_for_shuffle[name] = (shots, 0.5, ref_half)

    # B2: budget shuffle of the realised final-shot vectors (fresh 5000+seed per policy)
    shuffles = {}
    for name, (shots, tau, ref) in shots_for_shuffle.items():
        rng = np.random.default_rng(SEED_SHUF + seed)
        dis, err, ms = [], [], []
        for sh in budget_shuffle(shots, rng):
            pred = plugin_decide(stream, sh, tau)
            dis.append((pred != ref).mean())
            err.append((pred != y).mean())
            ms.append(sh.mean())
        shuffles[f"Shuffled-{name}"] = {
            "mean_shots": _f(np.mean(ms)), "savings_vs_fixed1024": _f(1 - np.mean(ms) / 1024),
            "disagree_all": _f(np.mean(dis)), "disagree_all_sd_over_shuffles": _f(np.std(dis, ddof=1)),
            "error_vs_label_all": _f(np.mean(err)),
            "mean_shots_equal_to_source": bool(np.all(np.array(ms) == shots.mean())),
            "source_disagree_all": methods[name]["disagree_all"]}
    methods.update(shuffles)

    # B3 conformal reject: calibration shots from a fresh default_rng(1000+seed) trajectory
    cal_stream = make_stream(d["p_exact_cal"], SEED_CAL, seed)
    yc = np.asarray(d["y_cal"]).astype(int)
    h = len(yc)
    eps_tc = math.sqrt(math.log(1 / B3_DELTA_TC) / (2 * h))
    for M in B3_MS:
        for eps in B3_EPS:
            r = b3_conformal(cal_stream.at(M), yc, stream.at(M), M, eps)
            plug = (stream.at(M) / M >= 0.5).astype(np.int8)
            pred = np.where(r["accept"], r["pred"], plug)      # plug-in for rejected (all-records metric only)
            m = metrics(pred, np.full(stream.n, float(M)), ref_half, y, accept=r["accept"])
            n, e, s = stream.n, int((r["size"] == 0).sum()), int(r["accept"].sum())
            covered = np.where(y == 1, r["in1"], r["in0"])
            m.update({"Q": _f(r["Q"]), "frac_empty": e / n, "frac_singleton": s / n,
                      "frac_double": int((r["size"] == 2).sum()) / n,
                      "marginal_coverage_true_label": _f(covered.mean()),
                      "sigma_hat_marginal": _f((n * eps - e) / s) if s else None,
                      "sigma_hat_training_conditional": _f((n * (eps + eps_tc) - e) / s) if s else None,
                      "eps_tc_correction": eps_tc})
            methods[f"B3-conformal (M={M}, eps={eps})"] = m

    row = {"seed": seed, "n_test": int(stream.n), "tau_youden": tau_y,
           "asvqc_margins": {str(b): {str(S): v for S, v in mm.items()} for b, mm in margins.items()},
           "methods": methods}
    if e1_row is not None:
        row["comparison_ii_e1"] = comparison_ii_seed(e1_row.get("by_budget"), p_test, y, ref_half,
                                                     stream, seed, e1_row.get("alpha"))
    if a1_row is not None:
        prim = a1_row["procedures"]["primary"]
        row["comparison_ii_a1"] = comparison_ii_seed(prim.get("by_budget"), p_test, y, ref_half,
                                                     stream, seed, a1_row.get("alpha"))
    return row


# ------------------------------------------------------------------ aggregation and IO
def _agg(values):
    v = np.array([x for x in values if x is not None], float)
    if len(v) == 0:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "n": int(len(v))}


def _guarantee_for(name):
    for pre, key in (("Fixed-", "fixed"), ("AS-VQC", "asvqc"), ("Shuffled-", "shuffle"),
                     ("CP-ladder-res", "cp_res"), ("B3-", "b3")):
        if name.startswith(pre):
            return GUARANTEE[key]
    return None


def summarise(per_seed):
    names = list(per_seed[0]["methods"].keys())
    out = {}
    for nm in names:
        keys = [k for k, v in per_seed[0]["methods"][nm].items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) or v is None]
        out[nm] = {k: _agg([r["methods"][nm].get(k) for r in per_seed]) for k in keys}
        for k, v in per_seed[0]["methods"][nm].items():
            if isinstance(v, bool):
                out[nm][k] = all(r["methods"][nm][k] for r in per_seed)
            elif isinstance(v, dict):
                out[nm][k] = {kk: _agg([r["methods"][nm][k].get(kk) for r in per_seed]) for kk in v}
        out[nm]["finite_sample_guarantee"] = _guarantee_for(nm)
    for comp, gkey in (("comparison_ii_e1", "e1"), ("comparison_ii_a1", "a1")):
        if comp not in per_seed[0]:
            continue
        cs = {}
        for B in BUDGETS:
            rows = [r[comp][str(B)] for r in per_seed if r[comp].get(str(B))]
            if not rows:
                cs[str(B)] = None
                continue
            cnt = {}
            for x in rows:
                cnt[x["policy"]] = cnt.get(x["policy"], 0) + 1
            num = ["mean_shots", "savings_vs_fixed1024", "disagree_all", "error_vs_label_all",
                   "frac_early", "disagree_early", "coverage", "selective_risk", "disagree_accepted"]
            cs[str(B)] = {k: _agg([x.get(k) for x in rows]) for k in num}
            cs[str(B)].update({"n_seeds_selected": len(rows), "policy_counts": cnt,
                               "all_reproduce_recorded": all(x["reproduces_recorded"] for x in rows),
                               "finite_sample_guarantee": GUARANTEE[gkey]})
        out[comp] = cs
    return out


DERIVED_SINGLETON_BOUND = {
    "statement": "P(err | singleton) <= (eps - P(empty)) / P(singleton), from the total-probability "
                 "decomposition of Szabadvary eq. (15) (printed p.6) combined with P(err) <= eps for a "
                 "non-smoothed offline split conformal predictor",
    "label": "자체 유도, 논문 보장 아님, 독립 검증 전",
    "applies_to_fields": ["sigma_hat_marginal", "sigma_hat_training_conditional"],
    "note": "the estimators (n eps - e)/s and (n eps~ - e)/s follow Szabadvary eqs. (17) and (55); "
            "reading them as upper bounds on the singleton error rests on the derived inequality",
}

AUTHOR_CODE_REF = ("https://github.com/msudipto/AdaptiveShot_HybridQAD_Framework, branch main, "
                   "commit be03597f5c7e10dc8786ae35c45a3f6fcedf8595")
VERIFIED_AUTHOR_CODE = {
    "source": AUTHOR_CODE_REF,
    "verified_by": "coordinator (raw files read directly)",
    "facts": [
        "R = 20 validation replicates: config/adaptive_shots.yaml line 60 'calibration_reps: 20', "
        "read at src/adaptive_shots.py line 328.",
        "stages [128, 256, 512, 1024]: config/adaptive_shots.yaml line 58.",
        "quantiles [0.90, 0.95, 0.99], primary 0.95: config/adaptive_shots.yaml lines 61-62.",
        "random_seed_base 73000: config/adaptive_shots.yaml line 64 (not used here, see deviation (3)).",
        "quantile estimator: np.quantile(...) without a method argument (numpy default, linear): "
        "src/adaptive_shots.py line 239.",
        "Youden threshold: thr[int(np.argmax(tpr - fpr))] after sklearn roc_curve: src/train_qnn.py "
        "lines 79-81, i.e. ties go to the first occurrence = the highest threshold.",
    ],
    "consequence": "R, the quantile method and the Youden tie rule match the authors' code and are "
                   "not deviations.",
}

DEVIATIONS = [
    "(1) tau* = 0.5 (primary) instead of the Youden threshold of AS-VQC eq. (8), so that the "
    "classifier decision rule is the same as ours; the Youden threshold on analytic dev "
    "probabilities is reported as a sensitivity analysis.",
    "(2) datasets are our tasks (Credit Card q12, Spambase sb) and our trained VQC (single-wire "
    "Z readout, outcome = class), not the TI-security tasks and hybrid QNN of AS-VQC.",
    "(3) validation-shot stream: a fresh default_rng(4000+seed) per seed (plan section 1), not the "
    "authors' random_seed_base 73000.",
]
IMPLEMENTATION_NOTES = [
    "validation set = our dev split; validation replicates use a fresh default_rng(4000+seed); "
    "replicates are cumulative trajectories 128 -> 256 -> 512; R and the quantile estimator follow the "
    "authors' code (VERIFIED_AUTHOR_CODE).",
    "one shared test trajectory per seed (default_rng(2000+seed), E1 ladder_sim) is read by every "
    "new method; AS-VQC averages 10 test realisations per checkpoint (p.6), here one realisation "
    "per seed and 20 seeds (trained models).",
    "AS-VQC p_hat is the class-1 shot frequency k/S (no classical head).",
    "B2 shuffles reuse each record's own shot counts at the imposed budget (cumulative "
    "trajectory prefix); 20 permutations from a fresh default_rng(5000+seed) per shuffled policy.",
    "B3: QCP histogram score with w_m = 1 (no drift), shot outcomes are class labels; calibration "
    "shots from a fresh default_rng(1000+seed) trajectory prefix at M; rejected records receive "
    "the plug-in 1{k/M >= 1/2} only for the all-records disagreement column.",
    "comparison (ii): fixed-M configurations are redeployed with E1/A1's own fixed_sim on a fresh "
    "default_rng(2000+seed) to reproduce the recorded numbers; ladder configurations use the "
    "shared stream (bit-identical to E1).",
]


def _provenance():
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "script": "scripts/20_analysis/cc_a4_baselines.py"}


def _refuse_existing(path):
    if Path(path).exists():
        raise SystemExit(f"refusing to overwrite existing output: {path}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=["q12", "sb", "q12_ts", "sb_ts"])
    ap.add_argument("--R", type=int, required=True, help="AS-VQC validation replicates per record")
    ap.add_argument("--r-source", required=True, help="where R comes from (authors' code or own choice)")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--a1-json", default=None,
                    help="A1 result file (default results/cc_a1_fixed_sequence_<tag>.json if present)")
    ap.add_argument("--out-dir", default=None, help="output folder (default results/)")
    a = ap.parse_args(argv)

    out_path = (Path(a.out_dir) if a.out_dir else RESULTS) / f"cc_a4_baselines_{a.tag}.json"
    _refuse_existing(out_path)
    files = sorted(glob.glob(str(RESULTS / "instances" / f"cc_{a.tag}_seed*.npz")),
                   key=lambda f: int(Path(f).stem.split("seed")[-1]))[:a.seeds]
    if not files:
        raise SystemExit(f"no dumps for tag {a.tag}")
    e1_path = RESULTS / f"cc_e1_joint_grid_{a.tag}.json"
    e1 = {r["seed"]: r for r in json.loads(e1_path.read_text(encoding="utf-8"))["per_seed"]}
    a1_path = Path(a.a1_json) if a.a1_json else RESULTS / f"cc_a1_fixed_sequence_{a.tag}.json"
    a1 = ({r["seed"]: r for r in json.loads(a1_path.read_text(encoding="utf-8"))["per_seed"]}
          if a1_path.exists() else None)
    print(f"A4-b baselines tag={a.tag} seeds={len(files)} R={a.R} "
          f"E1={e1_path.name} A1={a1_path.name if a1 else 'missing'}")

    per_seed = []
    for f in files:
        d = np.load(f)
        seed = int(d["seed"])
        row = analyse_seed(d, a.R, e1.get(seed), a1.get(seed) if a1 else None)
        per_seed.append(row)
        m = row["methods"]
        print(f"seed {seed:>2}  AS-95: shots {m['AS-VQC-95 (tau=0.5)']['mean_shots']:7.1f} "
              f"dis {m['AS-VQC-95 (tau=0.5)']['disagree_all']:.4f} | "
              f"CPres.05: shots {m['CP-ladder-res (dshot=0.05, stages=ours)']['mean_shots']:7.1f} "
              f"dis {m['CP-ladder-res (dshot=0.05, stages=ours)']['disagree_all']:.4f}")

    out = {"config": {"tag": a.tag, "R": a.R, "R_source": a.r_source, "n_seeds": len(files),
                      "streams": {"cal": "1000+seed", "test": "2000+seed (shared trajectory)",
                                  "asvqc_validation": "4000+seed", "shuffle": "5000+seed"},
                      "asvqc_stages": list(AS_STAGES), "asvqc_margin_stages": list(AS_MARGIN_STAGES),
                      "betas": list(BETAS), "our_stages": list(OUR_STAGES), "dshots": list(DSHOTS),
                      "n_shuffle": N_SHUFFLE, "b3_Ms": list(B3_MS), "b3_eps": list(B3_EPS),
                      "b3_delta_training_conditional": B3_DELTA_TC,
                      "e1_json": e1_path.name, "a1_json": a1_path.name if a1 else None},
           "deviations_from_asvqc": DEVIATIONS, "verified_author_code": VERIFIED_AUTHOR_CODE,
           "implementation_notes": IMPLEMENTATION_NOTES,
           "finite_sample_guarantee": GUARANTEE,
           "derived_singleton_bound_label": DERIVED_SINGLETON_BOUND, "provenance": _provenance(),
           "summary": summarise(per_seed), "per_seed": per_seed}
    _refuse_existing(out_path)
    out_path.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
