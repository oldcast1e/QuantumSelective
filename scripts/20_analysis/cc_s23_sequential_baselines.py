# -*- coding: utf-8 -*-
"""S23 - sequential-test baselines with finer stopping times (descriptive, reading rule computed mechanically).

Plan:  docs/03_protocols/06_audit_response_plan_v14.md section 2.4 and appendix A (final, SHA-256 recorded in D39)
Audit: docs/05_review/24_fable_audit_plan_v14.md (R4 to R7), docs/05_review/24b_fable_reaudit_plan_v14.md (B3, B5 to B8)

Policy families (all capped at 1024 shots). At every check time t of a family, with count k (or H) of class 1:
  accept and stop        if the lower end of the margin interval exceeds lambda (label below),
  defer and stop         if the upper end of the margin interval is below lambda,
  otherwise continue; unresolved after the last time (1024) -> defer, 1024 shots.
This is `cc_e2_heterogeneity.ladder_decide` with a general list of check times and k-indexed interval tables
(`stop_decide`). Families differ in check times, interval type and level; Q4a and Q4b additionally use the running
intersection of past intervals (appendix A, which takes precedence):
  Q0   CP ladder of the manuscript, times 64, 128, 256, 512, 1024, level delta_shot/5, ORIGINAL increments
       (64, 64, 128, 256, 512; `E2.ladder_sim`). Regression only.
  Q0p  the same five-stage CP ladder read from the shared 16-shot record (comparison base, "Q0'").
  Q1   CP, times 64, 96, 128, 192, 256, 384, 512, 768, 1024, level delta_shot/9.
  Q2   CP, times 64, 80, ..., 1024 (61 times), level delta_shot/61.
  Q3   beta-binomial mixture confidence sequence (Howard et al. 2021, Prop. 7) at level delta_shot, t* = 256, the 61
       times of Q2; interval = `cc_a5_theory_checks.cs_table(t, delta_shot, 256)` at that time, no intersection.
  Q4a  after Voracek (2024) Algorithm 1: times 16, 32, ..., 1008, 1024 (27, integer rule of appendix A, asserted),
       non-randomized two-sided CP at level 1 - eta_k with eta_k = 5 delta_shot / ((k + 4)(k + 5)), running intersection.
  Q4b  after Voracek (2024) Algorithm 2: times 16, 32, ..., 1024 (64), Krichevsky-Trofimov betting interval
       I = {p : log Q(H, t) - [H log p + (t - H) log(1 - p)] <= log(1 / delta_shot)}, running intersection.
  Running intersection (Q4a, Q4b): L = running max of lower ends, U = running min of upper ends, updated first at
  every check time; L > U -> defer and stop at that time (shots t, counted as "empty-intersection deferral"); accept /
  early defer only when L <= U; label = side of 1/2 on which [L, U] lies (1 if L > 1/2). Other families: label
  1{k/t >= 1/2}.

Shot records: per split ONE record of 64 increments of 16 shots, drawn in `ladder_sim` order (one increment for all
inputs, then the next) from default_rng(1000 + seed) (calibration) and default_rng(2000 + seed) (test), shared by
Q0p, Q1, Q2, Q3, Q4a, Q4b. Q0 uses the original increments from the same generators (fresh).

Certification (per family): comparison grid 28 lambda (E2.LAMBDA_GRID) x delta_shot {0.01, 0.05, 0.10} = 84
configurations, Bonferroni delta/84 via the unmodified `E2.certify`, alpha = 0.8 x dev error; the certified
configuration with the largest calibration acceptance is deployed on the test record.

Matched cost per family (plan 2.4 statistics, 2.1 definition): c_s = mean calibration shots of the family's deployed
configuration; pool = certified budgets of the nine (stored S11 `fixed9`) with M <= c_s plus the M* = floor(c_s)
fixed family (new `cc_s11_fine_fixed.fixed_record`, checked against the stored S11 record whenever M* equals the stored
M* or one of the nine). g_match^cal = cov_family - test coverage of the pool member with the largest `cal_accepted`
(ties -> smaller M; empty pool -> 0). Family not certified: pool = all certified budgets of the nine, value =
-(test coverage of the largest `cal_accepted`), 0 if none. The test-selected g_match (S11 rule) is computed alongside
and the run stops if g^cal < g anywhere.

Regressions (run before any new family is evaluated; any failure stops without output):
  * Q0 on the original increments: certified configuration, record (S11 LADDER_KEYS) and c_s equal the stored
    results/cc_s11_fine_fixed_<tag>.json per_seed[].ladder and c_s (1e-12); its test-selected g_match, pool,
    comparator and M* record equal the stored gains.g_match and M_star_record.
  * (ga) `stop_decide` on the original increments with the five CP tables (delta_shot/5) equals `E2.ladder_decide` in
    acceptance, label of accepted inputs and shots for all 84 configurations, on the calibration and test records.
  * (na) main tags: `stop_decide` with the five confidence-sequence tables (t* = 256) on the original increments,
    ladder-only grid (cc_risk_control.LAMBDA_GRID 20 x 3, Bonferroni delta/60) reproduces the stored
    results/cc_a5_theory_checks_ts.json cs.ladder.<tag>.per_seed.cs_t256[].best (lambda, dshot, m, test_cov,
    test_shots; plus alpha and n_certified) within 1e-12.
  * Exhaustive containment: k/t in every CP table used by Q0/Q0p, Q1, Q2, Q4a, in every confidence-sequence table of
    Q3, and H/t in every Q4b interval (also checked through the defining inequality).

Statistics per tag and family: certified seeds, test coverage (all-seed mean with 0 for an uncertified family, and the
certified-seed mean), mean test shots, paired differences against Q0p (coverage over all seeds, uncertified -> 0;
relative shot change shots_F / shots_Q0p - 1 on seeds where both are certified) with two-sided 95% t intervals
(`cc_s6_early_deferral.t_interval`), faithfulness events on accepted test inputs (`cc_s10_vq_ladder.faithfulness`:
margin <= lambda or label != 1{p_1 >= 1/2}) as a rate per test input and per accepted input, empty-intersection
deferrals per split at the deployed configuration, g_match^cal. The reading rule of plan 2.4 (branches ga / na / da)
is computed when both main tags have an output (the second main-tag run reads the first output).

Usage:  python scripts/20_analysis/cc_s23_sequential_baselines.py --tag sb_ts [--workers 4] [--regression-only]
Refuses to overwrite its output (exclusive create). CPU only (numpy / scipy), one BLAS thread per process. The worker
pool only splits independent seeds (each task builds its own generators); the numbers do not depend on the worker
count. Tag registration lives in the module-level dicts TAG_SEEDS, DATASET, MAIN_TAGS and A5_REGRESSION_TAGS so that a
thin runner can add a tag without editing this file.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse          # noqa: E402
import datetime as _dt   # noqa: E402
import hashlib           # noqa: E402
import json              # noqa: E402
import math              # noqa: E402
import platform          # noqa: E402
import re                # noqa: E402
import sys               # noqa: E402
import time              # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np       # noqa: E402
import scipy             # noqa: E402
from scipy.special import betaln, xlog1py, xlogy  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_e2_heterogeneity as E2                       # noqa: E402  (frozen)
import cc_risk_control as RC                           # noqa: E402  (frozen)
import cc_a5_theory_checks as A5                       # noqa: E402
import cc_s10_vq_ladder as S10                         # noqa: E402
import cc_s11_fine_fixed as S11                        # noqa: E402
import cc_s17_frontier_gap as S17                      # noqa: E402  (frozen_state)
from cc_s6_early_deferral import t_interval, describe  # noqa: E402  (frozen)

PLAN = "docs/03_protocols/06_audit_response_plan_v14.md section 2.4 and appendix A (S23)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v14.md"
PLAN_SHA256_D39 = "bf9086b340f24971d1a17ad3c22854952034e120c660aeb65af67ca68aa87eaf"
AUDITS_REL = ("docs/05_review/24_fable_audit_plan_v14.md", "docs/05_review/24b_fable_reaudit_plan_v14.md")
SOURCE_REL = "docs/02_evidence/38_citations_r4_v01.md"

# ---- tag registration (a thin runner may add entries; nothing else needs to change) --------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb"}
MAIN_TAGS = ("q12_ts", "sb_ts")                         # the reading rule uses these two
A5_REGRESSION_TAGS = ("q12_ts", "sb_ts")               # regression (na) is required for these tags
A5_FILE = "cc_a5_theory_checks_ts.json"

# ---- fixed definitions -------------------------------------------------------------------------------------------
STEP = 16
N_INC = 64
T_MAX = 1024
assert STEP * N_INC == T_MAX == RC.MMAX
TIMES_LADDER = [64, 128, 256, 512, 1024]
assert TIMES_LADDER == list(RC.STAGES)
TIMES_Q1 = [64, 96, 128, 192, 256, 384, 512, 768, 1024]
TIMES_Q2 = list(range(64, T_MAX + 1, STEP))             # 61 times
TIMES_Q4B = list(range(STEP, T_MAX + 1, STEP))          # 64 times
Q4A_TIMES_APPENDIX = [16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 208, 240, 272, 304, 336, 384, 432, 480, 528,
                      592, 656, 736, 816, 912, 1008, 1024]
CS_TSTAR = 256
KT_WIDTH = 1e-12
DSHOTS = [float(x) for x in RC.DSHOT_GRID]
STORED_TOL = 1e-12
COV_TOL = -0.005                                       # reading rule: lower end of the coverage interval above this
BASE = "Q0p"
COMPARED = ("Q1", "Q2", "Q3", "Q4a", "Q4b")            # "Q1~Q3(Q4)" of the reading rule (appendix A last line)
FAMILIES = (BASE,) + COMPARED                          # evaluated on the shared 16-shot record
FAMILY_TEXT = {
    "Q0": "CP ladder 64..1024 (5 stages), delta_shot/5, original increments (regression only)",
    "Q0p": "CP ladder 64..1024 (5 stages), delta_shot/5, re-drawn as 16-shot increments (comparison base Q0')",
    "Q1": "CP, 9 times (64, 96, 128, 192, 256, 384, 512, 768, 1024), delta_shot/9",
    "Q2": "CP, 61 times (64, 80, ..., 1024), delta_shot/61",
    "Q3": "beta-binomial mixture confidence sequence (Howard et al. 2021, Prop. 7), delta_shot, t* = 256, 61 times, "
          "no intersection",
    "Q4a": "after Voracek (2024) Alg. 1: union-bound confidence sequence, 27 geometric times from 16, non-randomized "
           "two-sided CP at eta_k = 5 delta_shot / ((k+4)(k+5)), running intersection",
    "Q4b": "after Voracek (2024) Alg. 2: Krichevsky-Trofimov betting confidence sequence, 64 times (16, ..., 1024), "
           "threshold log(1/delta_shot), running intersection",
}
PLAN_MODULES = ("cc_s6_early_deferral.py", "cc_e2_heterogeneity.py", "cc_risk_control.py", "cc_a2_real_task_gain.py",
                "cc_a5_theory_checks.py", "cc_s10_vq_ladder.py", "cc_s11_fine_fixed.py", "cc_s17_frontier_gap.py")


# ------------------------------------------------------------------------------------- check-time schedules
def q4a_times_from_rule(t_first: int = STEP, t_max: int = T_MAX) -> list:
    """Appendix A: t_1 = 16; t_{k+1} = the smallest multiple of 16 with 10 t_{k+1} >= 11 t_k and t_{k+1} > t_k (integer
    arithmetic); once the rule passes 1024 the last time is 1024."""
    ts = [int(t_first)]
    while ts[-1] < t_max:
        t = ts[-1]
        m = max(-(-11 * t // (10 * STEP)), t // STEP + 1)   # ceil(11 t / 160) and > t / 16
        nxt = STEP * m
        assert 10 * nxt >= 11 * t and nxt > t and nxt % STEP == 0
        ts.append(min(nxt, t_max))
    return ts


assert q4a_times_from_rule() == Q4A_TIMES_APPENDIX, "Q4a check times differ from appendix A"


def q4a_eta(k: int, dshot: float) -> float:
    """eta_k = 5 delta_shot / ((k + 4)(k + 5)), k = 1, 2, ..."""
    return 5.0 * dshot / ((k + 4) * (k + 5))


def q4a_eta_sum_fraction(n: int = len(Q4A_TIMES_APPENDIX)) -> Fraction:
    """sum_{k=1}^{n} 5 / ((k + 4)(k + 5)) as an exact fraction (times delta_shot)."""
    return sum((Fraction(5, (k + 4) * (k + 5)) for k in range(1, n + 1)), Fraction(0))


def family_times(F: str) -> list:
    return {"Q0": TIMES_LADDER, "Q0p": TIMES_LADDER, "Q1": TIMES_Q1, "Q2": TIMES_Q2, "Q3": TIMES_Q2,
            "Q4a": Q4A_TIMES_APPENDIX, "Q4b": TIMES_Q4B}[F]


INTERSECT = {"Q0": False, "Q0p": False, "Q1": False, "Q2": False, "Q3": False, "Q4a": True, "Q4b": True}


def family_level(F: str, dshot: float, k_index: int) -> float:
    """Per-time level (k_index = 1, 2, ... is the position of the time in the family's list)."""
    if F in ("Q0", "Q0p"):
        return dshot / len(TIMES_LADDER)
    if F == "Q1":
        return dshot / len(TIMES_Q1)
    if F == "Q2":
        return dshot / len(TIMES_Q2)
    if F == "Q4a":
        return q4a_eta(k_index, dshot)
    return dshot                                          # Q3, Q4b: one time-uniform sequence at delta_shot


# ------------------------------------------------------------------------------------- interval tables
def cp_table(t: int, eta: float) -> dict:
    k = np.arange(t + 1, dtype=float)
    lo, hi = RC.cp_bounds(k, t, eta)
    und, ove = RC.margin_interval(lo, hi)
    return {"lo": np.asarray(lo, float), "hi": np.asarray(hi, float), "und": und, "ove": ove}


def _cs_task(args):
    t, dsh = args
    t0 = time.time()
    tb = A5.cs_table(int(t), float(dsh), CS_TSTAR)
    lo, hi = np.asarray(tb["lo"], float), np.asarray(tb["hi"], float)
    und, ove = RC.margin_interval(lo, hi)
    return {"t": int(t), "dshot": float(dsh), "lo": lo, "hi": hi, "und": und, "ove": ove,
            "max_segments": int(tb["n_segments"].max()), "n_k_multi_segment": int(np.sum(tb["n_segments"] > 1)),
            "cs_table_contain_violations": int(tb["contain_violations"]), "sec": round(time.time() - t0, 2)}


def kt_logq(t: int):
    H = np.arange(t + 1, dtype=float)
    return betaln(H + 0.5, t - H + 0.5) - betaln(0.5, 0.5)


def kt_inside(p, H, t: int, logq, dshot: float):
    """p in I(H, t): log Q(H, t) - [H log p + (t - H) log(1 - p)] <= log(1 / delta_shot), with 0 log 0 = 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = xlogy(H, p) + xlog1py(t - H, -p)
        return (logq - logp) <= math.log(1.0 / dshot)


def kt_table(t: int, dshot: float, width: float = KT_WIDTH) -> dict:
    """Appendix A (B7): H = 0 -> lower end 0, H = t -> upper end 1; other ends by bisection on [0, H/t] and [H/t, 1] to
    width <= 1e-12, taking the end OUTSIDE I (widening). Returns lo, hi, und, ove and bisection diagnostics."""
    H = np.arange(t + 1, dtype=float)
    logq = kt_logq(t)
    phat = H / t
    lo, hi = np.zeros(t + 1), np.ones(t + 1)
    iters = {}
    for side in ("lo", "hi"):
        mask = H >= 1 if side == "lo" else H <= t - 1
        out_ = np.where(mask, 0.0 if side == "lo" else 1.0, phat)       # outside I (f = -inf there)
        in_ = phat.copy()                                                # inside I
        if np.any(kt_inside(out_[mask], H[mask], t, logq[mask], dshot)):
            raise SystemExit(f"KT bisection start not outside I at t={t}")
        it = 0
        while True:
            act = mask & (np.abs(in_ - out_) > width)
            if not act.any():
                break
            mid = 0.5 * (in_ + out_)
            ins = kt_inside(mid, H, t, logq, dshot)
            in_ = np.where(act & ins, mid, in_)
            out_ = np.where(act & ~ins, mid, out_)
            it += 1
            if it > 200:
                raise SystemExit(f"KT bisection did not converge at t={t}")
        if side == "lo":
            lo[mask] = out_[mask]
        else:
            hi[mask] = out_[mask]
        iters[side] = it
    und, ove = RC.margin_interval(lo, hi)
    return {"lo": lo, "hi": hi, "und": und, "ove": ove, "bisection_iterations": iters}


def build_tables(workers: int = 4, log=print) -> dict:
    """tables[F] = {"times", "intersect", "by_dsh": {dshot: {"lo", "hi", "und", "ove", "level"} (lists over times)},
    "diag"}. Q0 shares Q0p's tables. Confidence-sequence tables (the slow part) are built in a process pool."""
    t0 = time.time()
    tables = {}
    for F in ("Q0p", "Q1", "Q2", "Q4a"):
        times = family_times(F)
        by = {}
        for dsh in DSHOTS:
            levels = [family_level(F, dsh, i + 1) for i in range(len(times))]
            tabs = [cp_table(t, eta) for t, eta in zip(times, levels)]
            by[dsh] = {k: [tb[k] for tb in tabs] for k in ("lo", "hi", "und", "ove")}
            by[dsh]["level"] = levels
        tables[F] = {"times": list(times), "intersect": INTERSECT[F], "by_dsh": by, "kind": "cp"}
    log(f"  CP tables (Q0p, Q1, Q2, Q4a) built ({time.time() - t0:.0f}s)")
    jobs = [(t, dsh) for dsh in DSHOTS for t in TIMES_Q2]
    res = {}
    if workers <= 1:
        for j in jobs:
            r = _cs_task(j)
            res[(r["t"], r["dshot"])] = r
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_cs_task, sorted(jobs, key=lambda j: -j[0]), chunksize=1):
                res[(r["t"], r["dshot"])] = r
    by, diag = {}, []
    for dsh in DSHOTS:
        rs = [res[(t, dsh)] for t in TIMES_Q2]
        by[dsh] = {k: [r[k] for r in rs] for k in ("lo", "hi", "und", "ove")}
        by[dsh]["level"] = [dsh] * len(TIMES_Q2)
        diag += [{kk: r[kk] for kk in ("t", "dshot", "max_segments", "n_k_multi_segment",
                                       "cs_table_contain_violations", "sec")} for r in rs]
    tables["Q3"] = {"times": list(TIMES_Q2), "intersect": False, "by_dsh": by, "kind": "cs", "diag": diag,
                    "tstar": CS_TSTAR, "grid_n": A5.CS_GRID_N}
    log(f"  confidence-sequence tables (Q3, t*={CS_TSTAR}, {len(jobs)} tables) built ({time.time() - t0:.0f}s)")
    by, diag = {}, []
    for dsh in DSHOTS:
        tabs = [kt_table(t, dsh) for t in TIMES_Q4B]
        by[dsh] = {k: [tb[k] for tb in tabs] for k in ("lo", "hi", "und", "ove")}
        by[dsh]["level"] = [dsh] * len(TIMES_Q4B)
        diag.append({"dshot": dsh, "max_bisection_iterations": max(max(tb["bisection_iterations"].values())
                                                                      for tb in tabs)})
    tables["Q4b"] = {"times": list(TIMES_Q4B), "intersect": True, "by_dsh": by, "kind": "kt", "diag": diag,
                     "threshold": "log(1/delta_shot)", "bisection_width": KT_WIDTH}
    log(f"  KT betting tables (Q4b) built ({time.time() - t0:.0f}s)")
    tables["Q0"] = tables["Q0p"]
    return tables


def containment(tables: dict) -> dict:
    """Exhaustive: lo <= k/t <= hi for every (t, k, level) of every table used; for Q4b also H/t in I through the
    defining inequality. Raises SystemExit on any violation."""
    out, bad = {}, []
    for F in ("Q0p", "Q1", "Q2", "Q3", "Q4a", "Q4b"):
        T = tables[F]
        n = viol = 0
        n_ineq_viol = 0
        gap_lo = gap_hi = np.inf
        for dsh in DSHOTS:
            for s, t in enumerate(T["times"]):
                lo, hi = T["by_dsh"][dsh]["lo"][s], T["by_dsh"][dsh]["hi"][s]
                if len(lo) != t + 1 or len(hi) != t + 1:
                    bad.append(f"{F} t={t} dshot={dsh}: table length {len(lo)}")
                kk = np.arange(t + 1) / t
                v = (kk < lo) | (kk > hi) | ~np.isfinite(lo) | ~np.isfinite(hi)
                n += t + 1
                viol += int(v.sum())
                gap_lo = min(gap_lo, float(np.min((kk - lo)[1:])))      # k >= 1
                gap_hi = min(gap_hi, float(np.min((hi - kk)[:-1])))     # k <= t - 1
                if F == "Q4b":
                    H = np.arange(t + 1, dtype=float)
                    n_ineq_viol += int((~kt_inside(kk, H, t, kt_logq(t), dsh)).sum())
        out[F] = {"n_times": len(T["times"]), "n_levels": len(DSHOTS), "n_cases": n, "violations": viol,
                  "min_gap_k_over_t_minus_lower_k_ge_1": gap_lo, "min_gap_upper_minus_k_over_t_k_le_t_minus_1": gap_hi}
        if F == "Q4b":
            out[F]["violations_defining_inequality_at_H_over_t"] = n_ineq_viol
            viol += n_ineq_viol
        if viol:
            bad.append(f"{F}: {viol} containment violations")
    if bad:
        raise SystemExit("CONTAINMENT FAILED (no output written): " + "; ".join(bad[:6]))
    out["new_cp_cases_Q1_Q2"] = out["Q1"]["n_cases"] + out["Q2"]["n_cases"]
    out["note"] = ("Q0p uses the (M, k, delta_shot/5) CP cases already among the 17,901 of the stored A5 exhaustive check; "
                   "Q4a counts its per-time CP tables (the running intersection is not required to contain k/t)")
    return out


# ------------------------------------------------------------------------------------- shot records and decisions
def grid16_record(p1, rng) -> np.ndarray:
    """64 cumulative counts (16-shot increments), `ladder_sim` order: row j holds the count at t = 16 (j + 1)."""
    p1 = np.asarray(p1, float)
    out = np.empty((N_INC, len(p1)))
    cum = np.zeros(len(p1))
    for j in range(N_INC):
        cum = cum + rng.binomial(STEP, p1)
        out[j] = cum
    return out


def counts_at(rec16: np.ndarray, times) -> list:
    return [rec16[t // STEP - 1] for t in times]


def build_mats(times, tab: dict, counts: list, intersect: bool) -> dict:
    """Per check time: margin bounds (und, ove), label, and (intersection families) the empty-intersection flag."""
    S = len(times)
    assert S == len(counts) == len(tab["und"])
    if not intersect:
        und = np.stack([tab["und"][s][counts[s].astype(np.int64)] for s in range(S)])
        ove = np.stack([tab["ove"][s][counts[s].astype(np.int64)] for s in range(S)])
        lab = np.stack([(counts[s] / times[s] >= 0.5).astype(np.int8) for s in range(S)])
        return {"times": list(times), "und": und, "ove": ove, "lab": lab, "empty": None}
    lo = np.stack([tab["lo"][s][counts[s].astype(np.int64)] for s in range(S)])
    hi = np.stack([tab["hi"][s][counts[s].astype(np.int64)] for s in range(S)])
    L = np.maximum.accumulate(lo, axis=0)
    U = np.minimum.accumulate(hi, axis=0)
    empty = L > U
    und, ove = RC.margin_interval(L, U)
    lab = (L > 0.5).astype(np.int8)                      # side of 1/2 of [L, U] (used only when accepted)
    return {"times": list(times), "und": und, "ove": ove, "lab": lab, "empty": empty, "L": L, "U": U}


def stop_decide(m: dict, lam: float):
    """`E2.ladder_decide` with general check times and precomputed bounds. Returns (accept, label, shots, empty_stop).
    Intersection families: an empty [L, U] at a time defers and stops there before accept / defer are evaluated."""
    times, und, ove, lab, empty = m["times"], m["und"], m["ove"], m["lab"], m["empty"]
    n = und.shape[1]
    acc = np.zeros(n, bool)
    pred = np.zeros(n, np.int8)
    shots = np.full(n, float(T_MAX))
    done = np.zeros(n, bool)
    emp = np.zeros(n, bool)
    for s, t in enumerate(times):
        if empty is not None:
            e = (~done) & empty[s]
            if e.any():
                acc[e] = False
                shots[e] = t
                done[e] = True
                emp[e] = True
        a = (~done) & (und[s] > lam)
        d = (~done) & (ove[s] < lam)
        for mask, v in ((a, True), (d, False)):
            if mask.any():
                acc[mask] = v
                if v:
                    pred[mask] = lab[s][mask]
                shots[mask] = t
                done[mask] = True
    acc[~done] = False
    return acc, pred, shots, emp


def family_mats(tables: dict, F: str, rec) -> dict:
    """{dshot: mats} of family F on a record (rec16 array, or the list of five original-increment counts for Q0)."""
    T = tables[F]
    counts = rec if isinstance(rec, list) else counts_at(rec, T["times"])
    return {dsh: build_mats(T["times"], T["by_dsh"][dsh], counts, T["intersect"]) for dsh in DSHOTS}


def certify_grid(decide, y, alpha: float, lam_grid, dshot_grid, level: float):
    """E2.certify's loop (dshot outer, lambda inner, strictly larger acceptance wins) on another grid / level.
    Returns (best (m, lam, dsh) or None, number of certified configurations)."""
    from scipy.stats import binom
    best, n_cert = None, 0
    for dsh in dshot_grid:
        for lam in lam_grid:
            acc, pred = decide(lam, dsh)
            m = int(acc.sum())
            if m == 0:
                continue
            k = int((pred[acc] != y[acc]).sum())
            if binom.cdf(k, m, alpha) <= level:
                n_cert += 1
                if best is None or m > best[0]:
                    best = (m, lam, dsh)
    return best, n_cert


def deploy_record(b, mc: dict, mt: dict, yt, p1t, alpha: float, n_cal: int) -> dict:
    if b is None:
        return {"certified": False}
    lam, dsh = float(b[1]), float(b[2])
    ac_c, _pc, sh_c, emp_c = stop_decide(mc[b[2]], b[1])
    if int(ac_c.sum()) != int(b[0]):
        raise SystemExit("internal: calibration acceptance differs from E2.certify")
    ac, pr, sh, emp_t = stop_decide(mt[b[2]], b[1])
    risk = float((pr[ac] != yt[ac]).mean()) if ac.any() else 0.0
    fa = S10.faithfulness(ac, pr, p1t, lam)
    n_t = len(yt)
    fa["n_test"] = n_t
    fa["rate_iii_per_test_input"] = fa["n_iii"] / n_t
    fa["rate_iii_per_accepted"] = fa.pop("rate_iii")
    return {"certified": True, "lambda": lam, "dshot": dsh, "cal_accepted": int(b[0]), "cal_cov": int(b[0]) / n_cal,
            "c_s": float(sh_c.mean()), "test_cov": float(ac.mean()), "test_shots": float(sh.mean()),
            "test_risk": risk, "test_risk_held": bool(risk <= alpha),
            "frac_test_stopped_before_1024": float((sh < T_MAX).mean()),
            "n_test_early_deferral": int(((~ac) & (sh < T_MAX)).sum()),
            "n_empty_intersection_deferred": {"cal": int(emp_c.sum()), "test": int(emp_t.sum())},
            "faithfulness": fa}


# ------------------------------------------------------------------------------------- matched cost (plan 2.1 / 2.4)
def pick(pool: dict, key: str):
    """Pool member {M: record} with the largest `key`; ties -> the smallest M; empty -> None."""
    if not pool:
        return None
    best = max(v[key] for v in pool.values())
    return min(M for M, v in pool.items() if v[key] == best)


def matched_cost(rec: dict, stored_row: dict, star_fn, where: str) -> dict:
    """g_match^cal (comparator by cal_accepted) and the test-selected g_match (S11 rule) of one family at one seed.
    star_fn(M) returns the newly certified fixed record of budget M (cached by the caller)."""
    fixed9 = stored_row["fixed9"]
    cert9 = {int(M): v for M, v in fixed9.items() if v["certified"]}
    out = {"c_s": rec.get("c_s"), "M_star": None, "M_star_record": None, "M_star_checked_against": []}
    if rec["certified"]:
        c_s = rec["c_s"]
        m_star = int(math.floor(c_s))
        star = star_fn(m_star)
        if str(m_star) in fixed9:
            bad = S11.compare_record(star, fixed9[str(m_star)], S11.FIXED_KEYS, STORED_TOL, f"{where} M*={m_star}")
            if bad:
                raise SystemExit("REGRESSION FAILED: M* family differs from the stored S11 fixed9 record: " + "; ".join(bad))
            out["M_star_checked_against"].append(f"stored fixed9[{m_star}]")
        if stored_row.get("M_star") is not None and m_star == int(stored_row["M_star"]):
            bad = S11.compare_record(star, stored_row["M_star_record"], S11.FIXED_KEYS, STORED_TOL,
                                     f"{where} M*={m_star}")
            if bad:
                raise SystemExit("REGRESSION FAILED: M* family differs from the stored S11 M_star_record: "
                                 + "; ".join(bad))
            out["M_star_checked_against"].append("stored M_star_record")
        pool = {M: v for M, v in cert9.items() if M <= c_s}
        if star["certified"]:
            pool[m_star] = star                          # counted once when M* is one of the nine
        out.update({"M_star": m_star, "M_star_record": star})
        cov = rec["test_cov"]
        cc, ct = pick(pool, "cal_accepted"), pick(pool, "test_cov")
        g_cal = cov - (pool[cc]["test_cov"] if cc is not None else 0.0)
        g_test = cov - (pool[ct]["test_cov"] if ct is not None else 0.0)
    else:
        pool = cert9
        cc, ct = pick(pool, "cal_accepted"), pick(pool, "test_cov")
        vc = pool[cc]["test_cov"] if cc is not None else 0.0
        vt = pool[ct]["test_cov"] if ct is not None else 0.0
        g_cal = 0.0 if vc == 0 else -float(vc)
        g_test = 0.0 if vt == 0 else -float(vt)
    if g_cal < g_test:
        raise SystemExit(f"STOP (no output written): g_match^cal < g_match at {where}")
    out.update({"pool": sorted(pool), "comparator_cal": cc,
                "comparator_cal_cov": pool[cc]["test_cov"] if cc is not None else None,
                "comparator_cal_cal_accepted": pool[cc]["cal_accepted"] if cc is not None else None,
                "g_match_cal": float(g_cal), "comparator_test": ct,
                "comparator_test_cov": pool[ct]["test_cov"] if ct is not None else None,
                "g_match_test": float(g_test), "same_comparator": bool(cc == ct)})
    return out


# ------------------------------------------------------------------------------------- worker tasks
_TABLES = None


def _init_worker(tables):
    global _TABLES
    _TABLES = tables


def _seed_data(t: dict):
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    pd_, pc, pt = d["p_exact_dev"], d["p_exact_cal"], d["p_exact_test"]
    yd, yc, yt = d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int)
    alpha = S11.A2.ALPHA_SCALE * float((pd_.argmax(1) != yd).mean())
    return seed, pc, pt, yc, yt, alpha


def _star_cache(pc, pt, yc, yt, seed, alpha):
    cache = {}

    def star_fn(M):
        if M not in cache:
            cache[M] = S11.fixed_record(pc, pt, yc, yt, int(M), seed, alpha)
        return cache[M]
    return star_fn


def regression_task(t: dict) -> dict:
    """Phase 1 (no new family): Q0 on the original increments, check (ga) on all 84 configurations and both splits,
    check (na) when requested, Q0 matched cost, and the 16-shot vs original-increment record comparison."""
    tables = _TABLES
    seed, pc, pt, yc, yt, alpha = _seed_data(t)
    trc = E2.ladder_sim(pc, np.random.default_rng(1000 + seed))
    trt = E2.ladder_sim(pt, np.random.default_rng(2000 + seed))
    mc, mt = family_mats(tables, "Q0", trc), family_mats(tables, "Q0", trt)
    n_cmp = n_bad = 0
    for dsh in RC.DSHOT_GRID:
        for lam in E2.LAMBDA_GRID:
            for traj, m in ((trc, mc), (trt, mt)):
                a1, p1, s1 = E2.ladder_decide(traj, lam, dsh)
                a2, p2, s2, _e = stop_decide(m[float(dsh)], lam)
                n_cmp += 1
                if not (np.array_equal(a1, a2) and np.array_equal(p1[a1], p2[a2]) and np.array_equal(s1, s2)):
                    n_bad += 1
    b = E2.certify(lambda lam, dsh: stop_decide(mc[float(dsh)], lam)[:2], yc, alpha)
    q0 = deploy_record(b, mc, mt, yt, pt[:, 1], alpha, len(yc))
    star_fn = _star_cache(pc, pt, yc, yt, seed, alpha)
    q0["matched"] = matched_cost(q0, t["stored_s11"], star_fn, f"seed {seed} Q0")
    out = {"seed": seed, "alpha": alpha, "n_cal": int(len(yc)), "n_test": int(len(yt)), "Q0": q0,
           "ga": {"n_comparisons": n_cmp, "n_mismatch": n_bad}}
    if t["check_na"]:
        q3 = tables["Q3"]
        idx = [q3["times"].index(x) for x in TIMES_LADDER]
        sub = {"times": list(TIMES_LADDER), "intersect": False,
               "by_dsh": {dsh: {k: [q3["by_dsh"][dsh][k][i] for i in idx] for k in ("lo", "hi", "und", "ove")}
                          for dsh in DSHOTS}}
        nc = {dsh: build_mats(TIMES_LADDER, sub["by_dsh"][dsh], trc, False) for dsh in DSHOTS}
        nt = {dsh: build_mats(TIMES_LADDER, sub["by_dsh"][dsh], trt, False) for dsh in DSHOTS}
        best, n_cert = certify_grid(lambda lam, dsh: stop_decide(nc[float(dsh)], lam)[:2], yc, alpha,
                                    RC.LAMBDA_GRID, RC.DSHOT_GRID, RC.DELTA_FWER / RC.L_GRID)
        na = {"alpha": alpha, "n_certified": n_cert, "best": None}
        if best is not None:
            ac_c, _p, sh_c, _e = stop_decide(nc[float(best[2])], best[1])
            ac, pr, sh, _e = stop_decide(nt[float(best[2])], best[1])
            na["best"] = {"lambda": float(best[1]), "dshot": float(best[2]), "m": int(best[0]),
                          "cal_shots": float(sh_c.mean()), "test_cov": float(ac.mean()),
                          "test_shots": float(sh.mean()),
                          "test_risk": float((pr[ac] != yt[ac]).mean()) if ac.any() else None}
        out["na"] = na
    rec16 = grid16_record(pc[:, 1], np.random.default_rng(1000 + seed))
    diff = [int(np.sum(rec16[tt // STEP - 1] != trc[i])) for i, tt in enumerate(TIMES_LADDER)]
    out["record16_vs_original_cal"] = {"n_inputs_differing_by_stage": dict(zip(map(str, TIMES_LADDER), diff)),
                                       "bitwise_equal": bool(sum(diff) == 0)}
    return out


def family_task(t: dict) -> dict:
    """Phase 2: Q0p, Q1, Q2, Q3, Q4a, Q4b on the shared 16-shot records of one seed."""
    tables = _TABLES
    seed, pc, pt, yc, yt, alpha = _seed_data(t)
    rc = grid16_record(pc[:, 1], np.random.default_rng(1000 + seed))
    rt = grid16_record(pt[:, 1], np.random.default_rng(2000 + seed))
    star_fn = _star_cache(pc, pt, yc, yt, seed, alpha)
    fams = {}
    for F in FAMILIES:
        mc, mt = family_mats(tables, F, rc), family_mats(tables, F, rt)
        b = E2.certify(lambda lam, dsh: stop_decide(mc[float(dsh)], lam)[:2], yc, alpha)
        if b is not None:
            b = (b[0], b[1], float(b[2]))
        rec = deploy_record(b, mc, mt, yt, pt[:, 1], alpha, len(yc))
        rec["matched"] = matched_cost(rec, t["stored_s11"], star_fn, f"seed {seed} {F}")
        fams[F] = rec
        del mc, mt
    return {"seed": seed, "alpha": alpha, "n_cal": int(len(yc)), "n_test": int(len(yt)), "families": fams}


def run_pool(fn, tasks: list, workers: int, tables: dict, label: str, log) -> dict:
    res, t0 = {}, time.time()
    if workers <= 1:
        _init_worker(tables)
        for i, t in enumerate(tasks, 1):
            res[t["seed"]] = fn(t)
            log(f"  {label}: seed {t['seed']} done ({i}/{len(tasks)}, {time.time() - t0:.0f}s)")
        return res
    ex = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(tables,))
    try:
        futs = {ex.submit(fn, t): t for t in tasks}
        for i, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            res[t["seed"]] = f.result()
            log(f"  {label}: seed {t['seed']} done ({i}/{len(tasks)}, {time.time() - t0:.0f}s)")
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    return res


# ------------------------------------------------------------------------------------- regression comparison
def check_regression(tag: str, seeds: list, ph1: dict, stored_s11: dict, stored_a5) -> dict:
    bad, n_rec, mx = [], 0, 0.0

    def num(a, b, path):
        nonlocal mx
        if a is None or b is None:
            if a is not b:
                bad.append(f"{path}: {a} vs {b}")
            return
        dif = abs(float(a) - float(b))
        mx = max(mx, dif)
        if dif > STORED_TOL:
            bad.append(f"{path}: {a} vs {b}")

    ga_cmp = ga_bad = 0
    n_star_checked = 0
    for s in seeds:
        r, st = ph1[s], stored_s11[s]
        num(r["alpha"], st["alpha"], f"seed {s} alpha")
        q0 = r["Q0"]
        bad += [f"seed {s}: {x}" for x in S11.compare_record({k: v for k, v in q0.items() if k in S11.LADDER_KEYS},
                                                             st["ladder"], S11.LADDER_KEYS, STORED_TOL, "Q0 vs S11 ladder")]
        for k in S11.LADDER_KEYS:
            if k in q0 and k in st["ladder"] and not isinstance(q0[k], bool):
                mx = max(mx, abs(float(q0[k]) - float(st["ladder"][k])))
        num(q0.get("c_s"), st["c_s_ladder_cal_shots"], f"seed {s} c_s")
        n_rec += 1
        gm, sg = q0["matched"], st["gains"]["g_match"]
        num(gm["g_match_test"], sg["g"], f"seed {s} g_match (test-selected) vs S11")
        if list(gm["pool"]) != list(sg["pool"]) or gm["comparator_test"] != sg["comparator"]:
            bad.append(f"seed {s}: Q0 pool / comparator {gm['pool']} {gm['comparator_test']} vs S11 "
                       f"{sg['pool']} {sg['comparator']}")
        num(gm["comparator_test_cov"], sg["comparator_cov"], f"seed {s} comparator_cov")
        if q0["certified"]:
            if gm["M_star"] != st["M_star"]:
                bad.append(f"seed {s}: Q0 M* {gm['M_star']} vs S11 {st['M_star']}")
            elif "stored M_star_record" in gm["M_star_checked_against"]:
                n_star_checked += 1
        ga_cmp += r["ga"]["n_comparisons"]
        ga_bad += r["ga"]["n_mismatch"]
    if ga_bad:
        bad.append(f"(ga): {ga_bad} of {ga_cmp} (configuration, split) decisions differ from E2.ladder_decide")
    out = {"Q0_vs_stored_S11": {"compared": "per seed: ladder record (S11 LADDER_KEYS), alpha, c_s, test-selected "
                                            "g_match (g, pool, comparator, comparator_cov) and M* record against "
                                            "results/cc_s11_fine_fixed_<tag>.json", "n_seeds": len(seeds),
                                "n_M_star_records_equal_stored": n_star_checked, "max_abs_diff_numeric": mx,
                                "tolerance": STORED_TOL},
           "ga_stop_decide_equals_E2_ladder_decide": {"n_comparisons": ga_cmp, "n_mismatch": ga_bad,
                                                      "configurations": len(E2.LAMBDA_GRID) * len(RC.DSHOT_GRID),
                                                      "splits": ["cal", "test"],
                                                      "compared": "acceptance, label of accepted inputs, shots"}}
    if stored_a5 is not None:
        mx_na, n_na = 0.0, 0
        for s in seeds:
            ours, ref = ph1[s]["na"], stored_a5[s]
            n_na += 1
            if (ours["best"] is None) != (ref["best"] is None):
                bad.append(f"(na) seed {s}: certified {ours['best'] is not None} vs stored {ref['best'] is not None}")
                continue
            for k in ("alpha", "n_certified"):
                if abs(float(ours[k]) - float(ref[k])) > STORED_TOL:
                    bad.append(f"(na) seed {s} {k}: {ours[k]} vs {ref[k]}")
            if ours["best"] is not None:
                for k in ("lambda", "dshot", "m", "test_cov", "test_shots", "cal_shots"):
                    dif = abs(float(ours["best"][k]) - float(ref["best"][k]))
                    mx_na = max(mx_na, dif)
                    if dif > STORED_TOL:
                        bad.append(f"(na) seed {s} {k}: {ours['best'][k]} vs {ref['best'][k]}")
        out["na_cs_ladder_equals_stored_A5"] = {
            "compared": f"results/{A5_FILE} cs.ladder.<tag>.per_seed.cs_t256[].best (lambda, dshot, m, test_cov, "
                        "test_shots, cal_shots) plus alpha and n_certified",
            "n_seeds": n_na, "max_abs_diff_best": mx_na, "tolerance": STORED_TOL}
    else:
        out["na_cs_ladder_equals_stored_A5"] = {"status": f"not applicable: tag {tag} has no stored A5 cs ladder"}
    if bad:
        raise SystemExit("REGRESSION FAILED (no output written): " + " | ".join(bad[:8])
                         + (f" | ... {len(bad)} failures in all" if len(bad) > 8 else ""))
    for v in out.values():
        if isinstance(v, dict) and "status" not in v:
            v["pass"] = True
    diffs = [sum(ph1[s]["record16_vs_original_cal"]["n_inputs_differing_by_stage"].values()) for s in seeds]
    out["record16_vs_original_increments"] = {
        "bitwise_equal_all_seeds": bool(all(ph1[s]["record16_vs_original_cal"]["bitwise_equal"] for s in seeds)),
        "n_seeds_differing": int(sum(d > 0 for d in diffs)),
        "note": "calibration record; when not bitwise equal, Q0 (original increments) is used only for the regression "
                "and Q0p (re-drawn as 16-shot increments) is the comparison base (plan 2.4)"}
    return out


# ------------------------------------------------------------------------------------- summaries
def interval_side(ci):
    if ci is None:
        return None
    if ci[0] > 0:
        return "above"
    if ci[1] < 0:
        return "below"
    return "contains_0"


def summ(x) -> dict:
    x = [float(v) for v in x]
    if not x:
        return {"n": 0, "mean": None, "sd": None, "ci95_t": None, "df": None}
    ti = t_interval(np.asarray(x))
    return {"n": len(x), "mean": ti["mean"], "sd": ti["sd"], "ci95_t": ti["ci95_t"], "df": ti["df"],
            **describe(np.asarray(x))}


def summarise_family(rows: list, F: str) -> dict:
    recs = [r["families"][F] if F != "Q0" else r["Q0"] for r in rows]
    cert = [x for x in recs if x["certified"]]
    out = {"n_seeds": len(recs), "n_certified": len(cert),
           "mean_test_cov_all_seeds_uncertified_as_0": float(np.mean([x["test_cov"] if x["certified"] else 0.0
                                                                      for x in recs])),
           "mean_test_cov_certified": float(np.mean([x["test_cov"] for x in cert])) if cert else None,
           "mean_test_shots_certified": float(np.mean([x["test_shots"] for x in cert])) if cert else None,
           "mean_cal_shots_c_s_certified": float(np.mean([x["c_s"] for x in cert])) if cert else None,
           "mean_test_risk_certified": float(np.mean([x["test_risk"] for x in cert])) if cert else None,
           "n_test_risk_above_alpha": int(sum(not x["test_risk_held"] for x in cert)),
           "deployed_dshot_counts": {str(d): int(sum(x["dshot"] == d for x in cert)) for d in DSHOTS}}
    if cert:
        n_iii = sum(x["faithfulness"]["n_iii"] for x in cert)
        n_test = sum(x["faithfulness"]["n_test"] for x in cert)
        n_acc = sum(x["faithfulness"]["n_accepted"] for x in cert)
        per_in = [x["faithfulness"]["rate_iii_per_test_input"] for x in cert]
        per_acc = [x["faithfulness"]["rate_iii_per_accepted"] for x in cert
                   if x["faithfulness"]["rate_iii_per_accepted"] is not None]
        out["faithfulness"] = {
            "pooled_events": int(n_iii), "pooled_test_inputs": int(n_test), "pooled_accepted": int(n_acc),
            "pooled_rate_per_test_input": n_iii / n_test if n_test else None,
            "pooled_rate_per_accepted": n_iii / n_acc if n_acc else None,
            "max_seed_rate_per_test_input": float(max(per_in)),
            "max_seed_rate_per_accepted": float(max(per_acc)) if per_acc else None,
            "n_seeds_rate_per_test_input_above_deployed_dshot": int(sum(
                x["faithfulness"]["rate_iii_per_test_input"] > x["dshot"] for x in cert)),
            "n_events_margin_i": int(sum(x["faithfulness"]["n_i"] for x in cert)),
            "n_events_label_ii": int(sum(x["faithfulness"]["n_ii"] for x in cert))}
        out["empty_intersection_deferred_total"] = {
            sp: int(sum(x["n_empty_intersection_deferred"][sp] for x in cert)) for sp in ("cal", "test")}
        out["empty_intersection_deferred_by_seed"] = {
            sp: [int(x["n_empty_intersection_deferred"][sp]) for x in cert] for sp in ("cal", "test")}
    gc = [x["matched"]["g_match_cal"] for x in recs]
    gt = [x["matched"]["g_match_test"] for x in recs]
    s_c, s_t = summ(gc), summ(gt)
    cnt = {}
    for x in recs:
        k = "none" if x["matched"]["comparator_cal"] is None else str(x["matched"]["comparator_cal"])
        cnt[k] = cnt.get(k, 0) + 1
    out["g_match_cal"] = {**s_c, "n_positive": int(sum(v > 0 for v in gc)), "interval_side": interval_side(s_c["ci95_t"]),
                          "comparator_counts": cnt,
                          "n_seeds_same_comparator_as_test_selected": int(sum(x["matched"]["same_comparator"]
                                                                              for x in recs))}
    out["g_match_test_selected"] = {**s_t, "n_positive": int(sum(v > 0 for v in gt)),
                                    "interval_side": interval_side(s_t["ci95_t"])}
    return out


def paired_vs_base(rows: list, F: str) -> dict:
    cov_d, rel, absd, both = [], [], [], []
    for r in rows:
        a, b = r["families"][F], r["families"][BASE]
        cov_d.append((a["test_cov"] if a["certified"] else 0.0) - (b["test_cov"] if b["certified"] else 0.0))
        if a["certified"] and b["certified"]:
            rel.append(a["test_shots"] / b["test_shots"] - 1.0)
            absd.append(a["test_shots"] - b["test_shots"])
            both.append(r["seed"])
    c, s = summ(cov_d), summ(rel)
    out = {"coverage_difference_all_seeds": {**c, "uncertified_as_0": True,
                                              "n_positive": int(sum(v > 0 for v in cov_d)),
                                              "n_negative": int(sum(v < 0 for v in cov_d))},
           "relative_shot_change_both_certified": {**s, "n_seeds_both_certified": len(rel), "seeds": both,
                                                   "n_negative": int(sum(v < 0 for v in rel))},
           "absolute_shot_difference_both_certified": summ(absd)}
    if both:
        fa = [r["families"][F]["test_shots"] for r in rows if r["seed"] in both]
        fb = [r["families"][BASE]["test_shots"] for r in rows if r["seed"] in both]
        out["ratio_of_mean_shots_minus_1_both_certified"] = float(np.mean(fa) / np.mean(fb) - 1.0)
    ci_c, ci_s = c["ci95_t"], s["ci95_t"]
    out["criteria"] = {"coverage_lower_above_minus_0.005": bool(ci_c is not None and ci_c[0] > COV_TOL),
                       "shot_change_upper_below_0": bool(ci_s is not None and ci_s[1] < 0)}
    return out


def summarise_tag(rows: list, ph1: dict, seeds: list) -> dict:
    q0rows = [ph1[s] for s in seeds]
    fam = {"Q0": summarise_family(q0rows, "Q0")}
    for F in FAMILIES:
        fam[F] = summarise_family(rows, F)
    return {"families": fam, "paired_vs_Q0p": {F: paired_vs_base(rows, F) for F in COMPARED}}


# ------------------------------------------------------------------------------------- reading rule (plan 2.4)
READING_TEXT = {
    "ga": "(가) on the comparison grid, a sequential test with finer stopping times (<family>) lowers the mean shots "
          "of the five-stage ladder by x% and y%; if several families qualify, the one with the smallest mean of the "
          "two tags' relative shot changes, and how many of the five qualified",
    "na": "(나) no family meets (가), but a family's relative shot change interval is below 0 on both main tags: "
          "report both its shot change and its coverage difference",
    "da": "(다) finer stopping times did not lower the mean shots of the five-stage ladder on both tasks; report the "
          "family with the smallest mean of the two tags' relative shot changes; the union-bound explanation only "
          "for Q1 and Q2, not for Q3",
}


def reading_rule(paired_by_tag: dict, gmatch_by_tag: dict | None = None) -> dict:
    """paired_by_tag[tag][F] = paired_vs_base output; gmatch_by_tag[tag][F] = g_match_cal summary."""
    missing = [t for t in MAIN_TAGS if t not in paired_by_tag]
    if missing:
        return {"status": "pending", "missing_main_tags": missing}
    rows = {}
    for F in COMPARED:
        per = {t: paired_by_tag[t][F] for t in MAIN_TAGS}
        means = [per[t]["relative_shot_change_both_certified"]["mean"] for t in MAIN_TAGS]
        rows[F] = {"cov_ok_both": all(per[t]["criteria"]["coverage_lower_above_minus_0.005"] for t in MAIN_TAGS),
                   "shot_ok_both": all(per[t]["criteria"]["shot_change_upper_below_0"] for t in MAIN_TAGS),
                   "mean_rel_shot_change_avg_of_tags": (float(np.mean(means)) if all(m is not None for m in means)
                                                        else None),
                   "per_tag": {t: {"coverage_difference_mean": per[t]["coverage_difference_all_seeds"]["mean"],
                                   "coverage_difference_ci95_t": per[t]["coverage_difference_all_seeds"]["ci95_t"],
                                   "relative_shot_change_mean": per[t]["relative_shot_change_both_certified"]["mean"],
                                   "relative_shot_change_ci95_t": per[t]["relative_shot_change_both_certified"]["ci95_t"],
                                   "n_both_certified": per[t]["relative_shot_change_both_certified"]["n"]}
                               for t in MAIN_TAGS}}

    def argmin(cands):
        cands = [F for F in cands if rows[F]["mean_rel_shot_change_avg_of_tags"] is not None]
        if not cands:
            return None
        best = min(rows[F]["mean_rel_shot_change_avg_of_tags"] for F in cands)
        return [F for F in cands if rows[F]["mean_rel_shot_change_avg_of_tags"] == best][0]

    ga = [F for F in COMPARED if rows[F]["cov_ok_both"] and rows[F]["shot_ok_both"]]
    na = [F for F in COMPARED if rows[F]["shot_ok_both"]]
    if ga:
        branch, fam = "ga", argmin(ga)
    elif na:
        branch, fam = "na", argmin(na)
    else:
        branch, fam = "da", argmin(list(COMPARED))
    out = {"status": "computed", "main_tags": list(MAIN_TAGS), "families_compared": list(COMPARED),
           "branch": branch, "branch_label": {"ga": "(가)", "na": "(나)", "da": "(다)"}[branch],
           "family_named": fam, "n_families_meeting_ga": len(ga), "families_meeting_ga": ga,
           "families_meeting_na_shot_condition": na, "n_families_compared": len(COMPARED),
           "text": READING_TEXT[branch], "per_family": rows,
           "union_bound_phrase_allowed_for_named_family": bool(fam in ("Q1", "Q2"))}
    if fam is not None:
        out["named_family_values"] = rows[fam]["per_tag"]
    if gmatch_by_tag is not None and all(t in gmatch_by_tag for t in MAIN_TAGS):
        above = [(F, t) for F in COMPARED for t in MAIN_TAGS if gmatch_by_tag[t][F]["interval_side"] == "above"]
        out["g_match_cal_interval_above_0"] = [{"family": F, "tag": t, "mean": gmatch_by_tag[t][F]["mean"],
                                                "ci95_t": gmatch_by_tag[t][F]["ci95_t"]} for F, t in above]
        out["g_match_cal_by_family_and_tag"] = {
            F: {t: {"mean": gmatch_by_tag[t][F]["mean"], "ci95_t": gmatch_by_tag[t][F]["ci95_t"],
                    "interval_side": gmatch_by_tag[t][F]["interval_side"]} for t in MAIN_TAGS} for F in COMPARED}
    return out


# ------------------------------------------------------------------------------------- provenance helpers
def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def module_hashes() -> dict:
    names = set(PLAN_MODULES) | {Path(__file__).name}
    imported = set()
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve().parent == HERE:
            imported.add(Path(f).name)
    names |= imported
    return {"sha256": {n: sha256_file(HERE / n) for n in sorted(names) if (HERE / n).exists()},
            "imported_project_modules": sorted(imported)}


def seed_files(instances: Path, tag: str) -> dict:
    pat = re.compile(rf"^cc_{re.escape(tag)}_seed(\d+)\.npz$")
    out = {}
    for f in instances.glob(f"cc_{tag}_seed*.npz"):
        mm = pat.match(f.name)
        if mm:
            out[int(mm.group(1))] = f
    return out


def free_memory_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().available / 2 ** 30, 2)
    except Exception:
        return None


def table_digest(tables: dict) -> str:
    """SHA-256 over all table arrays (lo, hi) in a fixed order; identifies the tables a run used."""
    h = hashlib.sha256()
    for F in ("Q0p", "Q1", "Q2", "Q3", "Q4a", "Q4b"):
        for dsh in DSHOTS:
            for k in ("lo", "hi"):
                for a in tables[F]["by_dsh"][dsh][k]:
                    h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S23: sequential-test baselines with finer stopping times")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/), stored S11 and A5 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=4, help="processes over the independent seeds (and CS tables)")
    ap.add_argument("--regression-only", action="store_true",
                    help="tables, containment and the regressions (Q0, (ga), (na)) only; no family Q0p..Q4b is "
                         "evaluated and nothing is written")
    return ap


def main(argv=None, tables=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    out_path = od / f"cc_s23_sequential_baselines_{tag}.json"
    if out_path.exists() and not a.regression_only:
        raise SystemExit(f"REFUSED: output {out_path} already exists")

    def log(msg):
        print(msg, flush=True)

    t_start = time.time()
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    plan_sha = sha256_file(ROOT / PLAN_REL)
    if plan_sha != PLAN_SHA256_D39:
        raise SystemExit(f"REFUSED: plan file SHA-256 {plan_sha} differs from the D39 record {PLAN_SHA256_D39}")
    script_sha = sha256_file(Path(__file__))
    seeds = list(TAG_SEEDS[tag])
    dumps = seed_files(rd / "instances", tag)
    if sorted(dumps) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {seeds}")
    s11_path = rd / f"cc_s11_fine_fixed_{tag}.json"
    if not s11_path.exists():
        raise SystemExit(f"REFUSED: stored input {s11_path} is missing")
    s11 = json.loads(s11_path.read_text(encoding="utf-8"))
    if [int(r["seed"]) for r in s11["per_seed"]] != seeds:
        raise SystemExit(f"REFUSED: seeds of {s11_path.name} differ from the plan {seeds}")
    stored_s11 = {int(r["seed"]): r for r in s11["per_seed"]}
    stored_files = {s11_path.name: s11_path}
    stored_a5 = None
    if tag in A5_REGRESSION_TAGS:
        a5_path = rd / A5_FILE
        if not a5_path.exists():
            raise SystemExit(f"REFUSED: stored input {a5_path} is missing (regression (na) is required for {tag})")
        a5 = json.loads(a5_path.read_text(encoding="utf-8"))
        rows = a5["cs"]["ladder"][tag]["per_seed"]["cs_t256"]
        if [int(r["seed"]) for r in rows] != seeds:
            raise SystemExit(f"REFUSED: seeds of {a5_path.name} cs_t256 ({tag}) differ from the plan")
        if int(a5["cs"]["settings"]["tstar_main"]) != CS_TSTAR:
            raise SystemExit("REFUSED: stored A5 t* differs")
        stored_a5 = {int(r["seed"]): r for r in rows}
        stored_files[a5_path.name] = a5_path
    mem0 = free_memory_gb()
    log(f"S23 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads/process="
        f"{os.environ.get('OMP_NUM_THREADS')} | free memory {mem0} GB | plan SHA-256 matches D39 | script "
        f"{script_sha[:12]} | {'REGRESSION ONLY' if a.regression_only else 'full run'}")

    log("tables: CP (Q0p, Q1, Q2, Q4a), confidence sequence (Q3), KT betting (Q4b)")
    t0 = time.time()
    injected = tables is not None
    if tables is None:
        tables = build_tables(a.workers, log)
    t_tables = round(time.time() - t0, 1)
    cont = containment(tables)
    log("  PASS containment: " + ", ".join(f"{F} {cont[F]['n_cases']} cases" for F in
                                            ("Q0p", "Q1", "Q2", "Q3", "Q4a", "Q4b")))

    log("phase 1: regressions before any new family (Q0 vs stored S11, (ga), (na))")
    t1 = time.time()
    tasks = [{"seed": s, "dump": str(dumps[s]), "stored_s11": {k: stored_s11[s][k] for k in
                                                               ("fixed9", "M_star", "M_star_record")},
              "check_na": stored_a5 is not None} for s in seeds]
    ph1 = run_pool(regression_task, tasks, a.workers, tables, "phase 1", log)
    regression = check_regression(tag, seeds, ph1, stored_s11, stored_a5)
    for k, v in regression.items():
        log(f"  {k}: " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk not in ("compared", "note")))
    t_phase1 = round(time.time() - t1, 1)
    if a.regression_only:
        log(f"regression only: all checks pass ({round(time.time() - t_start, 1)}s); no family evaluated, nothing "
            f"written")
        return {"regression": regression, "containment": cont}

    log("phase 2: families Q0p, Q1, Q2, Q3, Q4a, Q4b on the shared 16-shot records")
    t2 = time.time()
    ph2 = run_pool(family_task, tasks, a.workers, tables, "phase 2", log)
    t_phase2 = round(time.time() - t2, 1)
    rows = [ph2[s] for s in seeds]
    for r in rows:
        if r["alpha"] != ph1[r["seed"]]["alpha"]:
            raise SystemExit(f"alpha differs between phases at seed {r['seed']}")
    summary = summarise_tag(rows, ph1, seeds)

    # reading rule: needs both main tags; the second main-tag run reads the first output
    paired_by_tag, gm_by_tag, other_files = {}, {}, {}
    if tag in MAIN_TAGS:
        paired_by_tag[tag] = summary["paired_vs_Q0p"]
        gm_by_tag[tag] = {F: summary["families"][F]["g_match_cal"] for F in COMPARED}
        for ot in MAIN_TAGS:
            if ot == tag:
                continue
            op = od / f"cc_s23_sequential_baselines_{ot}.json"
            if op.exists():
                o = json.loads(op.read_text(encoding="utf-8"))
                if o["provenance"]["script_sha256"] != script_sha:
                    raise SystemExit(f"STOP: {op.name} was written by a different script version "
                                     f"({o['provenance']['script_sha256']} vs {script_sha})")
                paired_by_tag[ot] = o["summary"]["paired_vs_Q0p"]
                gm_by_tag[ot] = {F: o["summary"]["families"][F]["g_match_cal"] for F in COMPARED}
                other_files[op.name] = sha256_file(op)
    rule = reading_rule(paired_by_tag, gm_by_tag) if tag in MAIN_TAGS else {
        "status": "not a main tag: values reported with the main tags, no branch from this tag"}
    rule["read_files_sha256"] = other_files
    rule["criteria_this_tag"] = {F: summary["paired_vs_Q0p"][F]["criteria"] for F in COMPARED}

    fz1 = S17.frozen_state()
    if not all(v["match"] for v in fz1.values()):
        raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                         + ", ".join(k for k, v in fz1.items() if not v["match"]))
    if sha256_file(Path(__file__)) != script_sha:
        raise SystemExit("ABORT (no output written): the script changed during the run")
    regression["frozen_files_sha256"] = {"before": fz0, "after": fz1, "all_equal_D21_before_and_after": True}
    q3diag = tables["Q3"].get("diag", [])
    audit_sha = {p: (sha256_file(ROOT / p) if (ROOT / p).exists() else None) for p in AUDITS_REL}
    out = {"config": {
        "tag": tag, "dataset": DATASET.get(tag), "plan": PLAN, "audits": list(AUDITS_REL), "seeds": seeds,
        "role": ("confirmation seeds: values reported alongside the main tags" if tag.endswith("_cf") else
                 ("main tag (reading rule)" if tag in MAIN_TAGS else "additional tag: reported values")),
        "families": {F: {"text": FAMILY_TEXT[F], "times": family_times(F), "n_times": len(family_times(F)),
                         "running_intersection": INTERSECT[F],
                         "record": "original increments 64, 64, 128, 256, 512" if F == "Q0" else
                         "shared 16-shot record (64 increments)"} for F in ("Q0",) + FAMILIES},
        "q4a": {"times_rule": "t_1 = 16; t_{k+1} = smallest multiple of 16 with 10 t_{k+1} >= 11 t_k and > t_k; "
                              "last 1024 (integer arithmetic); equals the appendix list (asserted)",
                "eta_k": "5 delta_shot / ((k + 4)(k + 5)), k = 1..27",
                "eta_sum_over_dshot_exact": str(q4a_eta_sum_fraction()),
                "eta_sum_over_dshot": float(q4a_eta_sum_fraction()),
                "unused_budget_over_dshot": str(1 - q4a_eta_sum_fraction())},
        "q4b": {"threshold": "log(1/delta_shot) (not log(1/(2 delta_shot)))",
                "log_Q": "betaln(H + 1/2, t - H + 1/2) - betaln(1/2, 1/2)",
                "ends": "H = 0 -> lower 0, H = t -> upper 1; else bisection on [0, H/t] and [H/t, 1] to width <= "
                        "1e-12, value outside I"},
        "intersection_rule": "Q4a, Q4b: L = running max of lower ends, U = running min of upper ends, updated first; "
                             "L > U -> defer and stop at that time (shots t); accept / early defer only when L <= U; "
                             "label 1 if L > 1/2, 0 if U < 1/2",
        "differences_from_Voracek_2024": [
            "(1) Q4a uses non-randomized two-sided CP, eta_k split in halves",
            "(2) checks only on the 16-shot grid; the Q4a schedule index k counts grid checks",
            "(3) truncated at 1024 shots; Q4a's remaining budget (5/32) delta_shot unused",
            "(4) the accept / defer stopping rule is this paper's",
            "(5) an empty intersection defers"],
        "certification": {"grid": "E2.LAMBDA_GRID (28) x delta_shot {0.01, 0.05, 0.10} = 84, Bonferroni delta/84 "
                                  "(E2.certify), largest calibration acceptance deployed",
                          "lambda_grid": [float(x) for x in E2.LAMBDA_GRID], "dshot_grid": DSHOTS,
                          "L_family": E2.L_FAMILY, "delta": RC.DELTA_FWER, "family_level": RC.DELTA_FWER / E2.L_FAMILY,
                          "alpha_scale": S11.A2.ALPHA_SCALE},
        "streams": {"cal": "default_rng(1000 + seed): 64 increments of 16 shots (ladder_sim order), one record per "
                           "split shared by Q0p..Q4b; Q0 original increments from a fresh default_rng(1000 + seed)",
                    "test": "default_rng(2000 + seed), same layout",
                    "fixed_M_star": "S11.fixed_record: fresh default_rng(1000 + seed) / default_rng(2000 + seed)"},
        "matched_cost": "plan 2.4 statistics with the 2.1 definition: c_s = mean calibration shots of the family's "
                        "deployed configuration; pool = certified budgets of the nine (stored S11 fixed9) with "
                        "M <= c_s plus M* = floor(c_s) (new S11.fixed_record); comparator = largest cal_accepted "
                        "(ties -> smaller M), empty pool -> 0; family not certified -> -(test coverage of the "
                        "largest cal_accepted among the certified nine), 0 if none; test-selected g_match alongside",
        "paired_statistics": "against Q0p: coverage difference over all seeds (uncertified family -> 0); relative "
                             "shot change shots_F / shots_Q0p - 1 per seed on seeds where both are certified; "
                             "two-sided 95% t intervals (cc_s6_early_deferral.t_interval)",
        "faithfulness": "accepted test inputs with |2 p_1 - 1| <= lambda (i) or label != 1{p_1 >= 1/2} (ii) "
                        "(cc_s10_vq_ladder.faithfulness); rate per test input and per accepted input",
        "reading_rule_cov_tolerance": COV_TOL, "workers": a.workers},
        "provenance": {
            "script": f"scripts/20_analysis/{Path(__file__).name}", "script_sha256": script_sha,
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "command_line": [Path(sys.executable).name] + (list(argv) if argv is not None else sys.argv),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "free_memory_gb_at_start": mem0,
            "plan_sha256": plan_sha, "plan_sha256_D39": PLAN_SHA256_D39, "audit_sha256": audit_sha,
            "source_doc_sha256": {SOURCE_REL: sha256_file(ROOT / SOURCE_REL) if (ROOT / SOURCE_REL).exists() else None},
            "modules": module_hashes(),
            "stored_file_sha256": {n: sha256_file(p) for n, p in stored_files.items()},
            "dumps_sha256": {dumps[s].name: sha256_file(dumps[s]) for s in seeds},
            "tables": {"injected_by_caller": injected, "digest_sha256": table_digest(tables),
                       "elapsed_sec": t_tables,
                       "q3_cs_table_max_segments": max((d["max_segments"] for d in q3diag), default=None),
                       "q3_cs_table_n_k_multi_segment": int(sum(d["n_k_multi_segment"] for d in q3diag)),
                       "q4b_max_bisection_iterations": max(d["max_bisection_iterations"]
                                                           for d in tables["Q4b"].get("diag", [{"max_bisection_iterations": 0}]))},
            "elapsed_sec": round(time.time() - t_start, 1), "elapsed_phase1_sec": t_phase1,
            "elapsed_phase2_sec": t_phase2},
        "containment": cont, "regression": regression, "summary": summary, "reading_rule": rule,
        "per_seed": [{"seed": r["seed"], "alpha": r["alpha"], "n_cal": r["n_cal"], "n_test": r["n_test"],
                      "Q0_regression": ph1[r["seed"]]["Q0"], "families": r["families"]} for r in rows]}
    text = json.dumps(out, indent=1, allow_nan=False)
    od.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x", encoding="utf-8") as fh:              # exclusive create
        fh.write(text)
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    for F in ("Q0",) + FAMILIES:
        s = summary["families"][F]
        log(f"  {F:<4} certified {s['n_certified']}/{len(seeds)}  cov(all) {s['mean_test_cov_all_seeds_uncertified_as_0']:.4f}"
            f"  shots {s['mean_test_shots_certified'] if s['mean_test_shots_certified'] is None else round(s['mean_test_shots_certified'], 1)}")
    if rule.get("status") == "computed":
        log(f"  reading rule: {rule['branch_label']} family {rule['family_named']}")
    return out


if __name__ == "__main__":
    main()
