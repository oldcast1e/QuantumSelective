# -*- coding: utf-8 -*-
"""S37 - target-level regime map: certified coverage of a menu with fixed budgets and staged ladders against fixed budgets alone,
at the targets rho x (development error), with and without a per-round charge, on the calibration and test splits.

Plan:  docs/03_protocols/06_audit_response_plan_v18.md section 3 (final; its SHA-256 is checked at the start and at the end of
       every run and the run is refused when it differs)
Audit: docs/05_review/40_fable_audit_plan_v18.md (required changes R1, R3, R4, R5, R6, R9; implementer trap 13)

Grid (plan 3.2). Fifteen policies in this order: fixed M in (32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024) (S25's M_LIST up
to 1024), then the ladders L5 = A1.STAGES, L3 = (64, 256, 1024), L2 = (64, 1024), L2lo = (32, 512). Chain = policy x 3 +
delta_shot index (45 chains), node = lambda index, tested in the lambda-descending order A1.primary_order(A1.LAMBDA_GRID, 45).
Calibration shots: a fresh default_rng(A1.SEED_CAL + seed) per policy (A1.fixed_sim / ladder_sim_g); test shots: a fresh
default_rng(A1.SEED_TEST + seed) per deployed configuration. Fixed decisions are A1.fixed_decide; ladder decisions are
ladder_decide_g (cc_e1_joint_grid.ladder_decide with the stage list as an argument, stage level delta_shot / number of stages,
the Clopper-Pearson bounds tabulated once per (stage, delta_shot) over the integer counts and indexed). Rounds: the stopping
stage np.searchsorted(stages, shots) + 1; fixed budgets 1.
Levels: full grid delta/135 per chain; fixed budgets alone (33 chains) delta/99; budget-matched fixed grid (M <= B) delta/63 at
B = 256 (21 chains) and delta/81 at B = 512 (27 chains).
Targets alpha_rho = A1.alpha_from_dev(d, scale=rho), rho in (0.8, 0.9, 1.0) (each target is its own guarantee; no simultaneous
guarantee over the three targets is claimed). Cost s_chi = S29.shifted_cost(mean shots, mean rounds, chi), chi in (0, 64), budget
condition s_chi <= B + 1e-9, B in (256, 512). Selection select_and_deploy_g = A1.select_and_deploy with the policy list and the
cost array as arguments (largest calibration coverage among the certified configurations within the budget, ties to the first in
the enumeration order).
Per (seed, rho, chi, B): deployments of the full grid (all), fixed alone (fix), budget-matched fixed (fixB), and from the full
grid's certified set: fixed configurations only (fix_same), ladders only (ladder_same), fixed and L5 only (fixL5_same);
g1 = cov_all - cov_fix, g1B = cov_all - cov_fixB, g2 = cov_all - cov_fix_same, g3 = cov_all - cov_fixL5_same (test coverage,
0 where nothing is deployed). Answer-everything reference (not in the menu): 1{k/M >= 1/2} on the calibration record of fixed M,
errors E_M, p = A1.binom_pvalues(E_M, n_cal, alpha_rho), marks at delta, delta/3, delta/33; test error of the largest M <= B on a
fresh test stream. Grid-edge diagnosis: the deployed configuration accepts as many calibration inputs as the same policy's
(lambda = 0.02, delta_shot = 0.10) configuration.

Regression and structural checks (plan 3.4; any failure stops the run without output):
  1. restricted mode (the six main policies, 18 chains, delta/54, rho = 0.8, chi = 0, the five budgets): n_certified,
     chain_prefix_len, by_budget (every key, exact), level, alpha, n_cal equal the stored cc_s8_fs_levels_<tag>.json fs_d54.
  2. the 18 main chains' acceptance, error (every input) and cost arrays equal A1.config_decisions exactly; the L5 rounds equal
     S29.ladder_rounds.
  3. restricted mode with chi = 64: the deployments equal the stored cc_s29_round_charge_<tag>.json per_seed[].by_kappa["64"]
     (policy, lambda, dshot, cal_cov, cal_mean_shots, cal_mean_rounds, test_cov, test_risk, test_mean_shots, test_mean_rounds;
     s_chi against cal_shifted_cost_s_kappa), exact.
  4. structural: certified sets grow with rho (full, fixed alone, budget-matched); the fixed-alone set contains the full grid's
     fixed chains' set; fix cal coverage >= fix_same cal coverage; deployments' cal coverage does not increase with chi (fixed
     deployments do not change); the budget-matched set contains the fixed-alone set on M <= B, so fixB cal coverage >= fix.
  5. restricted mode (the five main fixed budgets, 15 chains, delta/45, rho = 0.8, chi = 0): level, n_certified,
     chain_prefix_len, by_budget equal the stored cc_s21_fixed_only_grid_<tag>.json levels.delta_over_3.fixed_only exactly.

Usage:  python scripts/20_analysis/cc_s37_regime_map.py --tag sb_ts [--workers 2] [--checks-only] [--label X] [--seeds 0,1]
Outputs (created exclusively, never overwritten): <out-dir>/cc_s37_regime_map_<tag>[_<label>].json and
<out-dir>/log_s37_<tag>[_<label>].txt. --checks-only writes nothing and prints no new value. CPU only, one BLAS thread.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402  (sha256_file, seed_files, summ)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (write_exclusive, free_memory_gb)
import cc_s29_round_charge as S29  # noqa: E402  (shifted_cost, ladder_rounds)
import cc_s33_procedures as S33  # noqa: E402  (paired_summary)
import cc_s36_fallback as S36  # noqa: E402  (plan hash, driver helpers, compare_tree)
from cc_risk_control import cp_bounds, margin_interval  # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v18.md section 3 (S37)"

# ---- tag registration (plan section 1: the five tags are registered here directly) ------------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)), "mg_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
TAG_INDEX = {"q12_ts": 0, "sb_ts": 1, "mg_ts": 2, "q12_ts_cf": 3, "sb_ts_cf": 4}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb", "mg_ts": "mg"}
MAIN_TAGS = ("q12_ts", "sb_ts", "mg_ts")
NEW_SEED_TAG = {"q12_ts": "q12_ts_cf", "sb_ts": "sb_ts_cf", "mg_ts": None}

# ---- fixed definitions (plan section 3) -------------------------------------------------------------------------------
DELTA = A1.DELTA_FWER
LAM = A1.LAMBDA_GRID
DSH = A1.DSHOT_GRID
NL, NDS = len(LAM), len(DSH)                               # 20, 3
FIXED_MS37 = (32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
LADDERS = {"L5": tuple(int(s) for s in A1.STAGES), "L3": (64, 256, 1024), "L2": (64, 1024), "L2lo": (32, 512)}
LADDER_NAMES = tuple(LADDERS)
SHORT_LADDERS = ("L3", "L2", "L2lo")
NFIX = len(FIXED_MS37)                                     # 11
NP = NFIX + len(LADDERS)                                   # 15
NCH = NP * NDS                                             # 45
NFIX_CH = NFIX * NDS                                       # 33
LEVEL_ALL = DELTA / 135
LEVEL_FIX = DELTA / 99
FIXB = {256: {"n_budgets": 7, "n_chains": 21, "level": DELTA / 63}, 512: {"n_budgets": 9, "n_chains": 27, "level": DELTA / 81}}
RHOS = (0.8, 0.9, 1.0)
CHIS = (0, 64)
CELL_BUDGETS = (256, 512)
COST_TOL = 1e-9
AA_LEVELS = {"d": DELTA, "d3": DELTA / 3, "bonf_d33": DELTA / 33}
EDGE_H, EDGE_J = 0, 2                                      # lambda = 0.02, delta_shot = 0.10
MIN_POSITIVE_RATIO = (3, 4)                                # positive seeds >= 3/4 of the seeds (15 of 20)
VARIANTS = ("all", "fix", "fixB", "fix_same", "ladder_same", "fixL5_same")
EDGE_VARIANTS = ("all", "fix", "fixB")
GAPS = {"g1": ("all", "fix"), "g1B": ("all", "fixB"), "g2": ("all", "fix_same"), "g3": ("all", "fixL5_same")}
CELL_QUOTE = {"T4_main": (1.0, 0, 256), "T4_charge": (1.0, 64, 256), "T4_main_target": (0.8, 0, 256)}
S29_KEYS = ("policy", "lambda", "dshot", "cal_cov", "cal_mean_shots", "cal_mean_rounds", "test_cov", "test_risk",
            "test_mean_shots", "test_mean_rounds")
O45 = A1.primary_order(LAM, n_chains=NCH)
assert NL == 20 and NDS == 3 and NCH == 45 and NFIX_CH == 33 and NCH * 3 == 135 and NFIX_CH * 3 == 99
assert all(FIXB[B]["n_chains"] == FIXB[B]["n_budgets"] * NDS == sum(M <= B for M in FIXED_MS37) * NDS for B in FIXB)
assert all(abs(FIXB[B]["level"] * FIXB[B]["n_chains"] * 3 - DELTA) < 1e-15 for B in FIXB)
assert float(LAM[EDGE_H]) == 0.02 and float(DSH[EDGE_J]) == 0.10 and set(A1.FIXED_MS) <= set(FIXED_MS37)


def _fixed(M: int, name: str | None = None) -> dict:
    return {"name": name or f"M{M}", "kind": "fixed", "M": int(M)}


def _ladder(name: str, stages) -> dict:
    return {"name": name, "kind": "ladder", "stages": tuple(int(s) for s in stages)}


POLICIES = [_fixed(M) for M in FIXED_MS37] + [_ladder(k, v) for k, v in LADDERS.items()]
MAIN_IDX = [FIXED_MS37.index(M) for M in A1.FIXED_MS] + [NFIX]            # M64, M128, M256, M512, M1024, L5
RESTRICTED6 = [_fixed(M) for M in A1.FIXED_MS] + [_ladder("ladder", A1.STAGES)]
RESTRICTED5 = [_fixed(M) for M in A1.FIXED_MS]
assert [p["name"] for p in RESTRICTED6] == list(A1.POLICIES)


def chain_rows(policy_idx) -> list:
    return [pi * NDS + j for pi in policy_idx for j in range(NDS)]


IDX18 = chain_rows(MAIN_IDX)
IDX15 = chain_rows(MAIN_IDX[:5])
FIXED_ROWS = np.arange(NCH) < NFIX_CH
SHORT_ROWS = np.isin(np.arange(NCH), chain_rows([POLICIES.index(next(p for p in POLICIES if p["name"] == n))
                                                  for n in SHORT_LADDERS]))


def chain_labels(policies) -> list:
    return [f"{pol['name']}|dshot={d}" for pol in policies for d in DSH]


LABELS45 = chain_labels(POLICIES)
assert chain_labels(RESTRICTED6) == list(A1.CHAIN_LABELS)


# ------------------------------------------------------------------------------------- general ladder functions
def ladder_sim_g(p, rng, stages) -> list:
    """Cumulative class-1 counts at every stage: increments stages[0], then the stage differences, each
    rng.binomial(increment, p[:, 1]) in order (A1.ladder_sim when stages = A1.STAGES)."""
    st = [int(s) for s in stages]
    inc = [st[0]] + [b - a for a, b in zip(st[:-1], st[1:])]
    if not st or any(i <= 0 for i in inc):
        raise ValueError(f"stages must be increasing positive integers: {stages}")
    cum = np.zeros(len(p))
    traj = []
    for i in inc:
        cum = cum + rng.binomial(i, p[:, 1])
        traj.append(cum.copy())
    return traj


def stage_tables(stages, dshot: float) -> list:
    """Per stage M: (under, over) margin bounds for every integer count 0..M at the stage level delta_shot / number of stages."""
    st = [int(s) for s in stages]
    eta = dshot / len(st)
    out = []
    for M in st:
        lo, hi = cp_bounds(np.arange(M + 1, dtype=float), M, eta)
        out.append(margin_interval(lo, hi))
    return out


def ladder_decide_g(traj, lam: float, dshot: float, stages, tables=None):
    """cc_e1_joint_grid.ladder_decide with the stage list as an argument: (accept, prediction, shots). Undecided inputs after the
    last stage are not accepted and use the last stage's shots."""
    st = [int(s) for s in stages]
    if len(traj) != len(st):
        raise ValueError("one trajectory entry per stage is required")
    tabs = stage_tables(st, dshot) if tables is None else tables
    n = len(traj[0])
    acc = np.zeros(n, bool)
    pred = np.zeros(n, np.int8)
    shots = np.full(n, float(st[-1]))
    done = np.zeros(n, bool)
    for M, k, (und_t, ove_t) in zip(st, traj, tabs):
        ki = np.asarray(k).astype(np.int64)
        if not (np.array_equal(ki, k) and ki.min(initial=0) >= 0 and ki.max(initial=0) <= M):
            raise ValueError(f"counts at stage {M} must be integers in 0..{M}")
        und, ove = und_t[ki], ove_t[ki]
        a = (~done) & (und > lam)
        dd = (~done) & (ove < lam)
        for mask, v in ((a, True), (dd, False)):
            if mask.any():
                acc[mask] = v
                if v:
                    pred[mask] = (k[mask] / M >= 0.5).astype(np.int8)
                shots[mask] = M
                done[mask] = True
    acc[~done] = False
    return acc, pred, shots


def rounds_of(shots, stages) -> np.ndarray:
    """Stopping stage (1-based) of every input: np.searchsorted(stages, shots) + 1."""
    st = np.asarray([int(s) for s in stages], dtype=float)
    sh = np.asarray(shots, dtype=float)
    if not np.isin(sh, st).all():
        raise ValueError("shots outside the stage set")
    return np.searchsorted(st, sh) + 1


# ------------------------------------------------------------------------------------- calibration grid
def grid_arrays(p, y, seed: int, policies=POLICIES, ref18=None) -> dict:
    """Accepted and error counts, mean shots and mean rounds [chains, 20] on the calibration split, and the fixed policies' count
    records. With ref18 = A1.config_decisions(...) the six main policies' per-input arrays are compared with it (regression 2)."""
    y = np.asarray(y).astype(int)
    C = len(policies) * NDS
    m = np.zeros((C, NL), np.int64)
    e = np.zeros((C, NL), np.int64)
    cost = np.zeros((C, NL))
    rounds = np.zeros((C, NL))
    k_fixed = {}
    ck = {"n_configs_equal_A1": 0, "n_L5_round_arrays_equal_S29": 0}
    ref_map = {pi: MAIN_IDX.index(pi) for pi in MAIN_IDX} if ref18 is not None else {}

    def compare(pi, c, h, a, er, cst, rnd=None, sh=None):
        if pi not in ref_map:
            return
        c18 = ref_map[pi] * NDS + (c % NDS)
        acc18, err18, cost18 = ref18
        if not (np.array_equal(a, acc18[c18, h]) and np.array_equal(er, err18[c18, h]) and cst == float(cost18[c18, h])):
            raise SystemExit(f"REGRESSION FAILED seed {seed}: chain {LABELS45[c] if C == NCH else c} lambda {float(LAM[h])} "
                             f"differs from A1.config_decisions (no output written)")
        ck["n_configs_equal_A1"] += 1
        if sh is not None:
            if not np.array_equal(rnd, S29.ladder_rounds(sh)):
                raise SystemExit(f"REGRESSION FAILED seed {seed}: L5 rounds differ from S29.ladder_rounds (no output written)")
            ck["n_L5_round_arrays_equal_S29"] += 1

    for pi, pol in enumerate(policies):
        rng = np.random.default_rng(A1.SEED_CAL + seed)
        if pol["kind"] == "fixed":
            M = pol["M"]
            k = A1.fixed_sim(p, M, rng)
            k_fixed[M] = k
            for j, dsh in enumerate(DSH):
                c = pi * NDS + j
                for h, lam in enumerate(LAM):
                    a, pred = A1.fixed_decide(k, M, lam, dsh)
                    er = a & (pred != y)
                    m[c, h], e[c, h], cost[c, h], rounds[c, h] = int(a.sum()), int(er.sum()), float(M), 1.0
                    compare(pi, c, h, a, er, float(M))
        else:
            st = pol["stages"]
            traj = ladder_sim_g(p, rng, st)
            for j, dsh in enumerate(DSH):
                c = pi * NDS + j
                tabs = stage_tables(st, dsh)
                for h, lam in enumerate(LAM):
                    a, pred, sh = ladder_decide_g(traj, lam, dsh, st, tabs)
                    er = a & (pred != y)
                    rnd = rounds_of(sh, st)
                    m[c, h], e[c, h] = int(a.sum()), int(er.sum())
                    cost[c, h], rounds[c, h] = float(sh.mean()), float(rnd.mean())
                    compare(pi, c, h, a, er, float(sh.mean()), rnd, sh)
    return {"m": m, "e": e, "cost": cost, "rounds": rounds, "k_fixed": k_fixed, "checks": ck}


# ------------------------------------------------------------------------------------- test draws, selection, deployment
def _key(pol: dict, lam: float, dsh: float) -> tuple:
    return (pol["kind"], pol.get("M", pol.get("stages")), float(lam), float(dsh))


def test_eval(p_test, y_test, pol: dict, lam: float, dsh: float, seed: int) -> dict:
    """Test decisions of one configuration from a fresh default_rng(A1.SEED_TEST + seed)."""
    yt = np.asarray(y_test).astype(int)
    rt = np.random.default_rng(A1.SEED_TEST + seed)
    if pol["kind"] == "fixed":
        M = pol["M"]
        kt = A1.fixed_sim(p_test, M, rt)
        acc, pred = A1.fixed_decide(kt, M, lam, dsh)
        shots, rounds = float(M), 1.0
    else:
        st = pol["stages"]
        acc, pred, sh = ladder_decide_g(ladder_sim_g(p_test, rt, st), lam, dsh, st)
        shots, rounds = float(sh.mean()), float(rounds_of(sh, st).mean())
    risk = float((pred[acc] != yt[acc]).mean()) if acc.any() else float("nan")
    return {"test_cov": float(acc.mean()), "test_risk": risk, "test_mean_shots": shots, "test_mean_rounds": rounds}


def select_and_deploy_g(cert, m_cal, n_cal: int, cal_cost, p_test, y_test, seed: int, alpha: float, policies, budgets,
                        cache: dict | None = None):
    """A1.select_and_deploy with the policy list and the cost array as arguments. Returns (certified, by_budget, chosen):
    by_budget has A1's keys (policy, lambda, dshot, cal_cov, cal_cost, test_cov, test_risk, test_cost, held), chosen the (chain,
    lambda index) per budget. Candidates are enumerated chain by chain (policy order, delta_shot), lambda ascending; ties go to
    the first. Test shots: a fresh default_rng(A1.SEED_TEST + seed) per configuration (cached per seed)."""
    cache = {} if cache is None else cache
    certified, where = [], []
    for c in range(len(policies) * NDS):
        for h in range(NL):
            if cert[c, h]:
                certified.append((policies[c // NDS]["name"], float(LAM[h]), float(DSH[c % NDS]), int(m_cal[c, h]) / n_cal,
                                  float(cal_cost[c, h])))
                where.append((c, h))
    by_budget, chosen = {}, {}
    for B in budgets:
        idx = [i for i, x in enumerate(certified) if x[4] <= B + COST_TOL]
        if not idx:
            by_budget[str(B)], chosen[str(B)] = None, None
            continue
        i = max(idx, key=lambda i: certified[i][3])
        name, lam, dsh, ccov, ccost = certified[i]
        c, h = where[i]
        pol = policies[c // NDS]
        key = _key(pol, lam, dsh)
        if key not in cache:
            cache[key] = test_eval(p_test, y_test, pol, lam, dsh, seed)
        t = cache[key]
        trisk = t["test_risk"]
        by_budget[str(B)] = {"policy": name, "lambda": lam, "dshot": dsh, "cal_cov": ccov, "cal_cost": ccost,
                             "test_cov": t["test_cov"], "test_risk": None if np.isnan(trisk) else trisk,
                             "test_cost": t["test_mean_shots"], "held": bool(trisk <= alpha)}
        chosen[str(B)] = (c, h)
    return certified, by_budget, chosen


def enrich(by_budget: dict, chosen: dict, chi: int, arr: dict, cache: dict, policies) -> dict:
    """Deployment records with calibration counts, shots, rounds, s_chi, the test rounds and cost s_chi, and the grid-edge fields."""
    out = {}
    for B, b in by_budget.items():
        if b is None:
            out[B] = None
            continue
        c, h = chosen[B]
        pol = policies[c // NDS]
        t = cache[_key(pol, b["lambda"], b["dshot"])]
        edge_c = (c // NDS) * NDS + EDGE_J
        M_max = max(M for M in FIXED_MS37 if M <= int(B))
        out[B] = {**b, "chain": LABELS45[c] if len(policies) == NP else f"{pol['name']}|dshot={b['dshot']}",
                  "cal_accepted": int(arr["m"][c, h]), "cal_mean_shots": float(arr["cost"][c, h]),
                  "cal_mean_rounds": float(arr["rounds"][c, h]), "cal_shifted_cost_s_chi": float(b["cal_cost"]),
                  "test_mean_shots": t["test_mean_shots"], "test_mean_rounds": t["test_mean_rounds"],
                  "test_cost_s_chi": float(S29.shifted_cost(t["test_mean_shots"], t["test_mean_rounds"], chi)),
                  "test_risk_at_or_below_target": bool(b["held"]),
                  "edge_cal_accepted": int(arr["m"][edge_c, EDGE_H]),
                  "at_gate_grid_edge": bool(int(arr["m"][c, h]) == int(arr["m"][edge_c, EDGE_H])),
                  "fixed_M_largest_at_or_below_B": (bool(pol["M"] == M_max) if pol["kind"] == "fixed" else None)}
    return out


def _sub(arr: dict, rows) -> dict:
    return {k: arr[k][rows] for k in ("m", "e", "cost", "rounds")}


# ------------------------------------------------------------------------------------- certification
def certifications(p) -> dict:
    """Certified masks [45, 20] of the full grid (delta/135), fixed budgets alone (delta/99) and the budget-matched fixed grids."""
    out = {"all": A1.fixed_sequence_reject(p, O45, LEVEL_ALL), "fix": np.zeros((NCH, NL), bool), "fixB": {}}
    out["fix"][:NFIX_CH] = A1.fixed_sequence_reject(p[:NFIX_CH], O45[:NFIX_CH], LEVEL_FIX)
    for B, spec in FIXB.items():
        n = spec["n_chains"]
        mk = np.zeros((NCH, NL), bool)
        mk[:n] = A1.fixed_sequence_reject(p[:n], O45[:n], spec["level"])
        out["fixB"][B] = mk
    out["fix_same"] = out["all"] & FIXED_ROWS[:, None]
    out["ladder_same"] = out["all"] & ~FIXED_ROWS[:, None]
    out["fixL5_same"] = out["all"] & ~SHORT_ROWS[:, None]
    return out


# ------------------------------------------------------------------------------------- answer-everything reference
def all_answer(k_fixed: dict, y_cal, n_cal: int, alphas: dict, p_test, y_test, seed: int) -> dict:
    """Errors E_M of 1{k/M >= 1/2} on the calibration record of every fixed M, p-values and marks per target, and the test error
    of the largest M <= B (fresh default_rng(A1.SEED_TEST + seed))."""
    yc = np.asarray(y_cal).astype(int)
    yt = np.asarray(y_test).astype(int)
    E = {M: int(((k_fixed[M] / M >= 0.5).astype(np.int8) != yc).sum()) for M in FIXED_MS37}
    p = {rho: {M: float(A1.binom_pvalues(E[M], n_cal, alphas[rho])) for M in FIXED_MS37} for rho in RHOS}
    marks = {rho: {lv: {M: bool(p[rho][M] <= lvl) for M in FIXED_MS37} for lv, lvl in AA_LEVELS.items()} for rho in RHOS}
    test = {}
    for B in CELL_BUDGETS:
        M = max(M for M in FIXED_MS37 if M <= B)
        kt = A1.fixed_sim(p_test, M, np.random.default_rng(A1.SEED_TEST + seed))
        test[B] = {"M": M, "error": float(((kt / M >= 0.5).astype(np.int8) != yt).mean())}
    return {"E_M": E, "p": p, "marks": marks, "test": test}


# ------------------------------------------------------------------------------------- one seed
def _proj(rec, keys):
    return None if rec is None else {k: rec[k] for k in keys}


def _cov0(x) -> float:
    return x["test_cov"] if x is not None else 0.0


def ckey(rho: float, chi: int, B: int) -> str:
    return f"rho={rho:.1f}|chi={chi}|B={B}"


def analyse_seed(d, seed: int, stored: dict, checks_only: bool) -> dict:
    pc, pt = np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])
    yc, yt = np.asarray(d["y_cal"]).astype(int), np.asarray(d["y_test"]).astype(int)
    n_cal = len(yc)
    alphas = {rho: A1.alpha_from_dev(d, scale=rho) for rho in RHOS}
    st8, st21, st29 = stored["s8"], stored["s21"], stored["s29"]
    bad = []
    for nm, st in (("S8", st8), ("S21", st21), ("S29", st29)):
        if alphas[0.8] != st["alpha"]:
            bad.append(f"{nm} alpha {alphas[0.8]!r} vs stored {st['alpha']!r}")
        if n_cal != st["n_cal"]:
            bad.append(f"{nm} n_cal {n_cal} vs stored {st['n_cal']}")
    # regression 2 (inside grid_arrays)
    ref = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    arr = grid_arrays(pc, yc, seed, POLICIES, ref18=ref)
    del ref
    pv = {rho: A1.binom_pvalues(arr["e"], arr["m"], alphas[rho]) for rho in RHOS}
    cache = {}
    # ---- regression 1 and 3: restricted six-policy mode (delta/54, rho = 0.8)
    a18 = _sub(arr, IDX18)
    cert18 = A1.fixed_sequence_reject(pv[0.8][IDX18], A1.primary_order(LAM), DELTA / 54)
    s0 = S29.shifted_cost(a18["cost"], a18["rounds"], 0)
    certified, by0, _ch = select_and_deploy_g(cert18, a18["m"], n_cal, s0, pt, yt, seed, alphas[0.8], RESTRICTED6,
                                              A1.BUDGETS, cache)
    rec1 = {"level": DELTA / 54, "n_certified": len(certified),
            "chain_prefix_len": {lb: int(cert18[c].sum()) for c, lb in enumerate(A1.CHAIN_LABELS)}, "by_budget": by0}
    S36.compare_tree(rec1, st8["fs_d54"], "R1 fs_d54", bad, tol=0.0)
    s64 = S29.shifted_cost(a18["cost"], a18["rounds"], 64)
    _c64, by64, ch64 = select_and_deploy_g(cert18, a18["m"], n_cal, s64, pt, yt, seed, alphas[0.8], RESTRICTED6, A1.BUDGETS,
                                           cache)
    en64 = enrich(by64, ch64, 64, a18, cache, RESTRICTED6)
    ours3 = {B: (None if x is None else {**_proj(x, S29_KEYS), "s_chi": x["cal_shifted_cost_s_chi"]}) for B, x in en64.items()}
    ref3 = {B: (None if x is None else {**_proj(x, S29_KEYS), "s_chi": x["cal_shifted_cost_s_kappa"]})
            for B, x in st29["by_kappa_64"].items()}
    S36.compare_tree(ours3, ref3, "R3 by_kappa.64", bad, tol=0.0)
    # ---- regression 5: restricted fixed-only mode (delta/45, rho = 0.8)
    a15 = _sub(arr, IDX15)
    cert15 = A1.fixed_sequence_reject(pv[0.8][IDX15], A1.primary_order(LAM, n_chains=15), DELTA / 45)
    c15, by15, _c = select_and_deploy_g(cert15, a15["m"], n_cal, S29.shifted_cost(a15["cost"], a15["rounds"], 0), pt, yt,
                                        seed, alphas[0.8], RESTRICTED5, A1.BUDGETS, cache)
    rec5 = {"level": DELTA / 45, "n_certified": len(c15),
            "chain_prefix_len": {lb: int(cert15[c].sum()) for c, lb in enumerate(chain_labels(RESTRICTED5))},
            "by_budget": by15}
    S36.compare_tree(rec5, st21["fixed_only"], "R5 fixed_only", bad, tol=0.0)
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): " + " | ".join(bad[:6]))
    # ---- the regime map
    certs = {rho: certifications(pv[rho]) for rho in RHOS}
    sc = {"n_rho_inclusions": 0, "n_fix_contains_all_fixed": 0, "n_fix_vs_fix_same": 0, "n_chi_monotone": 0,
          "n_fixB_contains_fix": 0, "n_fixB_vs_fix_cal_cov": 0}
    sbad = []
    for lo_r, hi_r in zip(RHOS[:-1], RHOS[1:]):
        pairs = [("all", certs[lo_r]["all"], certs[hi_r]["all"]), ("fix", certs[lo_r]["fix"], certs[hi_r]["fix"])]
        pairs += [(f"fixB{B}", certs[lo_r]["fixB"][B], certs[hi_r]["fixB"][B]) for B in FIXB]
        for nm, a_lo, a_hi in pairs:
            if (a_lo & ~a_hi).any():
                sbad.append(f"{nm}: certified set at rho {lo_r} is not inside the one at rho {hi_r}")
            sc["n_rho_inclusions"] += 1
    for rho in RHOS:
        cr = certs[rho]
        if (cr["all"][:NFIX_CH] & ~cr["fix"][:NFIX_CH]).any():
            sbad.append(f"rho {rho}: the fixed-alone set does not contain the full grid's fixed chains' set")
        sc["n_fix_contains_all_fixed"] += 1
        for B, spec in FIXB.items():
            n = spec["n_chains"]
            if (cr["fix"][:n] & ~cr["fixB"][B][:n]).any():
                sbad.append(f"rho {rho} B {B}: the budget-matched set does not contain the fixed-alone set on M <= B")
            sc["n_fixB_contains_fix"] += 1
    deps = {}
    for rho in RHOS:
        for chi in CHIS:
            s_chi = S29.shifted_cost(arr["cost"], arr["rounds"], chi)
            for v in ("all", "fix", "fix_same", "ladder_same", "fixL5_same"):
                _cc, by, ch = select_and_deploy_g(certs[rho][v], arr["m"], n_cal, s_chi, pt, yt, seed, alphas[rho], POLICIES,
                                                  CELL_BUDGETS, cache)
                deps[(rho, chi, v)] = enrich(by, ch, chi, arr, cache, POLICIES)
            fb = {}
            for B in CELL_BUDGETS:
                _cc, by, ch = select_and_deploy_g(certs[rho]["fixB"][B], arr["m"], n_cal, s_chi, pt, yt, seed, alphas[rho],
                                                  POLICIES, (B,), cache)
                fb.update(enrich(by, ch, chi, arr, cache, POLICIES))
            deps[(rho, chi, "fixB")] = fb
    for rho in RHOS:
        for B in CELL_BUDGETS:
            b = str(B)
            for chi in CHIS:
                f, fs, fx = deps[(rho, chi, "fix")][b], deps[(rho, chi, "fix_same")][b], deps[(rho, chi, "fixB")][b]
                if fs is not None and (f is None or f["cal_cov"] < fs["cal_cov"]):
                    sbad.append(f"rho {rho} chi {chi} B {B}: fix cal coverage below fix_same")
                sc["n_fix_vs_fix_same"] += 1
                if f is not None and (fx is None or fx["cal_cov"] < f["cal_cov"]):
                    sbad.append(f"rho {rho} chi {chi} B {B}: budget-matched cal coverage below fixed-alone")
                sc["n_fixB_vs_fix_cal_cov"] += 1
            for v in VARIANTS:
                x0, x1 = deps[(rho, 0, v)][b], deps[(rho, 64, v)][b]
                if x1 is not None and (x0 is None or x1["cal_cov"] > x0["cal_cov"]):
                    sbad.append(f"rho {rho} B {B} {v}: calibration coverage increases with chi")
                if v in ("fix", "fixB", "fix_same") and (x0 is None) != (x1 is None):
                    sbad.append(f"rho {rho} B {B} {v}: a fixed deployment changes with chi")
                if v in ("fix", "fixB", "fix_same") and x0 is not None and x1 is not None and \
                        (x0["policy"], x0["lambda"], x0["dshot"]) != (x1["policy"], x1["lambda"], x1["dshot"]):
                    sbad.append(f"rho {rho} B {B} {v}: a fixed deployment changes with chi")
                sc["n_chi_monotone"] += 1
    if sbad:
        raise SystemExit(f"STRUCTURAL CHECK FAILED seed {seed} (no output written): " + " | ".join(sbad[:6]))
    checks = {**arr["checks"], **sc, "n_budgets_compared_R1": len(A1.BUDGETS), "n_budgets_compared_R3": len(A1.BUDGETS),
              "n_budgets_compared_R5": len(A1.BUDGETS)}
    if checks_only:
        return {"checks": checks}
    aa = all_answer(arr["k_fixed"], yc, n_cal, alphas, pt, yt, seed)
    cells = {}
    for rho in RHOS:
        for chi in CHIS:
            for B in CELL_BUDGETS:
                b = str(B)
                dep = {v: deps[(rho, chi, v)][b] for v in VARIANTS}
                cell = {"rho": rho, "chi": chi, "B": B, "deploy": dep}
                for g, (x, y) in GAPS.items():
                    cell[g] = _cov0(dep[x]) - _cov0(dep[y])
                    cell[f"{g}_both_deployed"] = bool(dep[x] is not None and dep[y] is not None)
                cell["all_answer"] = {lv: bool(any(aa["marks"][rho][lv][M] for M in FIXED_MS37 if M <= B)) for lv in AA_LEVELS}
                te = aa["test"][B]
                cell["all_answer_test"] = {"M": te["M"], "error": te["error"],
                                           "at_or_below_target": bool(te["error"] <= alphas[rho])}
                cells[ckey(rho, chi, B)] = cell
    row = {"seed": seed, "n_cal": n_cal, "n_test": int(len(yt)), "alpha": {f"{r:.1f}": alphas[r] for r in RHOS},
           "n_certified": {f"{r:.1f}": {"all": int(certs[r]["all"].sum()), "fix": int(certs[r]["fix"].sum()),
                                        **{f"fixB_{B}": int(certs[r]["fixB"][B].sum()) for B in FIXB}} for r in RHOS},
           "chain_prefix_len": {f"{r:.1f}": {"all": {lb: int(certs[r]["all"][c].sum()) for c, lb in enumerate(LABELS45)},
                                             "fix": {lb: int(certs[r]["fix"][c].sum())
                                                     for c, lb in enumerate(LABELS45[:NFIX_CH])}} for r in RHOS},
           "all_answer": {"E_M": {str(M): aa["E_M"][M] for M in FIXED_MS37},
                          "p": {f"{r:.1f}": {str(M): aa["p"][r][M] for M in FIXED_MS37} for r in RHOS},
                          "test": {str(B): aa["test"][B] for B in CELL_BUDGETS}},
           "cells": cells}
    return {"checks": checks, "row": row}


def seed_task(t: dict) -> dict:
    t0 = time.time()
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    r = analyse_seed(d, seed, t["stored"], t["checks_only"])
    out = {"seed": seed, "checks": r["checks"], "elapsed_sec": round(time.time() - t0, 2), "peak_rss_mb": S36.peak_rss_mb()}
    if not t["checks_only"]:
        out["row"] = r["row"]
    return out


# ------------------------------------------------------------------------------------- reading rule R37-1
def r37_1_class(ps: dict) -> dict:
    """Classification of a cell's g (all seeds, 0 where nothing is deployed) by plan R37-1: 'advantage' (lower end above 0 and
    positive seeds >= 3/4 of the seeds), 'above_seed_rule_not_met', 'contains_0' (not distinguished), 'below' (fixed budgets
    higher), 'all_seeds_zero'; an interval of equal differences is the point itself."""
    n = ps.get("n", 0)
    if not n:
        return {"class": "no_seeds", "lower": None, "upper": None}
    if ps.get("ci95_t") is not None:
        lo, hi = float(ps["ci95_t"][0]), float(ps["ci95_t"][1])
    elif str(ps.get("status", "")).startswith("all seeds"):
        lo = hi = float(ps["mean"])
    else:
        return {"class": "no_interval", "lower": None, "upper": None}
    pos = int(ps.get("n_positive", 0))
    num, den = MIN_POSITIVE_RATIO
    if lo > 0:
        cls = "advantage" if pos * den >= num * n else "above_seed_rule_not_met"
    elif hi < 0:
        cls = "below"
    elif lo == 0 and hi == 0:
        cls = "all_seeds_zero"
    else:
        cls = "contains_0"
    return {"class": cls, "lower": lo, "upper": hi, "n_positive": pos, "n": n,
            "positive_needed": -(-num * n // den)}


# ------------------------------------------------------------------------------------- summary
def summarise(rows: list, tag: str) -> dict:
    n = len(rows)
    out = {"n_seeds": n, "seeds": [r["seed"] for r in rows], "per_rho": {}, "cells": {}}
    for rho in RHOS:
        rk = f"{rho:.1f}"
        out["per_rho"][rk] = {"alpha": S17.summ([r["alpha"][rk] for r in rows]),
                              "n_certified": {k: S17.summ([r["n_certified"][rk][k] for r in rows])
                                              for k in ("all", "fix", "fixB_256", "fixB_512")}}
    for rho in RHOS:
        for chi in CHIS:
            for B in CELL_BUDGETS:
                k = ckey(rho, chi, B)
                cs = [r["cells"][k] for r in rows]
                blk = {"rho": rho, "chi": chi, "B": B}
                for g, (x, y) in GAPS.items():
                    allp = S33.paired_summary([c[g] for c in cs])
                    both = S33.paired_summary([c["deploy"][x]["test_cov"] - c["deploy"][y]["test_cov"] for c in cs
                                               if c["deploy"][x] is not None and c["deploy"][y] is not None])
                    blk[g] = {"all_seeds": allp, "both_deployed": both,
                              "n_seeds_one_side_undeployed": int(sum((c["deploy"][x] is None) != (c["deploy"][y] is None)
                                                                     for c in cs)),
                              "n_seeds_both_undeployed": int(sum(c["deploy"][x] is None and c["deploy"][y] is None
                                                                 for c in cs))}
                    if g in ("g1", "g1B"):
                        blk[g]["r37_1"] = r37_1_class(allp)
                cov = {}
                for v in VARIANTS:
                    xs = [c["deploy"][v] for c in cs]
                    dep = [x for x in xs if x is not None]
                    cov[v] = {"n_deployed": len(dep), "all_seeds_undeployed_as_0": S17.summ([_cov0(x) for x in xs]),
                              "deployed": S17.summ([x["test_cov"] for x in dep]),
                              "n_test_risk_at_or_below_target": int(sum(x["test_risk_at_or_below_target"] for x in dep)),
                              "n_test_risk_undefined": int(sum(x["test_risk"] is None for x in dep)),
                              "n_test_cost_at_or_below_B": int(sum(x["test_cost_s_chi"] <= B for x in dep)),
                              "test_cost_minus_B": S17.summ([x["test_cost_s_chi"] - B for x in dep]),
                              "selection_counts": {p["name"]: int(sum(x["policy"] == p["name"] for x in dep))
                                                   for p in POLICIES if any(x["policy"] == p["name"] for x in dep)}}
                    if v in EDGE_VARIANTS:
                        ne = int(sum(x["at_gate_grid_edge"] for x in dep))
                        cov[v]["n_at_gate_grid_edge"] = ne
                        cov[v]["gate_grid_edge_majority"] = bool(2 * ne > n)
                        cov[v]["n_fixed_M_largest_at_or_below_B"] = int(sum(bool(x["fixed_M_largest_at_or_below_B"])
                                                                            for x in dep))
                blk["coverage"] = cov
                lad = [c["deploy"]["all"]["policy"] for c in cs if c["deploy"]["all"] is not None
                       and c["deploy"]["all"]["policy"] in LADDERS]
                blk["ladder_deployments_all"] = {"n": len(lad), "by_kind": {nm: int(lad.count(nm)) for nm in LADDER_NAMES},
                                                 "n_short": int(sum(lad.count(nm) for nm in SHORT_LADDERS))}
                blk["gate_grid_edge_flag"] = bool(any(cov[v]["gate_grid_edge_majority"] for v in EDGE_VARIANTS))
                blk["gate_grid_edge_flag_variants"] = [v for v in EDGE_VARIANTS if cov[v]["gate_grid_edge_majority"]]
                blk["n_AA"] = {lv: int(sum(c["all_answer"][lv] for c in cs)) for lv in AA_LEVELS}
                blk["all_answer_test"] = {"M": cs[0]["all_answer_test"]["M"] if cs else None,
                                          "error": S17.summ([c["all_answer_test"]["error"] for c in cs]),
                                          "n_at_or_below_target": int(sum(c["all_answer_test"]["at_or_below_target"]
                                                                          for c in cs))}
                out["cells"][k] = blk
    out["quote_cells"] = {nm: ckey(*v) for nm, v in CELL_QUOTE.items()}
    out["role"] = "rules" if tag in MAIN_TAGS else "table only (new-seed tag)"
    return out


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S37: target-level regime map, fixed budgets and staged ladders")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S8, S21, S29 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the JSON and the log are written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (at most 4)")
    ap.add_argument("--min-free-gb", type=float, default=1.0, help="refuse to start with less free memory than this")
    ap.add_argument("--label", default=None, help="letters and digits appended to the output names (repeated or partial run)")
    ap.add_argument("--seeds", default=None, help="comma-separated subset of the plan seeds (needs --label or --checks-only)")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression and structural checks 1 to 5 only; nothing new is printed and nothing is written")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    plan_seeds = list(TAG_SEEDS[tag])
    seeds = S36.parse_seeds(a.seeds, plan_seeds, a.label, a.checks_only)
    stem = tag + (f"_{a.label}" if a.label else "")
    out_path = od / f"cc_s37_regime_map_{stem}.json"
    log_path = od / f"log_s37_{stem}.txt"
    if not a.checks_only:
        for pth in (out_path, log_path):
            if pth.exists():
                raise SystemExit(f"REFUSED: output {pth} already exists")
    plan_sha = S36.check_plan()
    fz0 = S36.check_frozen("REFUSED")
    script_sha = S17.sha256_file(Path(__file__))
    dumps = S17.seed_files(rd / "instances", tag)
    if sorted(dumps) != plan_seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {plan_seeds}")
    paths = {"s8": rd / f"cc_s8_fs_levels_{tag}.json", "s21": rd / f"cc_s21_fixed_only_grid_{tag}.json",
             "s29": rd / f"cc_s29_round_charge_{tag}.json"}
    _b8, s8 = S36.stored_rows(paths["s8"], plan_seeds)
    _b21, s21 = S36.stored_rows(paths["s21"], plan_seeds)
    _b29, s29 = S36.stored_rows(paths["s29"], plan_seeds)
    mem0 = S21.free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")
    log = S36.open_log(None if a.checks_only else log_path)
    try:
        t0 = time.time()
        t_start = _dt.datetime.now().isoformat(timespec="seconds")
        log(f"S37 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads={S36.thread_env()} | "
            f"free memory {mem0} GB | plan SHA-256 matches | frozen files match | "
            f"{'CHECKS ONLY' if a.checks_only else ('PARTIAL run' if seeds != plan_seeds else 'full run')} | start {t_start}")
        tasks = [{"h": "-", "seed": s, "dump": str(dumps[s]), "checks_only": a.checks_only,
                  "stored": {"s8": {"alpha": s8[s]["alpha"], "n_cal": s8[s]["n_cal"], "fs_d54": s8[s]["procedures"]["fs_d54"]},
                             "s21": {"alpha": s21[s]["alpha"], "n_cal": s21[s]["n_cal"],
                                     "fixed_only": s21[s]["levels"]["delta_over_3"]["fixed_only"]},
                             "s29": {"alpha": s29[s]["alpha"], "n_cal": s29[s]["n_cal"],
                                     "by_kappa_64": s29[s]["by_kappa"]["64"]}}} for s in seeds]
        res = S36.run_seed_tasks(seed_task, tasks, a.workers, log,
                                 lambda r, i, n, el: (f"  seed {r['seed']:2d} done ({i}/{n}, {el:.0f}s; seed "
                                                      f"{r['elapsed_sec']:.0f}s, peak working set {r['peak_rss_mb']} MB)"))
        rows = [res[s] for s in seeds]
        ck = [r["checks"] for r in rows]
        tot = {k: int(sum(c[k] for c in ck)) for k in ck[0]}
        regression = {
            "1_restricted_equals_stored_S8_fs_d54": {
                "stored_file": paths["s8"].name, "mode": "six main policies, 18 chains, delta/54, rho 0.8, chi 0, five budgets",
                "compared": "level, n_certified, chain_prefix_len, by_budget (every key); alpha, n_cal", "exact": True,
                "n_seeds": len(rows), "pass": True},
            "2_main_chains_equal_A1_config_decisions": {
                "compared": "acceptance and error per input and cost of the 18 main chains; L5 calibration rounds against "
                            "S29.ladder_rounds", "n_configurations": tot["n_configs_equal_A1"],
                "n_L5_round_arrays": tot["n_L5_round_arrays_equal_S29"], "exact": True, "pass": True},
            "3_restricted_chi64_equals_stored_S29": {
                "stored_file": paths["s29"].name, "compared": list(S29_KEYS) + ["s_chi vs cal_shifted_cost_s_kappa"],
                "budgets": list(A1.BUDGETS), "exact": True, "n_seeds": len(rows), "pass": True},
            "4_structural": {k: tot[k] for k in ("n_rho_inclusions", "n_fix_contains_all_fixed", "n_fix_vs_fix_same",
                                                 "n_chi_monotone", "n_fixB_contains_fix", "n_fixB_vs_fix_cal_cov")}
                            | {"pass": True},
            "5_restricted_fixed_equals_stored_S21": {
                "stored_file": paths["s21"].name, "mode": "five main fixed budgets, 15 chains, delta/45, rho 0.8, chi 0",
                "compared": "level, n_certified, chain_prefix_len, by_budget (every key)", "exact": True,
                "n_seeds": len(rows), "pass": True},
            "n_seeds": len(rows), "seeds": seeds}
        log(f"  PASS regression 1 (S8 fs_d54 exact), 2 ({tot['n_configs_equal_A1']} configurations, "
            f"{tot['n_L5_round_arrays_equal_S29']} L5 round arrays), 3 (S29 chi 64 exact), 4 (structural), 5 (S21 exact) for "
            f"{len(rows)} seeds")
        if a.checks_only:
            log(f"checks only: all checks pass ({time.time() - t0:.1f}s); nothing new printed, nothing written")
            return {"regression": regression, "timing": {"seconds": round(time.time() - t0, 1),
                                                         "per_seed": {r["seed"]: r["elapsed_sec"] for r in rows},
                                                         "peak_rss_mb": {r["seed"]: r["peak_rss_mb"] for r in rows}}}
        per_seed = [r["row"] for r in rows]
        summary = summarise(per_seed, tag)
        fz1 = S36.final_guard(__file__, script_sha)
        prov = S36.base_provenance(__file__, script_sha, plan_sha, t_start, t0, argv, a.workers, mem0, fz0, fz1)
        prov["stored_file_sha256"] = {p.name: S17.sha256_file(p) for p in paths.values()}
        prov["dumps_sha256"] = {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds}
        prov["per_seed_timing"] = {str(r["seed"]): {"elapsed_sec": r["elapsed_sec"], "peak_rss_mb": r["peak_rss_mb"]}
                                   for r in rows}
        config = {
            "tag": tag, "dataset": DATASET[tag], "g": TAG_INDEX[tag], "plan": PLAN, "audit": S36.AUDIT_REL, "seeds": seeds,
            "partial": seeds != plan_seeds, "new_seed_tag": NEW_SEED_TAG.get(tag),
            "role": ("main tag: descriptive values on the already opened calibration and test splits" if tag in MAIN_TAGS
                     else "new-seed tag: table only, not used in the rules"),
            "policies": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()} for p in POLICIES],
            "chains": LABELS45, "levels": {"all": LEVEL_ALL, "fix": LEVEL_FIX,
                                           **{f"fixB_{B}": FIXB[B]["level"] for B in FIXB}},
            "fixB": {str(B): v for B, v in FIXB.items()}, "rhos": list(RHOS), "chis": list(CHIS),
            "budgets": list(CELL_BUDGETS), "cost": "s_chi = mean shots + chi x (mean rounds - 1) (S29.shifted_cost); budget "
                                                  "condition on the calibration s_chi <= B + 1e-9",
            "variants": {"all": "full grid (delta/135)", "fix": "fixed budgets alone (delta/99)",
                         "fixB": "fixed budgets M <= B (delta/63 at B 256, delta/81 at B 512)",
                         "fix_same": "full grid's certified set, fixed configurations only",
                         "ladder_same": "full grid's certified set, ladder configurations only",
                         "fixL5_same": "full grid's certified set, fixed and L5 configurations only"},
            "gaps": {g: f"cov_{x} - cov_{y}" for g, (x, y) in GAPS.items()},
            "all_answer": {"definition": "1{k/M >= 1/2} on the calibration record of fixed M (the chain's A1.fixed_sim call); "
                                         "E_M errors; p = A1.binom_pvalues(E_M, n_cal, alpha_rho)",
                           "levels": AA_LEVELS, "n_AA": "seeds with some M <= B marked at the level",
                           "test": "largest M <= B on a fresh default_rng(2000 + seed)"},
            "gate_grid_edge": "deployed configuration accepts as many calibration inputs as the same policy's (lambda 0.02, "
                              "delta_shot 0.10); flagged when more than half of the seeds",
            "simultaneity": "each target is its own guarantee; no simultaneous guarantee over the three targets is claimed",
            "coverage_convention": "test coverage 0 where nothing is deployed (main value) and the seeds deployed by both; "
                                   "sd 0 -> no interval",
            "r37_1": "advantage: lower end > 0 and positive seeds >= 3/4 of the seeds; equal differences are the point itself",
            "quote_cells": {nm: ckey(*v) for nm, v in CELL_QUOTE.items()}}
        cnt = [0]
        out = S36.clean({"config": config, "provenance": prov, "regression": regression, "summary": summary,
                         "per_seed": per_seed}, cnt)
        out["provenance"]["non_finite_values_converted_to_null"] = cnt[0]
        S21.write_exclusive(out_path, out)
        log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
        return out
    finally:
        log.close()


if __name__ == "__main__":
    main()
