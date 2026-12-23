# -*- coding: utf-8 -*-
"""S32 - certification of the deployment shot budget: a test of the expected shots of each ladder configuration is added to
the selection rule of the joint grid.

Plan:  docs/03_protocols/06_audit_response_plan_v16.md section 1 (final; its SHA-256 is checked at the start and at the end of
       every run and the run is refused when it differs)
Audit: docs/05_review/33_fable_audit_plan_v16.md (required changes R2, R3; implementer traps 1 to 16; section 7.3 item 1)

Definitions (plan section 1):
  N_c: shots per input of configuration c. A fixed budget M has N_c = M; the ladder has N_c in {64, 128, 256, 512, 1024}.
  Cost hypothesis H_{c,B}: E[N_c] > B. A fixed budget with M <= B counts as cost-certified (a constant needs no test).
  Ladder p-value (LTT Proposition 1, Hoeffding-Bentkus): Z = (N_c - 64)/960 in [0, 1], b = (B - 64)/960, n = calibration size,
    zhat = calibration mean of Z, p_c(B) = min(exp(-n h1(min(zhat, b), b)), e P(Bin(n, b) <= ceil(n zhat))),
    h1(a, b) = a ln(a/b) + (1 - a) ln((1 - a)/(1 - b)) with 0 ln 0 = 0.
    B = 64 (b = 0): p = 1 and B = 1024 (b = 1): p = 0, both by convention, split off before the formula is evaluated.
    ceil(n zhat) in integer arithmetic: u_i = (N_i - 64)/64 in {0, 1, 3, 7, 15}, n zhat = (sum u)/15, ceil = (sum u + 14) // 15.
  Level: Bonferroni over the 60 ladder configurations, delta_B / 60 per configuration (p <= delta_B / 60, inclusive);
    delta_B = 0.01 (main) and 0.1, fixed before the run.
  Risk certification: unchanged (fs_d54): A1.config_decisions -> A1.binom_pvalues -> A1.fixed_sequence_reject(p,
    A1.primary_order(A1.LAMBDA_GRID), delta / 54), once per seed; it does not depend on the cost test.
  Selection at budget B: among the risk-certified configurations that are (fixed with M <= B) or (ladder with p_c(B) <=
    delta_B / 60), the largest calibration coverage, A1.select_and_deploy's tie rule. Implemented by passing the 18 x 20 array
    cost_B (fixed: M; ladder: calibration mean shots when cost-certified at B, otherwise infinity) to A1.select_and_deploy
    (unmodified) as `cal_cost`; only by_budget[str(B)] of that call is read (its other keys and its first return value are not
    used).
  Ladder shots per input: A1.ladder_decide(A1.ladder_sim(p_cal, default_rng(1000 + seed)), lambda, delta_shot); the mean must
    equal the config_decisions cost exactly (and the acceptance must equal config_decisions').

Regression and structural checks (any failure stops the run without output):
  (1) with the cost test switched off (cost_B = calibration mean shots for every ladder configuration) the by_budget (every key)
      equals the stored results/cc_s8_fs_levels_<tag>.json per_seed[].procedures.fs_d54.by_budget exactly, and n_certified,
      chain_prefix_len, alpha, n_cal and the level are equal;
  (2) at B in {128, 256, 512} a cost-certified ladder configuration has calibration mean shots < B, at B = 1024 <= B, at B = 64
      no ladder configuration is cost-certified; a seed with a stored B = 64 deployment has a deployment at every budget and both
      delta_B; a (seed, B) whose stored deployment is a fixed budget deploys the same configuration at both delta_B; the
      calibration coverage of the deployed configuration is at most the stored one (no deployment when none is stored); the
      candidate set at delta_B = 0.01 is contained in the one at delta_B = 0.1; at B = 1024 every ladder configuration is
      cost-certified and the deployment equals the stored one; p_c(B) is non-increasing over the five budgets for every
      configuration.

Usage:  python scripts/20_analysis/cc_s32_budget_certificate.py --tag q12_ts [--workers 2] [--checks-only] [--label X]
Tag registration lives in TAG_SEEDS and DATASET so that a thin runner (run_s32_s33.py) adds the third dataset before main().
Outputs are created exclusively and never overwritten. CPU only (numpy / scipy), one BLAS thread per process.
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
from pathlib import Path  # noqa: E402

import json  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.special import xlogy  # noqa: E402
from scipy.stats import binom  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402  (compare_by_budget)
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, seed_files, sha256_file, run_tasks, summ)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (write_exclusive, interval_side, free_memory_gb)

PLAN = "docs/03_protocols/06_audit_response_plan_v16.md section 1 (S32)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v16.md"
PLAN_SHA256 = "c6e6656e95525ad95985266d388503c49fad023b8c30d2413d089e533ca21616"
AUDIT_REL = "docs/05_review/33_fable_audit_plan_v16.md"
AUDIT_SHA256 = "88824fe0b42ad6c15729e60c1cc7e5935007060395a13849a61c9523f8b73b48"

# ---- tag registration (a thin runner may add entries; nothing else needs to change) -----------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb"}
MAIN_TAGS = ("q12_ts", "sb_ts")

# ---- fixed definitions (plan section 1) -------------------------------------------------------------------------------
DELTA_BS = (0.01, 0.1)
DELTA_B_MAIN = 0.01
N_LADDER = 60
JOINT_DIVISOR = 54
LEVEL = A1.DELTA_FWER / JOINT_DIVISOR
BUDGETS = list(A1.BUDGETS)
STAGES = [int(s) for s in A1.STAGES]
SHOT_MIN, SHOT_SPAN, U_DIV = 64, 960, 15
LADDER_C0 = len(A1.FIXED_MS) * A1.N_DSH                # first ladder chain (15)
TOL_SELECT = 1e-9                                      # A1.select_and_deploy's budget tolerance
assert len(A1.POLICIES) == 6 and A1.N_CHAINS == 18 and A1.N_LAM == 20 and A1.POLICIES[-1] == "ladder"
assert LADDER_C0 == 15 and (A1.N_CHAINS - LADDER_C0) * A1.N_LAM == N_LADDER
assert STAGES == [64, 128, 256, 512, 1024] and BUDGETS == STAGES and SHOT_MIN + SHOT_SPAN == STAGES[-1]


# ------------------------------------------------------------------------------------- the cost p-value
def sum_u(shots) -> int:
    """sum of u_i = (N_i - 64)/64 in {0, 1, 3, 7, 15} over the inputs, in integer arithmetic."""
    sh = np.asarray(shots, dtype=float)
    if not np.isin(sh, STAGES).all():
        raise SystemExit("internal: ladder shots outside the stage set")
    si = sh.astype(np.int64)
    return int(((si - SHOT_MIN) // SHOT_MIN).sum())


def ceil_n_zhat(su: int) -> int:
    """ceil(n zhat) = ceil(sum u / 15) in integer arithmetic (plan section 1)."""
    return (int(su) + U_DIV - 1) // U_DIV


def h1(a: float, b: float) -> float:
    """a ln(a/b) + (1 - a) ln((1 - a)/(1 - b)) with 0 ln 0 = 0, for 0 <= a <= b and 0 < b < 1."""
    return float(xlogy(a, a / b) + xlogy(1.0 - a, (1.0 - a) / (1.0 - b)))


def cost_pvalue(su: int, n: int, B) -> tuple:
    """Hoeffding-Bentkus p-value of H: E[N] > B from sum u over n inputs. Returns (p, which); which is 'hoeffding' or 'bentkus'
    (the term that gives the minimum; 'tie' when they are equal) or 'convention' at B = 64 (p = 1) and B = 1024 (p = 0)."""
    if B <= SHOT_MIN:
        return 1.0, "convention"
    if B >= STAGES[-1]:
        return 0.0, "convention"
    n = int(n)
    if n < 1:
        raise ValueError("n must be at least 1")
    b = (B - SHOT_MIN) / SHOT_SPAN
    zhat = int(su) / (U_DIV * n)
    t1 = math.exp(-n * h1(min(zhat, b), b))
    t2 = np.e * float(binom.cdf(ceil_n_zhat(su), n, b))
    if t1 < t2:
        return t1, "hoeffding"
    if t2 < t1:
        return t2, "bentkus"
    return t1, "tie"


def ladder_sum_u(p_cal, seed: int, acc, cost) -> np.ndarray:
    """sum u [3, 20] of the 60 ladder configurations (row = delta_shot index, column = lambda index) from
    A1.ladder_decide on a fresh default_rng(1000 + seed) A1.ladder_sim record; its mean shots must equal the config_decisions
    cost and its acceptance the config_decisions acceptance exactly."""
    su = np.zeros((A1.N_DSH, A1.N_LAM), dtype=np.int64)
    traj = A1.ladder_sim(p_cal, np.random.default_rng(A1.SEED_CAL + seed))
    for j, dsh in enumerate(A1.DSHOT_GRID):
        c = LADDER_C0 + j
        for h, lam in enumerate(A1.LAMBDA_GRID):
            a, _p, sh = A1.ladder_decide(traj, lam, dsh)
            if float(sh.mean()) != float(cost[c, h]):
                raise SystemExit(f"REGRESSION FAILED seed {seed}: ladder mean shots {float(sh.mean())!r} at chain {c}, lambda "
                                 f"{float(lam)} differ from config_decisions {float(cost[c, h])!r}")
            if acc is not None and not np.array_equal(a, acc[c, h]):
                raise SystemExit(f"REGRESSION FAILED seed {seed}: ladder acceptance at chain {c}, lambda {float(lam)} differs "
                                 f"from config_decisions")
            su[j, h] = sum_u(sh)
    return su


def pvalue_table(su, n: int) -> tuple:
    """p_c(B) and the minimising term for the 60 ladder configurations at the five budgets: dicts B -> [3, 20]."""
    pv, which = {}, {}
    for B in BUDGETS:
        P = np.zeros(su.shape)
        W = np.empty(su.shape, dtype=object)
        for idx in np.ndindex(su.shape):
            P[idx], W[idx] = cost_pvalue(int(su[idx]), n, B)
        pv[B], which[B] = P, W
    return pv, which


def monotone_problems(pv: dict) -> list:
    """p_c(B) must be non-increasing over the five budgets for every configuration."""
    bad = []
    for a, b in zip(BUDGETS[:-1], BUDGETS[1:]):
        viol = np.argwhere(pv[b] > pv[a])
        for j, h in viol[:4]:
            bad.append(f"p at B={b} {pv[b][j, h]!r} exceeds p at B={a} {pv[a][j, h]!r} (dshot index {j}, lambda index {h})")
    return bad


def cost_array(cost, ladder_pass) -> np.ndarray:
    """cost_B [18, 20]: the fixed chains keep M, a ladder configuration keeps its calibration mean shots when it passes the cost
    test at B and gets infinity otherwise."""
    out = np.asarray(cost, dtype=float).copy()
    lad = out[LADDER_C0:]
    lad[~np.asarray(ladder_pass, dtype=bool)] = np.inf
    out[LADDER_C0:] = lad
    return out


def candidate_mask(cert, cost_B, B) -> np.ndarray:
    """Candidates of A1.select_and_deploy at B: risk-certified with cost <= B + 1e-9."""
    return np.asarray(cert, dtype=bool) & (np.asarray(cost_B, dtype=float) <= B + TOL_SELECT)


def config_index(pol: str, lam: float, dsh: float) -> tuple:
    """(chain, lambda index) of a configuration in A1's layout (chain = policy index x 3 + delta_shot index)."""
    pi = list(A1.POLICIES).index(pol)
    js = [j for j, d in enumerate(A1.DSHOT_GRID) if float(d) == float(dsh)]
    hs = [h for h, x in enumerate(A1.LAMBDA_GRID) if float(x) == float(lam)]
    if len(js) != 1 or len(hs) != 1:
        raise SystemExit(f"internal: configuration ({pol}, {lam}, {dsh}) is not on the joint grid")
    return pi * A1.N_DSH + js[0], hs[0]


# ------------------------------------------------------------------------------------- per seed
def _key(x):
    return None if x is None else (x["policy"], x["lambda"], x["dshot"])


def deployment_record(x: dict, B: int, pv: dict, which: dict, stored) -> dict:
    """One deployment (A1.select_and_deploy's by_budget entry) with the cost p-value of a ladder configuration."""
    if x is None:
        return None
    c, h = config_index(x["policy"], x["lambda"], x["dshot"])
    lad = x["policy"] == "ladder"
    return {"policy": x["policy"], "lambda": x["lambda"], "dshot": x["dshot"], "cal_cov": x["cal_cov"],
            "cal_mean_shots": x["cal_cost"],
            "p_cost": float(pv[B][c - LADDER_C0, h]) if lad else None,
            "p_cost_min_term": str(which[B][c - LADDER_C0, h]) if lad else None,
            "test_cov": x["test_cov"], "test_risk": x["test_risk"], "test_mean_shots": x["test_cost"],
            "held": bool(x["held"]), "test_mean_shots_at_or_below_B": bool(x["test_cost"] <= B),
            "same_configuration_as_stored_fs_d54": bool(stored is not None and _key(stored) == _key(x))}


def analyse_seed(d, seed: int, stored_s8: dict) -> dict:
    """Risk certification once, the cost-test-off regression, the cost p-values, the two delta_B selections and the
    structural checks for one seed."""
    yc = np.asarray(d["y_cal"]).astype(int)
    n_cal = len(yc)
    alpha = A1.alpha_from_dev(d)
    pc, pt = np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])
    yt = np.asarray(d["y_test"]).astype(int)
    st54 = stored_s8["procedures"]["fs_d54"]
    st_by = st54["by_budget"]
    bad = []
    if alpha != stored_s8["alpha"]:
        bad.append(f"alpha {alpha!r} vs stored {stored_s8['alpha']!r}")
    if n_cal != stored_s8["n_cal"]:
        bad.append(f"n_cal {n_cal} vs stored {stored_s8['n_cal']}")
    if float(st54["level"]) != LEVEL:
        bad.append(f"stored level {st54['level']!r} vs delta/54 {LEVEL!r}")
    acc, err, cost = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    m = acc.sum(-1)
    k = err.sum(-1)
    su = ladder_sum_u(pc, seed, acc, cost)
    del acc, err
    p = A1.binom_pvalues(k, m, alpha)
    cert = A1.fixed_sequence_reject(p, A1.primary_order(A1.LAMBDA_GRID), LEVEL)
    certified, by0 = A1.select_and_deploy(cert, m, n_cal, cost, pt, yt, seed, alpha)
    prefix = {A1.CHAIN_LABELS[c]: int(cert[c].sum()) for c in range(A1.N_CHAINS)}
    if len(certified) != st54["n_certified"]:
        bad.append(f"n_certified {len(certified)} vs stored {st54['n_certified']}")
    if prefix != st54["chain_prefix_len"]:
        bad.append("chain_prefix_len differs from the stored one")
    bad += [f"cost test off: {x}" for x in S8.compare_by_budget(by0, st_by)]
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} vs stored S8 fs_d54 (no output written): " + " | ".join(bad[:6]))
    pv, which = pvalue_table(su, n_cal)
    mono = monotone_problems(pv)
    if mono:
        raise SystemExit(f"STRUCTURAL CHECK FAILED seed {seed} (no output written): p_c(B) increases in B: " + " | ".join(mono))
    lad_cost = np.asarray(cost[LADDER_C0:], dtype=float)
    lad_cert = np.asarray(cert[LADDER_C0:], dtype=bool)
    sp = []
    by_db, cands = {}, {}
    for dB in DELTA_BS:
        thr = dB / N_LADDER
        rows, n_cc, n_ccr = {}, {}, {}
        for B in BUDGETS:
            passed = pv[B] <= thr
            if B == STAGES[0]:
                if passed.any():
                    sp.append(f"delta_B {dB} B={B}: {int(passed.sum())} ladder configurations cost-certified")
            elif B == STAGES[-1]:
                if not passed.all():
                    sp.append(f"delta_B {dB} B={B}: not every ladder configuration is cost-certified")
                if not (lad_cost[passed] <= B).all():
                    sp.append(f"delta_B {dB} B={B}: a cost-certified ladder configuration has mean shots above B")
            elif not (lad_cost[passed] < B).all():
                sp.append(f"delta_B {dB} B={B}: a cost-certified ladder configuration has mean shots >= B")
            cB = cost_array(cost, passed)
            cands[(dB, B)] = candidate_mask(cert, cB, B)
            _c, byB = A1.select_and_deploy(cert, m, n_cal, cB, pt, yt, seed, alpha)
            x = byB[str(B)]
            s = st_by.get(str(B))
            if B == STAGES[-1] and S8.compare_by_budget({str(B): x}, {str(B): s}):
                sp.append(f"delta_B {dB} B={B}: the deployment differs from the stored one")
            if s is None and x is not None:
                sp.append(f"delta_B {dB} B={B}: a deployment where none is stored")
            if s is not None and x is not None and x["cal_cov"] > s["cal_cov"]:
                sp.append(f"delta_B {dB} B={B}: calibration coverage {x['cal_cov']} above the stored {s['cal_cov']}")
            if s is not None and s["policy"] != "ladder" and _key(x) != _key(s):
                sp.append(f"delta_B {dB} B={B}: the stored fixed deployment {_key(s)} changes to {_key(x)}")
            if st_by.get(str(STAGES[0])) is not None and x is None:
                sp.append(f"delta_B {dB} B={B}: no deployment although a B=64 deployment is stored")
            rows[str(B)] = deployment_record(x, B, pv, which, s)
            n_cc[str(B)] = int(passed.sum())
            n_ccr[str(B)] = int((passed & lad_cert).sum())
        by_db[str(dB)] = {"level_per_ladder_configuration": thr, "by_budget": rows,
                          "n_cost_certified_ladder": n_cc, "n_cost_and_risk_certified_ladder": n_ccr}
    lo, hi = DELTA_BS
    for B in BUDGETS:
        if (cands[(lo, B)] & ~cands[(hi, B)]).any():
            sp.append(f"B={B}: a candidate at delta_B {lo} is not a candidate at delta_B {hi}")
    if sp:
        raise SystemExit(f"STRUCTURAL CHECK FAILED seed {seed} (no output written): " + " | ".join(sp[:6]))
    ladder = []
    for j, dsh in enumerate(A1.DSHOT_GRID):
        for h, lam in enumerate(A1.LAMBDA_GRID):
            ladder.append({"chain": A1.CHAIN_LABELS[LADDER_C0 + j], "lambda": float(lam), "dshot": float(dsh),
                           "risk_certified": bool(lad_cert[j, h]), "cal_mean_shots": float(lad_cost[j, h]),
                           "sum_u": int(su[j, h]),
                           "p": {str(B): float(pv[B][j, h]) for B in BUDGETS},
                           "min_term": {str(B): str(which[B][j, h]) for B in BUDGETS}})
    return {"seed": seed, "alpha": alpha, "n_cal": n_cal, "n_test": int(len(yt)), "n_certified": len(certified),
            "chain_prefix_len": prefix, "ladder": ladder, "by_delta_B": by_db, "stored_fs_d54": st_by}


# ------------------------------------------------------------------------------------- worker task
def seed_task(t: dict) -> dict:
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    return analyse_seed(d, seed, t["stored_s8"])


# ------------------------------------------------------------------------------------- summaries
def paired_summary(values) -> dict:
    """Mean and two-sided 95% t interval of same-seed differences (plan section 0 item 8). When every difference is the same
    (standard deviation 0) no interval is computed and the status reads 'all seeds: difference 0' (or that value)."""
    x = [float(v) for v in values]
    if not x:
        return {"n": 0, "mean": None, "sd": None, "ci95_t": None, "status": "no seeds", "interval_side": None}
    s = S17.summ(x)
    out = {"n": s["n"], "mean": s["mean"], "sd": s["sd"], "ci95_t": s["ci95_t"], "status": "computed",
           "n_positive": int(sum(v > 0 for v in x)), "n_negative": int(sum(v < 0 for v in x)),
           "n_zero": int(sum(v == 0 for v in x))}
    if s["n"] < 2:
        out.update({"ci95_t": None, "status": "n < 2: no interval"})
    elif len(set(x)) == 1 or s["sd"] == 0:
        out.update({"sd": 0.0, "ci95_t": None,
                    "status": ("all seeds: difference 0" if x[0] == 0 else f"all seeds: the same difference {x[0]!r}")})
    out["interval_side"] = S21.interval_side(out["ci95_t"]) if out["ci95_t"] is not None else None
    return out


def _mean(v):
    v = [float(x) for x in v]
    return float(np.mean(v)) if v else None


def _budget_counts(pairs: list, B: int) -> dict:
    """Counts over (seed row, deployment) pairs of one budget; the deployment dicts carry policy, test_risk and a test mean shots
    key (test_mean_shots for the new records, test_cost for the stored A1 records)."""
    dep = [(r, x) for r, x in pairs if x is not None]
    shots = [x.get("test_mean_shots", x.get("test_cost")) for _r, x in dep]
    cnt = {}
    for _r, x in dep:
        cnt[x["policy"]] = cnt.get(x["policy"], 0) + 1
    return {"deployed_seeds": len(dep), "undeployed_seeds": [r["seed"] for r, x in pairs if x is None],
            "selection_counts": cnt, "n_ladder": int(cnt.get("ladder", 0)),
            "mean_test_cov_all_seeds": float(np.mean([x["test_cov"] if x is not None else 0.0 for _r, x in pairs])),
            "mean_test_cov_deployed": _mean([x["test_cov"] for _r, x in dep]),
            "n_test_risk_at_or_below_alpha": int(sum(x["test_risk"] is not None and x["test_risk"] <= r["alpha"]
                                                     for r, x in dep)),
            "n_test_risk_undefined": int(sum(x["test_risk"] is None for _r, x in dep)),
            "n_test_mean_shots_at_or_below_B": int(sum(v <= B for v in shots)),
            "n_ladder_test_mean_shots_at_or_below_B": int(sum(v <= B for v, (_r, x) in zip(shots, dep)
                                                             if x["policy"] == "ladder")),
            "max_test_mean_shots_over_B": (max(v / B for v in shots) if shots else None),
            "mean_test_mean_shots": _mean(shots)}


def _five(kb: dict) -> dict:
    keys = ("deployed_seeds", "n_ladder", "n_test_risk_at_or_below_alpha", "n_test_mean_shots_at_or_below_B",
            "n_ladder_test_mean_shots_at_or_below_B")
    return {f"{k}_five_budgets": int(sum(kb[str(B)][k] for B in BUDGETS)) for k in keys}


def summarise(rows: list) -> dict:
    stored = {}
    for B in BUDGETS:
        stored[str(B)] = _budget_counts([(r, r["stored_fs_d54"].get(str(B))) for r in rows], B)
    out = {"n_seeds": len(rows), "stored_fs_d54": {"by_budget": stored, "five_budgets": _five(stored)}, "by_delta_B": {}}
    for dB in DELTA_BS:
        kb = {}
        for B in BUDGETS:
            pairs = [(r, r["by_delta_B"][str(dB)]["by_budget"][str(B)]) for r in rows]
            blk = _budget_counts(pairs, B)
            st = [r["stored_fs_d54"].get(str(B)) for r in rows]
            d_all = [((x["test_cov"] if x is not None else 0.0) - (s["test_cov"] if s is not None else 0.0))
                     for (_r, x), s in zip(pairs, st)]
            d_both = [x["test_cov"] - s["test_cov"] for (_r, x), s in zip(pairs, st) if x is not None and s is not None]
            changed = [r["seed"] for (r, x), s in zip(pairs, st) if _key(x) != _key(s)]
            blk.update({
                "test_cov_difference_vs_stored_fs_d54_all_seeds": paired_summary(d_all),
                "test_cov_difference_vs_stored_fs_d54_both_deployed": paired_summary(d_both),
                "n_seeds_configuration_differs_from_stored": len(changed), "seeds_configuration_differs_from_stored": changed,
                "mean_n_cost_certified_ladder": _mean([r["by_delta_B"][str(dB)]["n_cost_certified_ladder"][str(B)]
                                                       for r in rows]),
                "mean_n_cost_and_risk_certified_ladder": _mean([r["by_delta_B"][str(dB)]["n_cost_and_risk_certified_ladder"]
                                                                [str(B)] for r in rows]),
                "stored_fs_d54": {k: stored[str(B)][k] for k in ("deployed_seeds", "n_ladder", "mean_test_cov_all_seeds",
                                                                  "n_test_risk_at_or_below_alpha",
                                                                  "n_test_mean_shots_at_or_below_B",
                                                                  "n_ladder_test_mean_shots_at_or_below_B",
                                                                  "max_test_mean_shots_over_B")}})
            kb[str(B)] = blk
        out["by_delta_B"][str(dB)] = {"level_per_ladder_configuration": dB / N_LADDER, "by_budget": kb,
                                      "five_budgets": _five(kb),
                                      "n_seed_budget_configuration_differs_from_stored": int(
                                          sum(kb[str(B)]["n_seeds_configuration_differs_from_stored"] for B in BUDGETS))}
    return out


# ------------------------------------------------------------------------------------- driver helpers
def thread_env() -> dict:
    return {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def json_safe(obj):
    """Non-finite floats to None (the output is written with allow_nan=False); returns (object, number converted)."""
    n = 0

    def rec(x):
        nonlocal n
        if isinstance(x, float) and not math.isfinite(x):
            n += 1
            return None
        if isinstance(x, dict):
            return {k: rec(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [rec(v) for v in x]
        return x
    out = rec(obj)
    return out, n


def _stored_rows(path: Path, seeds: list):
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = {int(r["seed"]): r for r in blob["per_seed"]}
    if sorted(rows) != list(seeds):
        raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {path.name} differ from the plan {list(seeds)}")
    return blob, rows


def check_plan() -> str:
    got = S17.sha256_file(ROOT / PLAN_REL)
    if got != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {got} differs from the embedded {PLAN_SHA256}")
    return got


def build_parser():
    ap = argparse.ArgumentParser(description="S32: certification of the deployment shot budget (Hoeffding-Bentkus cost test)")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S8 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (at most 4)")
    ap.add_argument("--min-free-gb", type=float, default=1.0, help="refuse to start with less free memory than this")
    ap.add_argument("--label", default=None, help="writes cc_s32_budget_certificate_<tag>_<label>.json (a repeated run)")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression and structural checks only; nothing new is printed and nothing is written")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    out_path = od / (f"cc_s32_budget_certificate_{tag}" + (f"_{a.label}" if a.label else "") + ".json")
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
    s8_path = rd / f"cc_s8_fs_levels_{tag}.json"
    _blob, s8_rows = _stored_rows(s8_path, seeds)
    mem0 = S21.free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")

    def log(msg):
        print(msg, flush=True)

    t0 = time.time()
    t_start = _dt.datetime.now().isoformat(timespec="seconds")
    log(f"S32 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads={thread_env()} | free memory "
        f"{mem0} GB | plan SHA-256 matches | {'CHECKS ONLY' if a.checks_only else 'full run'} | start {t_start}")
    tasks = [{"h": "-", "seed": s, "dump": str(dumps[s]),
              "stored_s8": {k: s8_rows[s][k] for k in ("alpha", "n_cal", "procedures")}} for s in seeds]
    res = S17.run_tasks(seed_task, tasks, a.workers, "seeds", log)
    rows = [res[("-", s)] for s in seeds]
    # ---- every per-seed regression and structural check has passed (a failed check raised before this line)
    regression = {
        "cost_test_off_equals_stored_S8_fs_d54": {
            "compared": "by_budget (every key, exact) for every seed and budget, n_certified, chain_prefix_len, alpha, n_cal, "
                        "level vs cc_s8_fs_levels_<tag>.json per_seed[].procedures.fs_d54", "n_seeds": len(rows),
            "exact": True, "pass": True},
        "ladder_cal_mean_shots_equal_config_decisions_cost": {"n_configurations": N_LADDER * len(rows), "exact": True,
                                                              "acceptance_equal": True, "pass": True},
        "structural": {"B_128_256_512_cost_certified_mean_shots_below_B": True, "B_1024_cost_certified_mean_shots_at_most_B": True,
                       "B_64_no_cost_certified_ladder": True, "stored_B64_deployment_implies_deployment_everywhere": True,
                       "stored_fixed_deployment_unchanged": True, "cal_cov_at_most_stored": True,
                       "candidates_delta_B_0.01_within_0.1": True, "B_1024_all_ladder_cost_certified_and_deployment_equal": True,
                       "p_cost_non_increasing_in_B": True, "pass": True}}
    log(f"  PASS cost test off equals the stored S8 fs_d54 exactly ({len(rows)} seeds x {len(BUDGETS)} budgets); ladder mean "
        f"shots equal config_decisions ({N_LADDER * len(rows)} configurations); structural checks pass")
    if a.checks_only:
        log(f"checks only: all checks pass ({time.time() - t0:.1f}s); nothing new printed, nothing written")
        return {"regression": regression}
    summary = summarise(rows)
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
        "role": ("confirmation seeds: descriptive values (already opened test split; no verdict is re-judged)"
                 if tag.endswith("_cf") else ("main tag: descriptive values on the already opened test split" if tag in MAIN_TAGS
                                              else "third dataset: descriptive values, not a judged item (D44 verdict "
                                                   "unchanged)")),
        "shots_variable": "N_c: shots per input of configuration c; fixed budget M: N_c = M; ladder: N_c in {64, 128, 256, "
                          "512, 1024}",
        "cost_hypothesis": "H_{c,B}: E[N_c] > B; a fixed budget with M <= B counts as cost-certified (constant, no test)",
        "cost_pvalue": "Hoeffding-Bentkus (LTT Proposition 1, angelopoulos2025ltt): Z = (N_c - 64)/960, b = (B - 64)/960, "
                       "zhat = calibration mean of Z, p = min(exp(-n h1(min(zhat, b), b)), e P(Bin(n, b) <= ceil(n zhat))), "
                       "h1(a, b) = a ln(a/b) + (1 - a) ln((1 - a)/(1 - b)), 0 ln 0 = 0; B = 64: p = 1 and B = 1024: p = 0 by "
                       "convention (min_term 'convention'); ceil(n zhat) = (sum u + 14) // 15 with u = (N - 64)/64",
        "assumptions": "the cost test uses (A1), (A3), (A4), (A5) of the manuscript: with fixed weights, the same Born "
                       "distribution on calibration and deployment, i.i.d. inputs and measurement randomness independent "
                       "across inputs, the shots per input N_c of configuration c are i.i.d. over the calibration inputs and "
                       "distributed as on deployment inputs; the dependence from the 60 configurations sharing one "
                       "calibration shot record is covered by Bonferroni, the dependence on the risk test by the union bound",
        "level": "Bonferroni over the 60 ladder configurations: p_c(B) <= delta_B / 60 (inclusive); delta_B in {0.01 (main), "
                 "0.1}, fixed before the run",
        "simultaneity_over_budgets": "p_c(B) is non-increasing in B (checked for every configuration), so the error "
                                     "probability delta_B / 60 of one configuration covers the five budgets at once",
        "risk_certification": "unchanged fs_d54: A1.config_decisions -> A1.binom_pvalues -> A1.fixed_sequence_reject(p, "
                              "A1.primary_order(LAMBDA_GRID), delta/54); independent of the cost test",
        "selection": "A1.select_and_deploy (unmodified) per budget with cal_cost = cost_B (fixed: M; ladder: calibration "
                     "mean shots if p_c(B) <= delta_B/60, else infinity); only by_budget[str(B)] of that call is read",
        "guarantee": "with probability at least 1 - delta - delta_B over the calibration data, at all five budgets the deployed "
                     "configuration has selective risk at most alpha and expected shots at most B (union bound of the risk "
                     "side delta and the cost side delta_B); the main risk guarantee alone stays 1 - delta. The certificate "
                     "is about the expected shots; the test mean shots are a sample value",
        "delta_Bs": list(DELTA_BS), "delta_B_main": DELTA_B_MAIN, "n_ladder_configurations": N_LADDER,
        "budgets": BUDGETS, "level_per_chain_risk": LEVEL, "delta": A1.DELTA_FWER, "alpha_scale": A1.ALPHA_SCALE,
        "streams": {"cal": "fresh default_rng(1000 + seed) per policy (A1.config_decisions); ladder shots per input from a "
                           "fresh default_rng(1000 + seed) A1.ladder_sim record",
                    "test": "fresh default_rng(2000 + seed) per deployed configuration (A1.select_and_deploy)"},
        "test_mean_shots_at_or_below_B": "test_cost <= B (no tolerance); a fixed budget has test_cost = M exactly",
        "held": "A1's held flag: test risk <= alpha (False when the test risk is undefined)",
        "paired_interval": "same-seed difference against the stored fs_d54 deployment, two-sided 95% t interval over seeds; "
                           "all seeds with coverage 0 where nothing is deployed (main value) and the seeds deployed by both; "
                           "every difference equal (sd 0) -> no interval ('all seeds: difference 0' or that value)"}
    out = {"config": config,
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}", "script_sha256": script_sha,
                          "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
                          "command_line": [Path(sys.executable).name] + (list(argv) if argv is not None else sys.argv[1:]),
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "thread_env": thread_env(), "workers": a.workers,
                          "free_memory_gb_at_start": mem0,
                          "plan_sha256": plan_sha, "plan_sha256_embedded": PLAN_SHA256,
                          "audit_sha256": audit_sha, "audit_sha256_embedded": AUDIT_SHA256,
                          "modules": mh, "stored_file_sha256": {s8_path.name: S17.sha256_file(s8_path)},
                          "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": regression, "summary": summary, "per_seed": rows}
    out, n_conv = json_safe(out)
    out["provenance"]["non_finite_values_converted_to_null"] = n_conv
    S21.write_exclusive(out_path, out)
    for dB in DELTA_BS:
        s = summary["by_delta_B"][str(dB)]
        b = s["by_budget"]["256"]
        f5 = s["five_budgets"]
        log(f"  delta_B {dB}: B=256 deployed {b['deployed_seeds']} ladder {b['n_ladder']} cov (all seeds) "
            f"{b['mean_test_cov_all_seeds']:.4f} | test mean shots <= B {f5['n_test_mean_shots_at_or_below_B_five_budgets']}/"
            f"{f5['deployed_seeds_five_budgets']} | risk <= alpha {f5['n_test_risk_at_or_below_alpha_five_budgets']}")
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
