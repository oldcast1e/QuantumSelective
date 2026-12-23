# -*- coding: utf-8 -*-
"""S29 - a charge per measurement round in the selection cost of the joint grid, and the rounds of the comparison-grid families.

Plan:  docs/03_protocols/06_audit_response_plan_v15.md section 1 (final; its SHA-256 is checked at every run and the run is
       refused when it differs)
Audit: docs/05_review/31_fable_audit_plan_v15.md (required changes R1 to R3, R13, R14; implementer traps 1 to 16)

Main part (joint grid of 360 configurations, main procedure fs_d54):
  rounds of an input: a fixed budget uses 1 round; the ladder uses the index of the stage at which it stopped (64 -> 1, 128 -> 2,
  256 -> 3, 512 -> 4, 1024 -> 5; deferred at the last stage or unresolved -> 5), read from the shots returned by
  `A1.ladder_decide` (np.searchsorted(STAGES, shots) + 1).
  cost_kappa(c) = calibration mean shots + kappa x calibration mean rounds, kappa in {0, 16, 64, 256} shot equivalents per round,
  fixed before the run (16 = the smallest measurement batch of S23, 64 = the first ladder stage and the smallest fixed budget,
  256 = the main budget). The representative value is kappa = 64 and is not changed after the results.
  Budget test: the shifted cost s_kappa(c) = calibration mean shots + kappa x (calibration mean rounds - 1) <= B + 1e-9, which is
  cost_kappa(c) <= B + kappa (a charge of kappa shots for every round after the first). The mean rounds of a fixed budget are set
  to exactly 1 and not recomputed (s_kappa = M). B in {64, 128, 256, 512, 1024}.
  Certification (does not depend on kappa): A1.config_decisions -> A1.binom_pvalues -> A1.fixed_sequence_reject(p,
  A1.primary_order(A1.LAMBDA_GRID), delta / 54), once per seed. Selection: A1.select_and_deploy, unmodified, with the 18 x 20
  array s_kappa passed as `cal_cost`: among the certified configurations with s_kappa <= B + 1e-9 the one with the largest
  calibration coverage, A1's tie order. Its returned "cal_cost" is s_kappa and is stored as "cal_shifted_cost_s_kappa".
  Calibration mean rounds of the 60 ladder configurations: A1.ladder_decide(A1.ladder_sim(p_cal, default_rng(1000 + seed)),
  lambda, delta_shot); the mean shots of the same call must equal the config_decisions cost exactly. Test mean rounds of a deployed
  configuration: the configuration redrawn with default_rng(2000 + seed); its test coverage, risk and mean shots must equal the
  by_budget values exactly (a fixed budget is redrawn as well and has 1 round).

Part (b), block "families" (comparison grid, no new certification): the S23 families Q0p, Q1, Q2, Q3, Q4a, Q4b at the stored
  configuration of results/cc_s23_sequential_baselines_<tag>.json per_seed[].families[F], and the S6 policies E (ladder) and
  C (early-deferral ladder ED) at the stored configuration of results/cc_s6_early_deferral_<tag>.json per_seed[].policies.
  S23 families: S23.build_tables (once per process, shared by all tags) -> S23.grid16_record(p[:, 1], default_rng(2000 + seed))
  -> S23.family_mats -> S23.stop_decide (calibration record: 1000 + seed). E and C: one record E2.ladder_sim(p,
  default_rng(base + seed)) per split, E2.ladder_decide and S6.decide_C.
  Rounds of an input = number of the family's check times <= its stopping time (np.searchsorted(times, shots, side="right")):
  unresolved inputs and inputs stopped at the last time count all check times (Q0p, E, C 5; Q1 9; Q2, Q3 61; Q4a 27; Q4b 64), an
  input deferred by an empty intersection counts the times up to that time. One check time counts as one round (the shots
  between two check times are sent as one batch).
  tcost_kappa(F) = test mean shots + kappa x test mean rounds, kappa in {16, 64, 256}; the same values on the calibration record are
  stored. Same-seed differences: S23 families against Q0p, C against E (each pair shares one record), over the seeds where both
  are certified (the number is reported).

Regression (any difference stops the run without output):
  main: at kappa = 0 the by_budget (every key) of every seed and budget equals the stored results/cc_s8_fs_levels_<tag>.json
    per_seed[].procedures.fs_d54.by_budget exactly, and n_certified, chain_prefix_len, alpha, n_cal are equal. Structural checks:
    a (seed, B) that deploys a fixed budget at kappa = 0 deploys the same configuration at every kappa; the calibration coverage of
    the deployed configuration does not increase with kappa; every (seed, B, kappa) has a deployment; the kappa = 0 ladder
    deployments of the two main tags at B >= 256 add up to 48 (this tag's computed value plus the other main tag's stored S8).
  part (b): the rebuilt tables' S23.table_digest equals the stored S23 provenance.tables.digest_sha256; per S23 family the test
    coverage, test mean shots, test risk, n_test_early_deferral, empty-intersection deferrals (calibration and test), calibration
    acceptance and c_s equal the stored S23 values within 1e-12; E and C: test coverage, test mean shots, stop_stage_accepted and
    stop_stage_not_accepted equal the stored S6 values; C's calibration mean shots equal the stored
    results/cc_s26_ed_matched_cost_<tag>.json per_seed[].ED.c_s and E's the stored S11 c_s_ladder_cal_shots within 1e-12.

Usage:  python scripts/20_analysis/cc_s29_round_charge.py --tag q12_ts [--workers 2] [--checks-only] [--label X]
Tag registration lives in TAG_SEEDS and DATASET so that a thin runner (run_s29_s31.py) adds the third dataset before main() and
can inject the S23 tables (built once) through main(argv, tables=...). Outputs are created exclusively and never overwritten.
CPU only (numpy / scipy), one BLAS thread per process; the worker pool only splits the independent seeds.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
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
import cc_e2_heterogeneity as E2  # noqa: E402  (frozen)
import cc_s6_early_deferral as S6  # noqa: E402  (frozen; decide_C, deploy_record, t_interval, describe)
import cc_s8_fs_levels as S8  # noqa: E402  (compare_by_budget)
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, seed_files, sha256_file)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (write_exclusive)
import cc_s23_sequential_baselines as S23  # noqa: E402  (tables, records, stop_decide, run_pool)

PLAN = "docs/03_protocols/06_audit_response_plan_v15.md section 1 (S29)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v15.md"
PLAN_SHA256 = "e7df56e7a9242bbbd05deffc5569f7db2efdfa3bb765d5dcf399729e401cc4b3"
AUDIT_REL = "docs/05_review/31_fable_audit_plan_v15.md"
AUDIT_SHA256 = "20c6987873befc5015f0a252201b3d663ccc7e697a199344a707b90bd4d95da1"

# ---- tag registration (a thin runner may add entries; nothing else needs to change) -----------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb"}
MAIN_TAGS = ("q12_ts", "sb_ts")

# ---- fixed definitions (plan section 1) -------------------------------------------------------------------------------
KAPPAS = (0, 16, 64, 256)
KAPPA_REPRESENTATIVE = 64
KAPPAS_FAMILIES = (16, 64, 256)
JOINT_DIVISOR = 54
LEVEL = A1.DELTA_FWER / JOINT_DIVISOR
BUDGETS = list(A1.BUDGETS)
RULE_BUDGETS = (256, 512, 1024)
EXPECTED_MAIN_LADDER_K0 = 48                           # manuscript IV-B: ladder deployments at B >= 256, both main tags
STAGES = [int(s) for s in A1.STAGES]
TOL = 1e-12
FAMILIES_B = list(S23.FAMILIES) + ["E", "C"]
N_TIMES = {"Q0p": 5, "Q1": 9, "Q2": 61, "Q3": 61, "Q4a": 27, "Q4b": 64, "E": 5, "C": 5}
FAMILY_BASE = {**{F: "Q0p" for F in S23.COMPARED}, "C": "E"}
S23_KEYS_FLOAT = ("test_cov", "test_shots", "test_risk", "c_s")
S23_KEYS_INT = ("cal_accepted", "n_test_early_deferral")
assert len(A1.POLICIES) == 6 and A1.N_CHAINS == 18 and A1.N_LAM == 20
assert all(len(S23.family_times(F)) == N_TIMES[F] for F in S23.FAMILIES)


# ------------------------------------------------------------------------------------- small pure helpers
def ladder_rounds(shots) -> np.ndarray:
    """Stage index of every input (64 -> 1, ..., 1024 -> 5) from the shots returned by the ladder."""
    sh = np.asarray(shots, dtype=float)
    if not np.isin(sh, STAGES).all():
        raise SystemExit("internal: ladder shots outside the stage set")
    return np.searchsorted(np.asarray(STAGES, dtype=float), sh) + 1


def family_rounds(times, shots) -> np.ndarray:
    """Number of check times <= the stopping time of every input (np.searchsorted(times, shots, side='right'))."""
    t = np.asarray(times, dtype=float)
    sh = np.asarray(shots, dtype=float)
    if not np.isin(sh, t).all():
        raise SystemExit("internal: a stopping time is not a check time of the family")
    return np.searchsorted(t, sh, side="right")


def shifted_cost(cost, rounds, kappa: float) -> np.ndarray:
    """s_kappa = mean shots + kappa x (mean rounds - 1) (plan section 1)."""
    return np.asarray(cost, dtype=float) + float(kappa) * (np.asarray(rounds, dtype=float) - 1.0)


def paired_summary(values) -> dict:
    """Mean and two-sided 95% t interval of same-seed differences; when the standard deviation is 0 no interval is computed."""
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


def _mean(v):
    v = [float(x) for x in v]
    return float(np.mean(v)) if v else None


# ------------------------------------------------------------------------------------- main part
def config_index(pol: str, lam: float, dsh: float) -> tuple:
    """(chain, hypothesis) of a configuration in A1's layout (chain = policy index x 3 + delta_shot index)."""
    pi = list(A1.POLICIES).index(pol)
    js = [j for j, d in enumerate(A1.DSHOT_GRID) if float(d) == float(dsh)]
    hs = [h for h, x in enumerate(A1.LAMBDA_GRID) if float(x) == float(lam)]
    if len(js) != 1 or len(hs) != 1:
        raise SystemExit(f"internal: configuration ({pol}, {lam}, {dsh}) is not on the joint grid")
    return pi * A1.N_DSH + js[0], hs[0]


def calibration_rounds(p_cal, seed: int, cost) -> np.ndarray:
    """Mean calibration rounds [18, 20]: 1.0 exactly for the fixed chains; the ladder chains from A1.ladder_decide on a fresh
    default_rng(1000 + seed) record, whose mean shots must equal `cost` exactly."""
    rounds = np.ones((A1.N_CHAINS, A1.N_LAM))
    traj = A1.ladder_sim(p_cal, np.random.default_rng(A1.SEED_CAL + seed))
    pi = len(A1.FIXED_MS)
    for j, dsh in enumerate(A1.DSHOT_GRID):
        c = pi * A1.N_DSH + j
        for h, lam in enumerate(A1.LAMBDA_GRID):
            _a, _p, sh = A1.ladder_decide(traj, lam, dsh)
            if float(sh.mean()) != float(cost[c, h]):
                raise SystemExit(f"REGRESSION FAILED seed {seed}: ladder mean shots {float(sh.mean())!r} at chain {c}, lambda "
                                 f"{float(lam)} differ from config_decisions {float(cost[c, h])!r}")
            rounds[c, h] = float(ladder_rounds(sh).mean())
    return rounds


def test_redraw(p_test, y_test, pol: str, lam: float, dsh: float, seed: int) -> dict:
    """Test decisions of one configuration from a fresh default_rng(2000 + seed) (A1.select_and_deploy's draw)."""
    yt = np.asarray(y_test).astype(int)
    rt = np.random.default_rng(A1.SEED_TEST + seed)
    if pol == "ladder":
        acc, pred, sh = A1.ladder_decide(A1.ladder_sim(p_test, rt), lam, dsh)
        shots, rounds = float(sh.mean()), float(ladder_rounds(sh).mean())
    else:
        M = int(pol[1:])
        kt = A1.fixed_sim(p_test, M, rt)
        acc, pred = A1.fixed_decide(kt, M, lam, dsh)
        shots, rounds = float(M), 1.0
    risk = float((pred[acc] != yt[acc]).mean()) if acc.any() else None
    return {"test_cov": float(acc.mean()), "test_risk": risk, "test_mean_shots": shots, "test_mean_rounds": rounds}


def enrich(by_budget: dict, kappa: int, s_k, cost, rounds, p_test, y_test, seed: int, alpha: float) -> dict:
    """Deployment records of one kappa with calibration and test shots, rounds and costs; checks the redraw against by_budget."""
    out, cache = {}, {}
    for B in BUDGETS:
        b = by_budget.get(str(B))
        if b is None:
            out[str(B)] = None
            continue
        c, h = config_index(b["policy"], b["lambda"], b["dshot"])
        if float(b["cal_cost"]) != float(s_k[c, h]):
            raise SystemExit(f"internal: returned cal_cost differs from s_kappa at seed {seed} B={B} kappa={kappa}")
        key = (b["policy"], b["lambda"], b["dshot"])
        if key not in cache:
            cache[key] = test_redraw(p_test, y_test, *key, seed)
        t = cache[key]
        if (t["test_cov"] != b["test_cov"] or t["test_mean_shots"] != b["test_cost"] or t["test_risk"] != b["test_risk"]):
            raise SystemExit(f"REGRESSION FAILED seed {seed} B={B} kappa={kappa}: redrawn test values {t} differ from "
                             f"select_and_deploy {b}")
        cal_shots, cal_rounds = float(cost[c, h]), float(rounds[c, h])
        risk = t["test_risk"]
        out[str(B)] = {"policy": b["policy"], "lambda": b["lambda"], "dshot": b["dshot"], "cal_cov": b["cal_cov"],
                       "cal_mean_shots": cal_shots, "cal_mean_rounds": cal_rounds,
                       "cal_shifted_cost_s_kappa": float(b["cal_cost"]),
                       "cal_cost_kappa": cal_shots + float(kappa) * cal_rounds,
                       "test_cov": t["test_cov"], "test_risk": risk, "test_mean_shots": t["test_mean_shots"],
                       "test_mean_rounds": t["test_mean_rounds"],
                       "test_cost_kappa": t["test_mean_shots"] + float(kappa) * t["test_mean_rounds"],
                       "held_a1": bool(b["held"]),
                       "test_risk_at_or_below_alpha": bool(risk is not None and risk <= alpha),
                       "test_risk_above_alpha": bool(risk is not None and risk > alpha)}
    return out


def structural_problems(kappa_rows: dict, seed: int) -> list:
    """Plan section 1 structural checks for one seed: fixed deployments invariant in kappa, calibration coverage not increasing in
    kappa, a deployment at every (B, kappa)."""
    bad = []
    for B in BUDGETS:
        deps = [kappa_rows[str(k)][str(B)] for k in KAPPAS]
        if any(x is None for x in deps):
            bad.append(f"seed {seed} B={B}: no deployment at kappa {[k for k, x in zip(KAPPAS, deps) if x is None]}")
            continue
        d0 = deps[0]
        if d0["policy"] != "ladder":
            for k, x in zip(KAPPAS, deps):
                if (x["policy"], x["lambda"], x["dshot"]) != (d0["policy"], d0["lambda"], d0["dshot"]):
                    bad.append(f"seed {seed} B={B}: fixed deployment at kappa 0 changes at kappa {k}")
        covs = [x["cal_cov"] for x in deps]
        if any(covs[i + 1] > covs[i] for i in range(len(covs) - 1)):
            bad.append(f"seed {seed} B={B}: calibration coverage increases with kappa {covs}")
    return bad


def main_part(d, seed: int, stored_s8: dict) -> dict:
    """Joint-grid part for one seed: certification once, kappa = 0 regression, the other kappa, structural checks."""
    yc = np.asarray(d["y_cal"]).astype(int)
    n_cal = len(yc)
    alpha = A1.alpha_from_dev(d)
    pc, pt = np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])
    yt = np.asarray(d["y_test"]).astype(int)
    st54 = stored_s8["procedures"]["fs_d54"]
    bad = []
    if alpha != stored_s8["alpha"]:
        bad.append(f"alpha {alpha!r} vs stored {stored_s8['alpha']!r}")
    if n_cal != stored_s8["n_cal"]:
        bad.append(f"n_cal {n_cal} vs stored {stored_s8['n_cal']}")
    if float(st54["level"]) != LEVEL:
        bad.append(f"stored level {st54['level']} vs delta/54 {LEVEL}")
    acc, err, cost = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    m = acc.sum(-1)
    k = err.sum(-1)
    del acc, err
    p = A1.binom_pvalues(k, m, alpha)
    cert = A1.fixed_sequence_reject(p, A1.primary_order(A1.LAMBDA_GRID), LEVEL)
    rounds = calibration_rounds(pc, seed, cost)
    s0 = shifted_cost(cost, rounds, 0)
    if not np.array_equal(s0, cost):
        raise SystemExit(f"internal: s_0 differs from the calibration cost at seed {seed}")
    certified, by0 = A1.select_and_deploy(cert, m, n_cal, s0, pt, yt, seed, alpha)
    prefix = {A1.CHAIN_LABELS[c]: int(cert[c].sum()) for c in range(A1.N_CHAINS)}
    if len(certified) != st54["n_certified"]:
        bad.append(f"n_certified {len(certified)} vs stored {st54['n_certified']}")
    if prefix != st54["chain_prefix_len"]:
        bad.append("chain_prefix_len differs from the stored one")
    bad += [f"kappa 0 {x}" for x in S8.compare_by_budget(by0, st54["by_budget"])]
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} vs stored S8 fs_d54 (no output written): " + " | ".join(bad[:6]))
    kappa_rows = {"0": enrich(by0, 0, s0, cost, rounds, pt, yt, seed, alpha)}
    for kappa in KAPPAS[1:]:
        sk = shifted_cost(cost, rounds, kappa)
        fixed_rows = slice(0, len(A1.FIXED_MS) * A1.N_DSH)
        if not np.array_equal(sk[fixed_rows], cost[fixed_rows]):
            raise SystemExit(f"internal: s_kappa of a fixed chain differs from M at seed {seed}")
        c2, byk = A1.select_and_deploy(cert, m, n_cal, sk, pt, yt, seed, alpha)
        if len(c2) != len(certified):
            raise SystemExit(f"internal: the certified set changed with kappa at seed {seed}")
        kappa_rows[str(kappa)] = enrich(byk, kappa, sk, cost, rounds, pt, yt, seed, alpha)
    sp = structural_problems(kappa_rows, seed)
    if sp:
        raise SystemExit("STRUCTURAL CHECK FAILED (no output written): " + " | ".join(sp[:6]))
    return {"seed": seed, "alpha": alpha, "n_cal": n_cal, "n_test": int(len(yt)), "n_certified": len(certified),
            "chain_prefix_len": prefix, "by_kappa": kappa_rows}


# ------------------------------------------------------------------------------------- part (b): families
def _close(a, b, path, bad, tol=TOL):
    if a is None or b is None:
        if not (a is None and b is None):
            bad.append(f"{path}: {a!r} vs stored {b!r}")
        return 0.0
    dif = abs(float(a) - float(b))
    if dif > tol:
        bad.append(f"{path}: {a!r} vs stored {b!r}")
    return dif


def _family_values(times, ac_c, sh_c, ac_t, pr_t, sh_t, yt) -> dict:
    rc, rt = family_rounds(times, sh_c), family_rounds(times, sh_t)
    out = {"cal_accepted": int(ac_c.sum()), "cal_mean_shots": float(sh_c.mean()), "cal_mean_rounds": float(rc.mean()),
           "test_cov": float(ac_t.mean()), "test_mean_shots": float(sh_t.mean()), "test_mean_rounds": float(rt.mean()),
           "test_risk": float((pr_t[ac_t] != yt[ac_t]).mean()) if ac_t.any() else 0.0,
           "n_check_times": len(times), "test_max_rounds": int(rt.max()), "test_min_rounds": int(rt.min())}
    for kappa in KAPPAS_FAMILIES:
        out[f"test_cost_kappa{kappa}"] = out["test_mean_shots"] + float(kappa) * out["test_mean_rounds"]
        out[f"cal_cost_kappa{kappa}"] = out["cal_mean_shots"] + float(kappa) * out["cal_mean_rounds"]
    return out


def families_part(d, seed: int, tables: dict, st23: dict, st6: dict, c_s_E_stored, c_s_ED_stored) -> tuple:
    """Rounds of the eight comparison-grid families at their stored configurations; regression against S23, S6, S11, S26."""
    pc, pt = np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])
    yt = np.asarray(d["y_test"]).astype(int)
    alpha = float(st6["alpha"])
    bad, mx = [], 0.0
    rows = {}
    rc = S23.grid16_record(pc[:, 1], np.random.default_rng(1000 + seed))
    rt = S23.grid16_record(pt[:, 1], np.random.default_rng(2000 + seed))
    for F in S23.FAMILIES:
        st = st23["families"][F]
        if not st["certified"]:
            rows[F] = {"certified": False}
            continue
        lam, dsh = float(st["lambda"]), float(st["dshot"])
        times = tables[F]["times"]
        mc = S23.family_mats(tables, F, rc)
        ac_c, _pc, sh_c, emp_c = S23.stop_decide(mc[dsh], lam)
        del mc
        mt = S23.family_mats(tables, F, rt)
        ac_t, pr_t, sh_t, emp_t = S23.stop_decide(mt[dsh], lam)
        del mt
        v = _family_values(times, ac_c, sh_c, ac_t, pr_t, sh_t, yt)
        v.update({"certified": True, "lambda": lam, "dshot": dsh,
                  "n_test_early_deferral": int(((~ac_t) & (sh_t < S23.T_MAX)).sum()),
                  "n_empty_intersection_deferred": {"cal": int(emp_c.sum()), "test": int(emp_t.sum())},
                  "test_rounds_of_empty_intersection_deferred": (float(family_rounds(times, sh_t[emp_t]).mean())
                                                                 if emp_t.any() else None)})
        ours = {"test_cov": v["test_cov"], "test_shots": v["test_mean_shots"], "test_risk": v["test_risk"],
                "c_s": v["cal_mean_shots"]}
        for key in S23_KEYS_FLOAT:
            mx = max(mx, _close(ours[key], st[key], f"seed {seed} {F}.{key}", bad))
        for key in S23_KEYS_INT:
            if v[key] != st[key]:
                bad.append(f"seed {seed} {F}.{key}: {v[key]} vs stored {st[key]}")
        if v["n_empty_intersection_deferred"] != st["n_empty_intersection_deferred"]:
            bad.append(f"seed {seed} {F}.n_empty_intersection_deferred: {v['n_empty_intersection_deferred']} vs stored "
                       f"{st['n_empty_intersection_deferred']}")
        rows[F] = v
    trc = E2.ladder_sim(pc, np.random.default_rng(1000 + seed))
    trt = E2.ladder_sim(pt, np.random.default_rng(2000 + seed))
    for P, rule, ref in (("E", E2.ladder_decide, c_s_E_stored), ("C", S6.decide_C, c_s_ED_stored)):
        st = st6["policies"][P]
        if not st["certified"]:
            rows[P] = {"certified": False}
            continue
        lam, dsh = float(st["lambda"]), float(st["dshot"])
        ac_c, _p, sh_c = rule(trc, lam, dsh)
        ac_t, pr_t, sh_t = rule(trt, lam, dsh)
        rec6 = S6.deploy_record(ac_t, pr_t, sh_t, yt, alpha)
        v = _family_values(STAGES, ac_c, sh_c, ac_t, pr_t, sh_t, yt)
        v.update({"certified": True, "lambda": lam, "dshot": dsh})
        for key in ("test_cov", "test_shots"):
            mx = max(mx, _close(rec6[key], st[key], f"seed {seed} {P}.{key}", bad))
        for key in ("stop_stage_accepted", "stop_stage_not_accepted"):
            if rec6[key] != st[key]:
                bad.append(f"seed {seed} {P}.{key}: {rec6[key]} vs stored {st[key]}")
        if v["cal_accepted"] != st["cal_accepted"]:
            bad.append(f"seed {seed} {P}.cal_accepted: {v['cal_accepted']} vs stored {st['cal_accepted']}")
        mx = max(mx, _close(v["cal_mean_shots"], ref, f"seed {seed} {P} calibration mean shots", bad))
        rows[P] = v
    if bad:
        raise SystemExit("REGRESSION FAILED part (b) (no output written): " + " | ".join(bad[:6])
                         + (f" | ... {len(bad)} in all" if len(bad) > 6 else ""))
    return rows, mx


# ------------------------------------------------------------------------------------- worker task
def seed_task(t: dict) -> dict:
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    row = main_part(d, seed, t["stored_s8"])
    if abs(row["alpha"] - float(t["stored_s6"]["alpha"])) > TOL:
        raise SystemExit(f"REGRESSION FAILED seed {seed}: alpha {row['alpha']!r} vs stored S6 {t['stored_s6']['alpha']!r}")
    fam, mx = families_part(d, seed, S23._TABLES, t["stored_s23"], t["stored_s6"], t["c_s_E_s11"], t["c_s_ED_s26"])
    return {"main": row, "families": {"seed": seed, "alpha": row["alpha"], **fam}, "families_max_abs_diff": mx}


# ------------------------------------------------------------------------------------- summaries
def count_ladder(rows: list, kappa: int, budgets=RULE_BUDGETS) -> int:
    return int(sum(1 for r in rows for B in budgets
                   if (r["by_kappa"][str(kappa)][str(B)] or {}).get("policy") == "ladder"))


def summarise_main(rows: list) -> dict:
    out = {}
    for kappa in KAPPAS:
        kb = {}
        for B in BUDGETS:
            sel = [(r, r["by_kappa"][str(kappa)][str(B)]) for r in rows]
            dep = [(r, x) for r, x in sel if x is not None]
            cnt = {}
            for _r, x in dep:
                cnt[x["policy"]] = cnt.get(x["policy"], 0) + 1
            risks = [x["test_risk"] for _r, x in dep if x["test_risk"] is not None]
            diffs = [x["test_cov"] - r["by_kappa"]["0"][str(B)]["test_cov"] for r, x in dep
                     if r["by_kappa"]["0"][str(B)] is not None]
            changed = [r["seed"] for r, x in dep if r["by_kappa"]["0"][str(B)] is not None and
                       (x["policy"], x["lambda"], x["dshot"]) != tuple(r["by_kappa"]["0"][str(B)][k]
                                                                        for k in ("policy", "lambda", "dshot"))]
            kb[str(B)] = {
                "n_seeds": len(rows), "deployed_seeds": len(dep), "undeployed_seeds": [r["seed"] for r, x in sel if x is None],
                "selection_counts": cnt, "n_ladder": int(cnt.get("ladder", 0)),
                "mean_test_cov": _mean([x["test_cov"] for _r, x in dep]),
                "mean_test_risk_defined": _mean(risks), "n_test_risk_undefined": int(sum(x["test_risk"] is None for _r, x in dep)),
                "n_test_risk_above_alpha": int(sum(x["test_risk_above_alpha"] for _r, x in dep)),
                "n_test_risk_at_or_below_alpha": int(sum(x["test_risk_at_or_below_alpha"] for _r, x in dep)),
                "mean_test_mean_shots": _mean([x["test_mean_shots"] for _r, x in dep]),
                "mean_test_mean_rounds": _mean([x["test_mean_rounds"] for _r, x in dep]),
                "mean_test_cost_kappa": _mean([x["test_cost_kappa"] for _r, x in dep]),
                "mean_cal_mean_shots": _mean([x["cal_mean_shots"] for _r, x in dep]),
                "mean_cal_mean_rounds": _mean([x["cal_mean_rounds"] for _r, x in dep]),
                "mean_cal_cov": _mean([x["cal_cov"] for _r, x in dep]),
                "n_seeds_configuration_differs_from_kappa0": len(changed), "seeds_configuration_differs_from_kappa0": changed,
                "test_cov_difference_vs_kappa0_same_seed": paired_summary(diffs)}
        out[str(kappa)] = {"by_budget": kb, "n_ladder_B_ge_256": count_ladder(rows, kappa),
                           "n_deployments_five_budgets": int(sum(kb[str(B)]["deployed_seeds"] for B in BUDGETS)),
                           "n_test_risk_at_or_below_alpha_five_budgets": int(sum(kb[str(B)]["n_test_risk_at_or_below_alpha"]
                                                                                 for B in BUDGETS)),
                           "n_test_risk_above_alpha_five_budgets": int(sum(kb[str(B)]["n_test_risk_above_alpha"]
                                                                           for B in BUDGETS))}
    return out


def summarise_families(rows: list) -> dict:
    fam = {}
    for F in FAMILIES_B:
        recs = [r[F] for r in rows]
        cert = [x for x in recs if x["certified"]]
        blk = {"n_seeds": len(recs), "n_certified": len(cert), "n_check_times": N_TIMES[F]}
        for key in ("test_mean_shots", "test_mean_rounds", "cal_mean_shots", "cal_mean_rounds", "test_cov"):
            blk[f"mean_{key}"] = _mean([x[key] for x in cert])
        for kappa in KAPPAS_FAMILIES:
            blk[f"mean_test_cost_kappa{kappa}"] = _mean([x[f"test_cost_kappa{kappa}"] for x in cert])
            blk[f"mean_cal_cost_kappa{kappa}"] = _mean([x[f"cal_cost_kappa{kappa}"] for x in cert])
        if cert:
            blk["test_mean_rounds_describe"] = S6.describe([x["test_mean_rounds"] for x in cert])
        fam[F] = blk
    paired = {}
    for F, base in FAMILY_BASE.items():
        both = [r for r in rows if r[F]["certified"] and r[base]["certified"]]
        blk = {"base": base, "n_seeds_both_certified": len(both), "seeds_both_certified": [r["seed"] for r in both],
               "test_mean_rounds_difference": paired_summary([r[F]["test_mean_rounds"] - r[base]["test_mean_rounds"] for r in both]),
               "test_mean_shots_difference": paired_summary([r[F]["test_mean_shots"] - r[base]["test_mean_shots"] for r in both]),
               "cal_mean_rounds_difference": paired_summary([r[F]["cal_mean_rounds"] - r[base]["cal_mean_rounds"] for r in both])}
        for kappa in KAPPAS_FAMILIES:
            blk[f"test_cost_kappa{kappa}_difference"] = paired_summary(
                [r[F][f"test_cost_kappa{kappa}"] - r[base][f"test_cost_kappa{kappa}"] for r in both])
            blk[f"cal_cost_kappa{kappa}_difference"] = paired_summary(
                [r[F][f"cal_cost_kappa{kappa}"] - r[base][f"cal_cost_kappa{kappa}"] for r in both])
        paired[F] = blk
    return {"families": fam, "paired_same_seed": paired}


# ------------------------------------------------------------------------------------- plan section 5 sentence
SENTENCE_TEMPLATE = ("On the main seeds of credit card and Spambase, with a charge of $64$ shot equivalents for every measurement "
                     "round after the first, the selection deploys the ladder in {n} of the $120$ cases at budgets of at least "
                     "$256$ shots ($48$ without the charge), and the test risk is at or below the target in {m} of the {D} "
                     "deployments at the five budgets.")


def sentence_values(outs: dict) -> dict:
    """n, m, D of plan section 5 (S29) for every kappa from the two main-tag outputs, and the fixed sentence filled at kappa 64.

    n: ladder deployments among the (seed, B) cases with B in {256, 512, 1024} of both main tags; D: deployments at the five
    budgets of both main tags; m: of those, the deployments whose test risk is defined and at most the seed's alpha."""
    missing = [t for t in MAIN_TAGS if t not in outs]
    if missing:
        raise ValueError(f"main tags missing: {missing}")
    per = {}
    for kappa in KAPPAS:
        n = cases = D = m = 0
        for t in MAIN_TAGS:
            for r in outs[t]["per_seed"]:
                for B in BUDGETS:
                    x = r["by_kappa"][str(kappa)][str(B)]
                    if B in RULE_BUDGETS:
                        cases += 1
                        n += int(x is not None and x["policy"] == "ladder")
                    if x is not None:
                        D += 1
                        m += int(x["test_risk"] is not None and x["test_risk"] <= r["alpha"])
        per[str(kappa)] = {"n_ladder_B_ge_256": n, "n_cases_B_ge_256": cases, "D_deployments": D,
                           "m_test_risk_at_or_below_alpha": m}
    rep = per[str(KAPPA_REPRESENTATIVE)]
    return {"by_kappa": per, "kappa": KAPPA_REPRESENTATIVE,
            "fixed_text_consistent": bool(rep["n_cases_B_ge_256"] == 120 and
                                          per["0"]["n_ladder_B_ge_256"] == EXPECTED_MAIN_LADDER_K0),
            "sentence": SENTENCE_TEMPLATE.format(n=rep["n_ladder_B_ge_256"], m=rep["m_test_risk_at_or_below_alpha"],
                                                 D=rep["D_deployments"])}


# ------------------------------------------------------------------------------------- driver helpers
def free_memory_gb():
    return S23.free_memory_gb()


def thread_env() -> dict:
    return {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def _stored_rows(path: Path, seeds: list):
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = {int(r["seed"]): r for r in blob["per_seed"]}
    if sorted(rows) != list(seeds):
        raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {path.name} differ from the plan {list(seeds)}")
    return blob, rows


def stored_paths(rd: Path, tag: str) -> dict:
    return {"s8": rd / f"cc_s8_fs_levels_{tag}.json", "s23": rd / f"cc_s23_sequential_baselines_{tag}.json",
            "s6": rd / f"cc_s6_early_deferral_{tag}.json", "s11": rd / f"cc_s11_fine_fixed_{tag}.json",
            "s26": rd / f"cc_s26_ed_matched_cost_{tag}.json"}


def check_plan() -> str:
    got = S17.sha256_file(ROOT / PLAN_REL)
    if got != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {got} differs from the embedded {PLAN_SHA256}")
    return got


def build_parser():
    ap = argparse.ArgumentParser(description="S29: charge per measurement round in the selection cost; family rounds")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S6, S8, S11, S23, S26 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (at most 4)")
    ap.add_argument("--min-free-gb", type=float, default=1.0, help="refuse to start with less free memory than this")
    ap.add_argument("--label", default=None, help="writes cc_s29_round_charge_<tag>_<label>.json (a repeated run)")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression and structural checks only; nothing new is printed and nothing is written")
    return ap


def main(argv=None, tables=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    out_path = od / (f"cc_s29_round_charge_{tag}" + (f"_{a.label}" if a.label else "") + ".json")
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
    paths = stored_paths(rd, tag)
    stored = {k: _stored_rows(p, seeds) for k, p in paths.items()}
    other_main = {}
    for t in MAIN_TAGS:
        if t != tag:
            op = rd / f"cc_s8_fs_levels_{t}.json"
            other_main[t] = (op, _stored_rows(op, list(TAG_SEEDS[t]))[1])
    mem0 = free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")

    def log(msg):
        print(msg, flush=True)

    t0 = time.time()
    t_start = _dt.datetime.now().isoformat(timespec="seconds")
    log(f"S29 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads={thread_env()} | free memory "
        f"{mem0} GB | plan SHA-256 matches | {'CHECKS ONLY' if a.checks_only else 'full run'} | start {t_start}")
    injected = tables is not None
    t_tab = time.time()
    if tables is None:
        log("building the S23 tables (CP, confidence sequence, KT betting)")
        tables = S23.build_tables(a.workers, log)
    t_tables = round(time.time() - t_tab, 1)
    digest = S23.table_digest(tables)
    st_digest = stored["s23"][0]["provenance"]["tables"]["digest_sha256"]
    if digest != st_digest:
        raise SystemExit(f"REGRESSION FAILED (no output written): table digest {digest} differs from the stored S23 {st_digest}")
    log(f"  PASS table digest equals the stored S23 digest {digest[:16]}... ({'injected' if injected else f'{t_tables}s'})")
    tasks = [{"seed": s, "dump": str(dumps[s]),
              "stored_s8": {k: stored["s8"][1][s][k] for k in ("alpha", "n_cal", "procedures")},
              "stored_s23": {"families": stored["s23"][1][s]["families"]},
              "stored_s6": {k: stored["s6"][1][s][k] for k in ("alpha", "policies")},
              "c_s_E_s11": stored["s11"][1][s]["c_s_ladder_cal_shots"],
              "c_s_ED_s26": stored["s26"][1][s]["ED"].get("c_s")} for s in seeds]
    res = S23.run_pool(seed_task, tasks, a.workers, tables, "seeds", log)
    rows = [res[s]["main"] for s in seeds]
    frows = [res[s]["families"] for s in seeds]
    # ---- every per-seed regression and structural check has passed (a failed check raised before this line)
    this_k0 = count_ladder(rows, 0)
    if tag in MAIN_TAGS:
        parts = {tag: {"value": this_k0, "source": "this run, kappa = 0 (equal to the stored S8 fs_d54)"}}
    else:
        own = {t: _stored_rows(rd / f"cc_s8_fs_levels_{t}.json", list(TAG_SEEDS[t]))[1] for t in MAIN_TAGS
               if t not in other_main}
        other_main.update({t: (rd / f"cc_s8_fs_levels_{t}.json", v) for t, v in own.items()})
        parts = {}
    for t, (op, srows) in other_main.items():
        v = int(sum(1 for r in srows.values() for B in RULE_BUDGETS
                    if (r["procedures"]["fs_d54"]["by_budget"].get(str(B)) or {}).get("policy") == "ladder"))
        parts[t] = {"value": v, "source": f"stored {op.name} fs_d54"}
    total48 = int(sum(p["value"] for p in parts.values()))
    if total48 != EXPECTED_MAIN_LADDER_K0:
        raise SystemExit(f"STRUCTURAL CHECK FAILED (no output written): kappa = 0 ladder deployments of the main tags at B >= 256 "
                         f"add up to {total48}, not {EXPECTED_MAIN_LADDER_K0}: {parts}")
    mx_b = max(res[s]["families_max_abs_diff"] for s in seeds)
    regression = {
        "kappa0_equals_stored_S8_fs_d54": {
            "compared": "by_budget (every key, exact) for every seed and budget, n_certified, chain_prefix_len, alpha, n_cal, "
                        "level vs cc_s8_fs_levels_<tag>.json per_seed[].procedures.fs_d54", "n_seeds": len(rows),
            "exact": True, "pass": True},
        "ladder_cal_mean_shots_equal_config_decisions_cost": {"n_configurations": 60 * len(rows), "exact": True, "pass": True},
        "test_redraw_equals_by_budget": {"compared": "test coverage, test risk, test mean shots of every deployed configuration "
                                                    "at every kappa (fresh default_rng(2000 + seed))", "exact": True, "pass": True},
        "structural": {"fixed_deployment_invariant_in_kappa": True, "cal_cov_not_increasing_in_kappa": True,
                       "deployment_at_every_seed_budget_kappa": True,
                       "main_tags_kappa0_ladder_B_ge_256": {"parts": parts, "total": total48,
                                                            "expected": EXPECTED_MAIN_LADDER_K0},
                       "pass": True},
        "families_part_b": {
            "table_digest": {"rebuilt": digest, "stored_S23": st_digest, "equal": True},
            "compared": "S23 families: test_cov, test_shots, test_risk, c_s (1e-12), cal_accepted, n_test_early_deferral, "
                        "n_empty_intersection_deferred (exact) vs stored S23; E and C: test_cov, test_shots (1e-12), "
                        "stop_stage_accepted, stop_stage_not_accepted, cal_accepted (exact) vs stored S6; calibration mean "
                        "shots of E vs stored S11 c_s_ladder_cal_shots and of C vs stored S26 ED.c_s (1e-12)",
            "n_seeds": len(frows), "max_abs_diff": mx_b, "tolerance": TOL, "pass": True}}
    log(f"  PASS kappa = 0 equals the stored S8 fs_d54 exactly ({len(rows)} seeds x {len(BUDGETS)} budgets); test redraws equal; "
        f"structural checks pass (main tags kappa = 0 ladder deployments at B >= 256: {total48})")
    log(f"  PASS part (b): S23 families, E and C equal the stored S23, S6, S11, S26 values (max abs diff {mx_b:.3e})")
    if a.checks_only:
        log(f"checks only: all checks pass ({time.time() - t0:.1f}s); nothing new printed, nothing written")
        return {"regression": regression}
    summary = summarise_main(rows)
    fsummary = summarise_families(frows)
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
    read_files = {p.name: S17.sha256_file(p) for p in paths.values()}
    read_files.update({op.name: S17.sha256_file(op) for op, _r in other_main.values()})
    config = {
        "tag": tag, "dataset": DATASET.get(tag), "plan": PLAN, "audit": AUDIT_REL, "seeds": seeds,
        "role": ("confirmation seeds: descriptive values (already opened test split; no verdict is re-judged)"
                 if tag.endswith("_cf") else ("main tag" if tag in MAIN_TAGS else
                                              "third dataset: descriptive values, not a judged item (D44 verdict unchanged)")),
        "kappas": list(KAPPAS), "kappa_representative": KAPPA_REPRESENTATIVE,
        "kappa_basis": {"16": "the smallest measurement batch of the paper (S23's 16-shot increment)",
                        "64": "the first ladder stage and the smallest fixed budget (one round costs one cheapest read)",
                        "256": "the main budget of the manuscript"},
        "rounds": "fixed budget 1 (exact, not recomputed); ladder: stage index of the stopping shots (64 -> 1, ..., 1024 -> 5)",
        "cost": "cost_kappa = calibration mean shots + kappa x calibration mean rounds",
        "budget_test": "s_kappa = calibration mean shots + kappa x (calibration mean rounds - 1) <= B + 1e-9 (cost_kappa <= B + "
                       "kappa: a charge of kappa shots for every round after the first)",
        "certification": "A1.config_decisions -> A1.binom_pvalues -> A1.fixed_sequence_reject(p, A1.primary_order(LAMBDA_GRID), "
                         "delta/54); 18 chains x 20 lambda (cc_risk_control.LAMBDA_GRID); independent of kappa",
        "selection": "A1.select_and_deploy (unmodified) with cal_cost = s_kappa: largest calibration coverage among certified "
                     "with s_kappa <= B + 1e-9, A1's tie order; its 'cal_cost' is stored as cal_shifted_cost_s_kappa",
        "budgets": BUDGETS, "level_per_chain": LEVEL, "delta": A1.DELTA_FWER, "alpha_scale": A1.ALPHA_SCALE,
        "streams": {"cal": "fresh default_rng(1000 + seed) per policy (A1.config_decisions); ladder rounds from a fresh "
                           "default_rng(1000 + seed) A1.ladder_sim", "test": "fresh default_rng(2000 + seed) per deployed "
                                                                          "configuration"},
        "paired_interval": "same-seed difference against the kappa = 0 deployment, two-sided 95% t interval over seeds; sd 0 -> "
                           "no interval ('all seeds: difference 0')",
        "families_part_b": {
            "families": FAMILIES_B, "n_check_times": N_TIMES,
            "configurations": "stored (no new certification): S23 per_seed[].families[F], S6 per_seed[].policies.E / .C",
            "records": "S23 families: one shared 16-shot record per split (S23.grid16_record, 1000 + seed / 2000 + seed); E and "
                       "C: one E2.ladder_sim record per split (original increments)",
            "rounds": "number of check times <= the stopping time (np.searchsorted(times, shots, side='right')); one check time "
                      "is one round (the shots between two check times are sent as one batch); unresolved and last-time "
                      "inputs count all check times; an empty-intersection deferral counts the times up to its time",
            "cost": "tcost_kappa = test mean shots + kappa x test mean rounds, kappa in {16, 64, 256}; cal_cost_kappa the same "
                    "on the calibration record",
            "paired": "same seed, both certified: S23 families minus Q0p, C minus E; two-sided 95% t interval"}}
    out = {"config": config,
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}", "script_sha256": script_sha,
                          "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
                          "command_line": [Path(sys.executable).name] + (list(argv) if argv is not None else sys.argv[1:]),
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "thread_env": thread_env(), "workers": a.workers,
                          "free_memory_gb_at_start": mem0,
                          "plan_sha256": plan_sha, "plan_sha256_embedded": PLAN_SHA256,
                          "audit_sha256": audit_sha, "audit_sha256_embedded": AUDIT_SHA256,
                          "modules": mh, "stored_file_sha256": read_files,
                          "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                          "tables": {"injected_by_caller": injected, "digest_sha256": digest,
                                     "elapsed_sec": None if injected else t_tables},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": regression, "summary": summary, "per_seed": rows,
           "families": {"summary": fsummary, "per_seed": frows}}
    S21.write_exclusive(out_path, out)
    for kappa in KAPPAS:
        s = summary[str(kappa)]
        b = s["by_budget"]["256"]
        log(f"  kappa {kappa:>3}: ladder at B >= 256 {s['n_ladder_B_ge_256']}, B=256 cov {b['mean_test_cov']:.4f} | "
            f"risk <= alpha {s['n_test_risk_at_or_below_alpha_five_budgets']}/{s['n_deployments_five_budgets']}")
    for F in FAMILIES_B:
        f = fsummary["families"][F]
        if f["n_certified"]:
            log(f"  {F:<4} certified {f['n_certified']}/{f['n_seeds']} mean test rounds {f['mean_test_mean_rounds']:.3f} "
                f"shots {f['mean_test_mean_shots']:.1f}")
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
