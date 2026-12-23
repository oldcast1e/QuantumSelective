# -*- coding: utf-8 -*-
"""S26 - the early-deferral ladder (ED) as a policy family: matched-cost gain (part 1) and extended joint grid (part 2).

Plan:  docs/03_protocols/06_audit_response_plan_v14c.md sections 1 and 2 (final, SHA-256 checked at every run)
Audit: docs/05_review/26_fable_audit_plan_v14c.md sections 1 and 3 (traps 1 to 9)

ED is `cc_s6_early_deferral.decide_C` (policy C, eta_def = 0.2, i.e. CP interval of level 0.8 for the early deferral), called
unmodified. ED draws its shots from the same new generator as the ladder, so on one record ED accepts a subset of the ladder's
inputs, with the same label, and never uses more shots per input (checked on every configuration, calibration and test).

Part 1  --mode matched     (results/cc_s26_ed_matched_cost_<tag>.json)
  ED is certified on the 84-configuration comparison grid (E2.LAMBDA_GRID 28 x delta_shot 3, Bonferroni delta/84, E2.certify tie
  rule) as `cc_s6_early_deferral.analyse_seed(d)["policies"]["C"]`. c_s = mean calibration shots of the deployed ED configuration
  (`decide_C(E2.ladder_sim(p_cal, default_rng(1000 + seed)), lambda, delta_shot)`). g_match^cal of ED is
  `cc_s23_sequential_baselines.matched_cost` called unmodified (pool: stored S11 `fixed9`, M* = floor(c_s) via
  `cc_s11_fine_fixed.fixed_record`). Regression before anything new is written: (a) policy E (and C) records equal the stored S6
  file, E's c_s equals the stored S11 `c_s_ladder_cal_shots`; (b) E's g_match^cal equals the stored S20
  `g_match.g_cal_selected` and E's test-selected g_match equals the stored S11 `gains.g_match.g`; (c) g_match^cal >= g_match
  (test-selected) for ED at every seed.

Part 2  --mode extended    (results/cc_s26_extended_grid_<tag>.json)
  Seven policies (M64..M1024, ladder, ED) x 3 delta_shot = 21 chains of 20 lambda (cc_risk_control.LAMBDA_GRID), 420
  configurations, lambda-descending fixed-sequence testing at delta/63 per chain (family level delta/3). The first 18 chains are
  `A1.config_decisions`; the ED chains come from `decide_C` on the ladder record. Deployment per budget B in {64, ..., 1024}:
  among certified configurations with calibration mean shots <= B + 1e-9 the one with the largest calibration coverage; ties go to
  the earlier configuration of the fixed enumeration order M64, M128, M256, M512, M1024, ladder, ED (inside a policy: delta_shot
  then lambda ascending), so a tie between the ladder and ED is deployed as the ladder. The deployment function is new
  (`select_and_deploy7`) because `A1.select_and_deploy` is tied to 18 chains. Compared against the stored joint grid (S8
  `fs_d54`, 18 chains, delta/54) and the stored fixed-only grid (S21 `delta_over_3`, 15 chains, delta/45). A grid without a
  deployable configuration at B has test coverage 0 (counted per (tag, B)); shot differences use the seeds deployed by both.
  Regression before anything new is written: (a) the new deployment with the ED chains marked uncertified equals
  `A1.select_and_deploy` exactly at delta/54 and at delta/63, and at delta/54 equals the stored S8 `fs_d54`; (b) ED's acceptance
  set is contained in the ladder's, with the same labels and not more shots, in all 60 configurations of the calibration and the
  test record; (c) wherever the extended grid deploys a fixed policy the stored S21 fixed-only grid deployed with a calibration
  coverage that is not smaller, and wherever it deploys a fixed policy or the ladder the stored S8 `fs_d54` did; (d) alpha and
  n_cal equal the stored S8 and S21 values.

Usage:  python scripts/20_analysis/cc_s26_early_deferral_family.py --mode matched --tag sb_ts [--workers 4] [--checks-only]
Tag registration lives in the module-level dicts TAG_SEEDS and DATASET so that a thin runner can add a tag (a third dataset)
before main() without editing this file. Outputs are never overwritten (exclusive create). CPU only (numpy / scipy), one BLAS
thread per process; the worker pool only splits the independent seeds, the numbers do not depend on the worker count.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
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
import cc_s6_early_deferral as S6  # noqa: E402  (frozen)
import cc_s11_fine_fixed as S11  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, run_tasks, summ, sha256_file, TOL)
import cc_s20_cal_selected_comparator as S20  # noqa: E402  (gain_stats)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (compare_by_budget, interval_side, write_exclusive)
import cc_s23_sequential_baselines as S23  # noqa: E402  (matched_cost, _star_cache)

PLAN = "docs/03_protocols/06_audit_response_plan_v14c.md sections 1 and 2 (S26)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v14c.md"
PLAN_SHA256 = "56aaf207794b11a4ca6eb741ac50b5af1897f051fe9080a2eb397831c055de4b"
AUDIT_REL = "docs/05_review/26_fable_audit_plan_v14c.md"

# ---- tag registration (a thin runner may add entries; nothing else needs to change) -----------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb"}
MAIN_TAGS = ("q12_ts", "sb_ts")

# ---- fixed definitions ----------------------------------------------------------------------------------------------
TOL = S17.TOL                                           # 1e-12
KEY = "-"
ED = "ED"
POLICIES7 = list(A1.POLICIES) + [ED]                    # M64 .. M1024, ladder, ED (enumeration order, fixed before the run)
N_DSH = A1.N_DSH                                        # 3
N_BASE_CHAINS = A1.N_CHAINS                             # 18
N_CHAINS7 = len(POLICIES7) * N_DSH                      # 21
N_LAM = A1.N_LAM                                        # 20
JOINT_DIVISOR = 3 * N_BASE_CHAINS                       # 54
EXT_DIVISOR = 3 * N_CHAINS7                             # 63
LEVEL_JOINT = A1.DELTA_FWER / JOINT_DIVISOR
LEVEL_EXT = A1.DELTA_FWER / EXT_DIVISOR
CHAIN_LABELS7 = [f"{pol}|dshot={dsh}" for pol in POLICIES7 for dsh in A1.DSHOT_GRID]
BUDGETS = list(A1.BUDGETS)
PRIMARY_BUDGET = 256
NO_LOSS_MARGIN = -0.005
WITHIN_ABS_MEAN = 0.01
MODES = ("matched", "extended")
assert N_CHAINS7 == 21 and EXT_DIVISOR == 63 and JOINT_DIVISOR == 54
assert len(A1.CHAIN_LABELS) == N_BASE_CHAINS and CHAIN_LABELS7[:N_BASE_CHAINS] == list(A1.CHAIN_LABELS)

MATCHED_READING = {
    "above": "interval above 0: may be written as 'the certified coverage of the early-deferral ladder is higher than that of "
             "the same-cost fixed budget selected on the calibration data' with the task name and the value "
             "(조기 보류 사다리의 인증 커버리지가 보정 자료로 고른 같은 비용의 고정 예산보다 높다)",
    "within_0.01": "interval contains 0 and |mean| <= 0.01: only in the form 'equal to the same-cost fixed budget within 0.01' "
                   "(같은 비용의 고정 예산과 0.01 이내로 같다); the word 'higher' is not used",
    "supplement_only": "any other case: the value and the interval go into the supplementary table only"}
EXT_READING = {
    "above": "interval above 0: 'the grid containing the adaptive families (ladder and early-deferral ladder) has a higher "
             "certified coverage than the fixed-only grid' with the task name and the value "
             "(적응 계열을 넣은 격자가 고정 전용 격자보다 인증 커버리지가 높다)",
    "no_loss": "interval contains 0 and the lower end is above -0.005: 'does not lose certified coverage' together with the shot "
               "difference (인증 커버리지를 잃지 않는다)",
    "supplement_only": "lower end <= -0.005, or interval below 0: not in a body sentence; value and interval in the "
                       "supplementary table only"}


# ------------------------------------------------------------------------------------- helpers
def compare_nested(ours, ref, tol: float = TOL, path: str = "") -> tuple:
    """Recursive comparison of two JSON-like records: (list of differences, largest numeric difference)."""
    bad, mx = [], 0.0
    if isinstance(ref, dict) or isinstance(ours, dict):
        if not (isinstance(ref, dict) and isinstance(ours, dict)) or set(ours) != set(ref):
            return [f"{path}: keys {sorted(ours) if isinstance(ours, dict) else ours!r} vs "
                    f"{sorted(ref) if isinstance(ref, dict) else ref!r}"], mx
        for k in ref:
            b, m = compare_nested(ours[k], ref[k], tol, f"{path}.{k}")
            bad += b
            mx = max(mx, m)
        return bad, mx
    if isinstance(ref, list) or isinstance(ours, list):
        if not (isinstance(ref, list) and isinstance(ours, list)) or len(ours) != len(ref):
            return [f"{path}: list {ours!r} vs {ref!r}"], mx
        for i, (a, b_) in enumerate(zip(ours, ref)):
            b, m = compare_nested(a, b_, tol, f"{path}[{i}]")
            bad += b
            mx = max(mx, m)
        return bad, mx
    if ours is None or ref is None:
        return ([] if ours is ref else [f"{path}: {ours!r} vs {ref!r}"]), mx
    if isinstance(ours, bool) or isinstance(ref, bool) or isinstance(ours, str) or isinstance(ref, str):
        return ([] if ours == ref else [f"{path}: {ours!r} vs {ref!r}"]), mx
    dif = abs(float(ours) - float(ref))
    return ([] if dif <= tol else [f"{path}: {ours!r} vs {ref!r} (diff {dif:.3e})"]), dif


def free_memory_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().available / 2 ** 30, 2)
    except Exception:
        return None


def interval_side(ci):
    return S21.interval_side(ci)


def describe_safe(x) -> dict:
    return S6.describe(np.asarray(x, float)) if len(x) else {}


def _int_float_lists(by_budget: dict) -> dict:
    return json.loads(json.dumps(by_budget, default=float))


# ------------------------------------------------------------------------------------- ED chains and the 7-policy deployment
def ed_chain_counts(p, y, seed_base: int, seed: int):
    """Acceptance count, error count and mean shots of the three ED chains: arrays [3, 20]; plus the shot record.

    The record is the ladder's record: a fresh np.random.default_rng(seed_base + seed) through `A1.ladder_sim`.
    Chain j = delta_shot index, hypothesis h = lambda index (ascending LAMBDA_GRID), as in `A1.config_decisions`.
    """
    y = np.asarray(y).astype(int)
    traj = A1.ladder_sim(p, np.random.default_rng(seed_base + seed))
    m = np.zeros((N_DSH, N_LAM), dtype=np.int64)
    k = np.zeros((N_DSH, N_LAM), dtype=np.int64)
    cost = np.zeros((N_DSH, N_LAM))
    for j, dsh in enumerate(A1.DSHOT_GRID):
        for h, lam in enumerate(A1.LAMBDA_GRID):
            a, pred, sh = S6.decide_C(traj, lam, dsh)
            m[j, h] = int(a.sum())
            k[j, h] = int((a & (pred != y)).sum())
            cost[j, h] = float(sh.mean())
    return m, k, cost, traj


def ed_vs_ladder_property(traj) -> tuple:
    """(configurations checked, configurations violating) of: ED accepts a subset of the ladder's accepted inputs, with the
    same label, and never uses more shots on any input. All 20 lambda x 3 delta_shot = 60 configurations."""
    n_cfg = n_bad = 0
    for dsh in A1.DSHOT_GRID:
        for lam in A1.LAMBDA_GRID:
            a_l, p_l, s_l = A1.ladder_decide(traj, lam, dsh)
            a_e, p_e, s_e = S6.decide_C(traj, lam, dsh)
            ok = bool((~a_e | a_l).all()) and bool((p_e[a_e] == p_l[a_e]).all()) and bool((s_e <= s_l).all())
            n_cfg += 1
            n_bad += int(not ok)
    return n_cfg, n_bad


def _cfg7(c: int, h: int):
    pol = POLICIES7[c // N_DSH]
    return pol, float(A1.LAMBDA_GRID[h]), float(A1.DSHOT_GRID[c % N_DSH])


def test_decide7(p_test, pol: str, lam: float, dsh: float, seed: int):
    """Test-split decisions of one configuration; a fresh default_rng(2000 + seed) per deployed configuration."""
    rt = np.random.default_rng(A1.SEED_TEST + seed)
    if pol == "ladder":
        acc, pred, sh = A1.ladder_decide(A1.ladder_sim(p_test, rt), lam, dsh)
        return acc, pred, float(sh.mean())
    if pol == ED:
        acc, pred, sh = S6.decide_C(A1.ladder_sim(p_test, rt), lam, dsh)
        return acc, pred, float(sh.mean())
    M = int(pol[1:])
    kt = A1.fixed_sim(p_test, M, rt)
    acc, pred = A1.fixed_decide(kt, M, lam, dsh)
    return acc, pred, float(M)


def select_and_deploy7(cert, m_cal, n_cal, cal_cost, p_test, y_test, seed, alpha):
    """`A1.select_and_deploy` for seven policies (21 chains). Returns (certified, by_budget, ties).

    Candidates are enumerated in the fixed order M64..M1024, ladder, ED; inside a policy by delta_shot, then lambda ascending.
    Per budget: calibration cost <= B + 1e-9, the largest calibration coverage, ties to the first in this order
    (`max` returns the first maximum, as in A1). Each deployed configuration gets a fresh default_rng(2000 + seed). Zero
    accepted inputs: risk None, held False. `by_budget` has exactly A1's keys; `ties` is reported separately.
    """
    cert = np.asarray(cert)
    for name, arr in (("cert", cert), ("m_cal", np.asarray(m_cal)), ("cal_cost", np.asarray(cal_cost))):
        if arr.shape != (N_CHAINS7, N_LAM):
            raise ValueError(f"{name} must have shape ({N_CHAINS7}, {N_LAM}), got {arr.shape}")
    yt = np.asarray(y_test).astype(int)
    certified = []
    for c in range(N_CHAINS7):
        for h in range(N_LAM):
            if cert[c, h]:
                pol, lam, dsh = _cfg7(c, h)
                certified.append((pol, lam, dsh, int(m_cal[c, h]) / n_cal, float(cal_cost[c, h])))
    by_budget, ties, cache = {}, {}, {}
    for B in BUDGETS:
        cands = [c for c in certified if c[4] <= B + 1e-9]
        if not cands:
            by_budget[str(B)] = None
            ties[str(B)] = None
            continue
        pol, lam, dsh, ccov, ccost = max(cands, key=lambda c: c[3])
        top = [c for c in cands if c[3] == ccov]
        ties[str(B)] = {"n_tied": len(top), "tied_policies": [p for i, p in enumerate(POLICIES7)
                                                              if any(c[0] == p for c in top)]}
        key = (pol, lam, dsh)
        if key not in cache:
            acc, pred, tcost = test_decide7(p_test, pol, lam, dsh, seed)
            tcov = float(acc.mean())
            trisk = float((pred[acc] != yt[acc]).mean()) if acc.any() else float("nan")
            cache[key] = (tcov, trisk, tcost)
        tcov, trisk, tcost = cache[key]
        by_budget[str(B)] = {"policy": pol, "lambda": lam, "dshot": dsh, "cal_cov": ccov, "cal_cost": ccost,
                             "test_cov": tcov, "test_risk": A1._nn(trisk), "test_cost": tcost, "held": bool(trisk <= alpha)}
    return certified, by_budget, ties


# ------------------------------------------------------------------------------------- stored inputs
def _stored_rows(path: Path, seeds: list):
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = {int(r["seed"]): r for r in blob["per_seed"]}
    if sorted(rows) != seeds:
        raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {path.name} differ from the plan {seeds}")
    return blob, rows


def stored_paths(rd: Path, tag: str, mode: str) -> dict:
    if mode == "matched":
        return {"s6": rd / f"cc_s6_early_deferral_{tag}.json", "s11": rd / f"cc_s11_fine_fixed_{tag}.json",
                "s20": rd / f"cc_s20_cal_selected_{tag}.json"}
    return {"s8": rd / f"cc_s8_fs_levels_{tag}.json", "s21": rd / f"cc_s21_fixed_only_grid_{tag}.json"}


# ------------------------------------------------------------------------------------- part 1: matched cost
def matched_seed_task(t: dict) -> dict:
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    pd_, pc, pt = d["p_exact_dev"], d["p_exact_cal"], d["p_exact_test"]
    yd, yc, yt = d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int)
    alpha = S11.A2.ALPHA_SCALE * float((pd_.argmax(1) != yd).mean())
    s6 = S6.analyse_seed(d)                          # also checks in process that E equals A2.analyze_seed(d)["ladder"]
    if s6["alpha"] != alpha:
        raise SystemExit(f"seed {seed}: alpha {alpha} differs from S6 alpha {s6['alpha']}")
    E, C = s6["policies"]["E"], s6["policies"]["C"]
    st6, st11, st20 = t["stored_s6"], t["stored_s11"], t["stored_s20"]
    bad, mx = [], 0.0
    for P, rec in (("E", E), ("C", C)):                                     # (a) records equal the stored S6 file
        b, m = compare_nested(rec, st6["policies"][P], TOL, f"S6 policies.{P}")
        bad += b
        mx = max(mx, m)
    if abs(float(s6["alpha"]) - float(st6["alpha"])) > TOL:
        bad.append(f"alpha {s6['alpha']} vs stored S6 {st6['alpha']}")
    bad += S11.compare_record({k: v for k, v in E.items() if k in S11.LADDER_KEYS}, st11["ladder"], S11.LADDER_KEYS, TOL,
                              "E vs stored S11 ladder")
    trc = E2.ladder_sim(pc, np.random.default_rng(1000 + seed))
    c_s_E = float(E2.ladder_decide(trc, E["lambda"], E["dshot"])[2].mean()) if E["certified"] else None
    ref_c = st11["c_s_ladder_cal_shots"]
    if (c_s_E is None) != (ref_c is None) or (c_s_E is not None and abs(c_s_E - float(ref_c)) > TOL):
        bad.append(f"c_s of E {c_s_E} vs stored S11 c_s_ladder_cal_shots {ref_c}")
    elif c_s_E is not None:
        mx = max(mx, abs(c_s_E - float(ref_c)))
    star_fn = S23._star_cache(pc, pt, yc, yt, seed, alpha)
    rec_E = {**E, "c_s": c_s_E}
    mE = S23.matched_cost(rec_E, st11, star_fn, f"seed {seed} E")           # (b) against stored S20 and S11
    g20 = st20["g_match"]
    for name, a_, b_ in (("g_match_cal of E vs stored S20 g_match.g_cal_selected", mE["g_match_cal"], g20["g_cal_selected"]),
                         ("g_match (test-selected) of E vs stored S20 g_test_selected", mE["g_match_test"],
                          g20["g_test_selected"]),
                         ("g_match (test-selected) of E vs stored S11 gains.g_match.g", mE["g_match_test"],
                          st11["gains"]["g_match"]["g"])):
        dif = abs(float(a_) - float(b_))
        mx = max(mx, dif)
        if dif > TOL:
            bad.append(f"{name}: {a_} vs {b_}")
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): " + " | ".join(bad[:6])
                         + (f" | ... {len(bad)} in all" if len(bad) > 6 else ""))
    out = {"seed": seed, "alpha": alpha, "n_cal": int(len(yc)), "n_test": int(len(yt)), "max_abs_diff_regression": mx,
           "ladder_E": rec_E,
           "ladder_s20": {"certified": bool(E["certified"]), "c_s": c_s_E, "g_cal_selected": float(g20["g_cal_selected"]),
                          "g_test_selected": float(g20["g_test_selected"]),
                          "comparator_cal_selected": g20["comparator_cal_selected"]}}
    if t["checks_only"]:
        return out
    c_s_C = float(S6.decide_C(trc, C["lambda"], C["dshot"])[2].mean()) if C["certified"] else None
    rec_C = {**C, "c_s": c_s_C}
    mC = S23.matched_cost(rec_C, st11, star_fn, f"seed {seed} ED")           # raises when g_match^cal < g_match
    if mC["g_match_cal"] < mC["g_match_test"]:
        raise SystemExit(f"STOP (no output written): ED g_match^cal < g_match at seed {seed}")
    out["ED"] = {**rec_C, "matched": mC}
    out["ED_test_selected_minus_cal_selected"] = float(mC["g_match_cal"] - mC["g_match_test"])
    return out


def matched_branch(stats: dict) -> str:
    """Plan 2.1 reading rule for one tag, from the statistics of ED's g_match^cal."""
    side = interval_side(stats["ci95_t"])
    if side == "above":
        return "above"
    if side == "contains_0" and abs(stats["mean"]) <= WITHIN_ABS_MEAN:
        return "within_0.01"
    return "supplement_only"


def _cert_block(recs: list) -> dict:
    cert = [r for r in recs if r["certified"]]
    return {"n_certified": len(cert), "n_seeds": len(recs),
            "mean_test_cov_all_seeds_uncertified_as_0": float(np.mean([r["test_cov"] if r["certified"] else 0.0
                                                                       for r in recs])),
            "mean_test_cov_certified": float(np.mean([r["test_cov"] for r in cert])) if cert else None,
            "mean_test_shots_certified": float(np.mean([r["test_shots"] for r in cert])) if cert else None,
            "mean_cal_shots_c_s_certified": float(np.mean([r["c_s"] for r in cert])) if cert else None,
            "n_test_risk_above_alpha": int(sum(not r["test_risk_held"] for r in cert))}


def summarise_matched(rows: list) -> dict:
    n = len(rows)
    ed = [r["ED"] for r in rows]
    g_ed_cal = [r["ED"]["matched"]["g_match_cal"] for r in rows]
    g_ed_tst = [r["ED"]["matched"]["g_match_test"] for r in rows]
    g_lad_cal = [r["ladder_s20"]["g_cal_selected"] for r in rows]
    g_lad_tst = [r["ladder_s20"]["g_test_selected"] for r in rows]
    diff_cal = [a - b for a, b in zip(g_ed_cal, g_lad_cal)]
    diff_tst = [a - b for a, b in zip(g_ed_tst, g_lad_tst)]
    cnt = {}
    for r in rows:
        key = "none" if r["ED"]["matched"]["comparator_cal"] is None else str(r["ED"]["matched"]["comparator_cal"])
        cnt[key] = cnt.get(key, 0) + 1
    stats_cal = S20.gain_stats(g_ed_cal)
    branch = matched_branch(stats_cal)
    return {"n_seeds": n,
            "ED": _cert_block(ed),
            "ladder_E": _cert_block([r["ladder_E"] for r in rows]),
            "g_match_cal": {"ED": stats_cal, "ladder_S20": S20.gain_stats(g_lad_cal),
                            "ED_minus_ladder_same_seed": S20.gain_stats(diff_cal)},
            "g_match_test_selected": {"ED": S20.gain_stats(g_ed_tst), "ladder_S20": S20.gain_stats(g_lad_tst),
                                      "ED_minus_ladder_same_seed": S20.gain_stats(diff_tst)},
            "comparator_cal_counts_ED": cnt,
            "n_same_comparator_ED": int(sum(r["ED"]["matched"]["same_comparator"] for r in rows)),
            "n_ED_g_cal_greater_than_g_test": int(sum(a > b for a, b in zip(g_ed_cal, g_ed_tst))),
            "reading_rule": {"branch": branch, "text": MATCHED_READING[branch], "mean": stats_cal["mean"],
                             "ci95_t": stats_cal["ci95_t"], "interval_side": stats_cal["interval_side"],
                             "abs_mean_le_0.01": bool(abs(stats_cal["mean"]) <= WITHIN_ABS_MEAN),
                             "task_unnamed_higher_needs": f"interval above 0 on both main tags {list(MAIN_TAGS)}"}}


# ------------------------------------------------------------------------------------- part 2: extended grid
def extended_seed_task(t: dict) -> dict:
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    yc = np.asarray(d["y_cal"]).astype(int)
    n_cal = len(yc)
    alpha = A1.alpha_from_dev(d)
    pc, pt = np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])
    yt = np.asarray(d["y_test"]).astype(int)
    st8, st21 = t["stored_s8"], t["stored_s21"]
    s8_proc = st8["procedures"]["fs_d54"]
    s21_fixed_only = st21["levels"]["delta_over_3"]["fixed_only"]
    checks = {}
    # (d) alpha and n_cal equal the stored S8 and S21 values
    for name, a_, b_ in (("alpha vs S8", alpha, st8["alpha"]), ("alpha vs S21", alpha, st21["alpha"]),
                         ("n_cal vs S8", n_cal, st8["n_cal"]), ("n_cal vs S21", n_cal, st21["n_cal"])):
        if abs(float(a_) - float(b_)) > TOL:
            raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): {name}: {a_} vs stored {b_}")
    checks["alpha_and_n_cal_equal_stored"] = True
    acc, err, cost18 = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    m18, k18 = acc.sum(-1), err.sum(-1)
    del acc, err
    p18 = A1.binom_pvalues(k18, m18, alpha)
    m_ed, k_ed, cost_ed, traj_cal = ed_chain_counts(pc, yc, A1.SEED_CAL, seed)
    m21 = np.concatenate([m18, m_ed], axis=0)
    k21 = np.concatenate([k18, k_ed], axis=0)
    cost21 = np.concatenate([cost18, cost_ed], axis=0)
    p21 = A1.binom_pvalues(k21, m21, alpha)
    order21 = A1.primary_order(A1.LAMBDA_GRID, n_chains=N_CHAINS7)
    order18 = A1.primary_order(A1.LAMBDA_GRID)
    if not np.array_equal(order21[:N_BASE_CHAINS], order18):
        raise SystemExit(f"seed {seed}: the first 18 rows of the 21-chain order differ from A1.primary_order")
    # (b) ED is contained in the ladder on the calibration and the test record (60 configurations each)
    traj_test = A1.ladder_sim(pt, np.random.default_rng(A1.SEED_TEST + seed))
    n_cfg = n_bad = 0
    for name, traj in (("calibration", traj_cal), ("test", traj_test)):
        c_, b_ = ed_vs_ladder_property(traj)
        n_cfg += c_
        n_bad += b_
        if b_:
            raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): ED is not contained in the ladder on the "
                             f"{name} record in {b_} of {c_} configurations")
    checks["ED_contained_in_ladder"] = {"n_configurations": n_cfg, "n_violations": n_bad}
    # (a) the new deployment with the ED chains marked uncertified equals A1.select_and_deploy at both levels
    n_cells_a = 0
    stored_cmp = None
    for name, div in (("delta_over_54", JOINT_DIVISOR), ("delta_over_63", EXT_DIVISOR)):
        lvl = A1.DELTA_FWER / div
        cert18 = A1.fixed_sequence_reject(p18, order18, lvl)
        masked = np.zeros((N_CHAINS7, N_LAM), dtype=bool)
        masked[:N_BASE_CHAINS] = cert18
        c_new, by_new, _ = select_and_deploy7(masked, m21, n_cal, cost21, pt, yt, seed, alpha)
        c_a1, by_a1 = A1.select_and_deploy(cert18, m18, n_cal, cost18, pt, yt, seed, alpha)
        if c_new != c_a1 or by_new != by_a1:
            raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): select_and_deploy7 with the ED chains "
                             f"uncertified differs from A1.select_and_deploy at {name}")
        n_cells_a += len(BUDGETS)
        if div == JOINT_DIVISOR:                                       # also equal to the stored S8 fs_d54
            diffs, mx = S21.compare_by_budget(_int_float_lists(by_new), s8_proc["by_budget"])
            bad = list(diffs)
            if len(c_new) != s8_proc["n_certified"]:
                bad.append(f"n_certified {len(c_new)} vs stored {s8_proc['n_certified']}")
            if {A1.CHAIN_LABELS[c]: int(cert18[c].sum()) for c in range(N_BASE_CHAINS)} != s8_proc["chain_prefix_len"]:
                bad.append("chain_prefix_len differs from the stored one")
            if abs(float(s8_proc["level"]) - lvl) > TOL:
                bad.append(f"level {lvl} vs stored {s8_proc['level']}")
            if bad:
                raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): joint grid at delta/54 differs from "
                                 f"the stored S8 fs_d54: " + " | ".join(bad[:5]))
            stored_cmp = mx
    checks["new_deploy_equals_A1_both_levels_cells"] = n_cells_a
    checks["joint_delta54_equals_stored_S8_max_abs_diff"] = stored_cmp
    row = {"seed": seed, "alpha": alpha, "n_cal": n_cal, "n_test": int(len(yt)), "checks": checks,
           "joint_fs_d54": s8_proc["by_budget"], "fixed_only_d45": s21_fixed_only["by_budget"]}
    if t["checks_only"]:
        return row
    cert21 = A1.fixed_sequence_reject(p21, order21, LEVEL_EXT)
    if not np.array_equal(cert21[:N_BASE_CHAINS], A1.fixed_sequence_reject(p18, order18, LEVEL_EXT)):
        raise SystemExit(f"seed {seed}: the first 18 chains of the 21-chain test differ from the 18-chain test at delta/63")
    certified, by_ext, ties = select_and_deploy7(cert21, m21, n_cal, cost21, pt, yt, seed, alpha)
    # (c) against the stored grids
    n_c = 0
    for B in BUDGETS:
        e = by_ext.get(str(B))
        if e is None:
            continue
        if e["policy"] != ED:
            o = s8_proc["by_budget"].get(str(B))
            if o is None or o["cal_cov"] < e["cal_cov"]:
                raise SystemExit(f"REGRESSION FAILED seed {seed} B={B} (no output written): the extended grid deploys "
                                 f"{e['policy']} (cal coverage {e['cal_cov']}) but the stored S8 fs_d54 has "
                                 f"{'nothing' if o is None else o['cal_cov']}")
            n_c += 1
        if e["policy"].startswith("M"):
            o = s21_fixed_only["by_budget"].get(str(B))
            if o is None or o["cal_cov"] < e["cal_cov"]:
                raise SystemExit(f"REGRESSION FAILED seed {seed} B={B} (no output written): the extended grid deploys "
                                 f"{e['policy']} (cal coverage {e['cal_cov']}) but the stored S21 fixed-only grid has "
                                 f"{'nothing' if o is None else o['cal_cov']}")
            n_c += 1
    checks["extended_vs_stored_grids_cells"] = n_c
    row.update({"level": LEVEL_EXT, "n_certified": len(certified),
                "n_certified_by_policy": {p: int(sum(c[0] == p for c in certified)) for p in POLICIES7},
                "chain_prefix_len": {CHAIN_LABELS7[c]: int(cert21[c].sum()) for c in range(N_CHAINS7)},
                "by_budget": by_ext, "ties": ties})
    return row


def extended_branch(stats: dict) -> str:
    """Plan 2.2 reading rule for one tag, from the statistics of 'extended minus fixed-only' at B = 256."""
    ci = stats["ci95_t"]
    side = interval_side(ci)
    if side == "above":
        return "above"
    if side == "contains_0" and ci[0] > NO_LOSS_MARGIN:
        return "no_loss"
    return "supplement_only"


def _cov(b):
    return 0.0 if b is None else float(b["test_cov"])


def _compare_block(ext: list, other: list) -> dict:
    a = [_cov(e) - _cov(o) for e, o in zip(ext, other)]
    summ = S17.summ(a)
    side = interval_side(summ["ci95_t"])
    both = [(e, o) for e, o in zip(ext, other) if e is not None and o is not None]
    shots = [float(e["test_cost"]) - float(o["test_cost"]) for e, o in both]
    return {"coverage_difference": {**summ, **describe_safe(a), "n_positive": int(sum(x > 0 for x in a)),
                                    "n_negative": int(sum(x < 0 for x in a)), "n_zero": int(sum(x == 0 for x in a)),
                                    "interval_side": side, "interval_class": S20.CLASS_NAME[side] if side else None,
                                    "lower_end_above_minus_0.005": bool(summ["ci95_t"] is not None
                                                                         and summ["ci95_t"][0] > NO_LOSS_MARGIN)},
            "test_shots_difference": {**S17.summ(shots), **describe_safe(shots), "n_both_deployed": len(shots)},
            "n_seeds_other_undeployed": int(sum(o is None for o in other)),
            "mean_test_cov_other": float(np.mean([_cov(o) for o in other]))}


def budget_cell(rows: list, B: int) -> dict:
    ext = [r["by_budget"].get(str(B)) for r in rows]
    joint = [r["joint_fs_d54"].get(str(B)) for r in rows]
    fixed = [r["fixed_only_d45"].get(str(B)) for r in rows]
    seeds = [r["seed"] for r in rows]
    pol = {}
    for e in ext:
        key = "none" if e is None else e["policy"]
        pol[key] = pol.get(key, 0) + 1
    tie_rows = [r["ties"].get(str(B)) for r in rows]
    return {"budget": B,
            "vs_joint": _compare_block(ext, joint), "vs_fixed_only": _compare_block(ext, fixed),
            "n_seeds_extended_undeployed": int(sum(e is None for e in ext)),
            "seeds_extended_undeployed": [s for s, e in zip(seeds, ext) if e is None],
            "extended_policy_counts": pol,
            "n_extended_deploys_ED": int(sum(e is not None and e["policy"] == ED for e in ext)),
            "n_extended_deploys_ladder": int(sum(e is not None and e["policy"] == "ladder" for e in ext)),
            "n_extended_deploys_ED_or_ladder": int(sum(e is not None and e["policy"] in (ED, "ladder") for e in ext)),
            "n_extended_deploys_fixed": int(sum(e is not None and e["policy"].startswith("M") for e in ext)),
            "n_seeds_ladder_and_ED_tied_at_the_maximum": int(sum(
                tr is not None and "ladder" in tr["tied_policies"] and ED in tr["tied_policies"] for tr in tie_rows)),
            "mean_test_cov_extended": float(np.mean([_cov(e) for e in ext])),
            "mean_test_cov_joint": float(np.mean([_cov(j) for j in joint])),
            "mean_test_cov_fixed_only": float(np.mean([_cov(f) for f in fixed])),
            "mean_test_shots_extended_deployed": (float(np.mean([e["test_cost"] for e in ext if e is not None]))
                                                  if any(e is not None for e in ext) else None),
            "n_seeds_joint_undeployed": int(sum(j is None for j in joint)),
            "n_seeds_fixed_only_undeployed": int(sum(f is None for f in fixed))}


def summarise_extended(rows: list) -> dict:
    cells = {str(B): budget_cell(rows, B) for B in BUDGETS}
    prim = cells[str(PRIMARY_BUDGET)]["vs_fixed_only"]["coverage_difference"]
    branch = extended_branch(prim)
    return {"n_seeds": len(rows), "level": LEVEL_EXT, "family_level": 3 * LEVEL_EXT,
            "n_certified_mean": float(np.mean([r["n_certified"] for r in rows])),
            "n_seeds_with_certified_ED_configuration": int(sum(r["n_certified_by_policy"][ED] > 0 for r in rows)),
            "by_budget": cells,
            "primary": {"budget": PRIMARY_BUDGET, "comparison": "extended minus fixed-only (delta/63 vs delta/45), B = 256",
                        "mean": prim["mean"], "ci95_t": prim["ci95_t"], "n_positive": prim["n_positive"],
                        "n_negative": prim["n_negative"], "interval_side": prim["interval_side"],
                        "lower_end_above_minus_0.005": prim["lower_end_above_minus_0.005"],
                        "branch": branch, "text": EXT_READING[branch],
                        "task_unnamed_sentence_needs": f"both main tags {list(MAIN_TAGS)} in the same branch"}}


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S26: early-deferral ladder family (matched cost; extended joint grid)")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S6, S8, S11, S20, S21 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (1 BLAS thread each)")
    ap.add_argument("--min-free-gb", type=float, default=3.0, help="refuse to start with less free memory than this")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression checks only; nothing new is computed beyond them and nothing is written")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, mode, rd, od = a.tag, a.mode, Path(a.results_dir), Path(a.out_dir)
    out_path = od / (f"cc_s26_ed_matched_cost_{tag}.json" if mode == "matched" else f"cc_s26_extended_grid_{tag}.json")
    if out_path.exists() and not a.checks_only:
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    plan_sha = S17.sha256_file(ROOT / PLAN_REL)
    if plan_sha != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {plan_sha} differs from the recorded {PLAN_SHA256}")
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    seeds = list(TAG_SEEDS[tag])
    dumps = S17.seed_files(rd / "instances", tag)
    if sorted(dumps) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {seeds}")
    paths = stored_paths(rd, tag, mode)
    stored = {k: _stored_rows(p, seeds) for k, p in paths.items()}
    mem0 = free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")

    def log(msg):
        print(msg, flush=True)

    t0 = time.time()
    t_start = _dt.datetime.now().isoformat(timespec="seconds")
    log(f"S26 [{tag}] mode={mode} seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads/process="
        f"{os.environ.get('OMP_NUM_THREADS')} | free memory {mem0} GB | plan SHA-256 matches | "
        f"{'CHECKS ONLY' if a.checks_only else 'full run'} | start {t_start}")
    if mode == "matched":
        tasks = [{"tag": tag, "h": KEY, "seed": s, "dump": str(dumps[s]), "checks_only": a.checks_only,
                  "stored_s6": {k: stored["s6"][1][s][k] for k in ("alpha", "policies")},
                  "stored_s11": {k: stored["s11"][1][s][k] for k in ("ladder", "c_s_ladder_cal_shots", "fixed9", "M_star",
                                                                      "M_star_record", "gains")},
                  "stored_s20": {"g_match": stored["s20"][1][s]["g_match"]}} for s in seeds]
        ph = S17.run_tasks(matched_seed_task, tasks, a.workers, "seeds", log)
    else:
        tasks = [{"tag": tag, "h": KEY, "seed": s, "dump": str(dumps[s]), "checks_only": a.checks_only,
                  "stored_s8": {k: stored["s8"][1][s][k] for k in ("alpha", "n_cal", "procedures")},
                  "stored_s21": {k: stored["s21"][1][s][k] for k in ("alpha", "n_cal", "levels")}} for s in seeds]
        ph = S17.run_tasks(extended_seed_task, tasks, a.workers, "seeds", log)
    rows = [ph[(KEY, s)] for s in seeds]
    # ---- all regression checks have passed (a failed check raised before this line)
    if mode == "matched":
        regression = {
            "ED_and_E_records_equal_stored_S6": {
                "compared": "S6 analyse_seed policies E and C (every key, nested) vs cc_s6_early_deferral_<tag>.json",
                "n_seeds": len(rows), "tolerance": TOL, "pass": True},
            "E_c_s_equals_stored_S11_c_s_ladder_cal_shots": {"n_seeds": len(rows), "tolerance": TOL, "pass": True},
            "E_g_match_cal_equals_stored_S20_and_test_selected_equals_stored_S11": {
                "compared": "matched_cost on E: g_match_cal vs S20 g_match.g_cal_selected; g_match_test vs S20 "
                            "g_test_selected and vs S11 gains.g_match.g", "n_seeds": len(rows),
                "max_abs_diff_all_regression_values": max(r["max_abs_diff_regression"] for r in rows), "tolerance": TOL,
                "pass": True}}
    else:
        regression = {
            "new_deploy_with_ED_uncertified_equals_A1_select_and_deploy": {
                "levels": ["delta/54", "delta/63"], "n_seeds": len(rows),
                "n_seed_level_budget_cells": int(sum(r["checks"]["new_deploy_equals_A1_both_levels_cells"] for r in rows)),
                "exact": True, "pass": True},
            "joint_delta54_equals_stored_S8_fs_d54": {
                "compared": "new deployment with ED uncertified at delta/54: by_budget (every key), n_certified, "
                            "chain_prefix_len, level vs cc_s8_fs_levels_<tag>.json per_seed[].procedures.fs_d54",
                "n_seeds": len(rows), "max_abs_diff_numeric_fields": max(r["checks"]["joint_delta54_equals_stored_S8_max_abs_diff"]
                                                                          for r in rows),
                "tolerance": TOL, "pass": True},
            "ED_acceptance_contained_in_ladder_same_labels_not_more_shots": {
                "splits": ["calibration", "test"], "configurations_per_split": N_DSH * N_LAM,
                "n_configurations_checked": int(sum(r["checks"]["ED_contained_in_ladder"]["n_configurations"] for r in rows)),
                "n_violations": int(sum(r["checks"]["ED_contained_in_ladder"]["n_violations"] for r in rows)), "pass": True},
            "alpha_and_n_cal_equal_stored_S8_and_S21": {"n_seeds": len(rows), "tolerance": TOL, "pass": True}}
        if not a.checks_only:
            regression["extended_deploys_fixed_or_ladder_only_where_stored_grids_deploy_with_not_smaller_cal_cov"] = {
                "compared": "extended grid deploys a fixed policy -> stored S21 delta_over_3 fixed-only grid deployed with "
                            "cal_cov not smaller; deploys a fixed policy or the ladder -> stored S8 fs_d54 deployed with "
                            "cal_cov not smaller",
                "n_checks": int(sum(r["checks"]["extended_vs_stored_grids_cells"] for r in rows)), "pass": True}
    for k, v in regression.items():
        log(f"  PASS {k}: " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk not in ("pass", "compared")))
    if a.checks_only:
        log(f"checks only: all regression checks pass ({time.time() - t0:.1f}s); no output written")
        return {"regression": regression}
    summary = summarise_matched(rows) if mode == "matched" else summarise_extended(rows)
    fz1 = S17.frozen_state()
    if not all(v_["match"] for v_ in fz1.values()):
        raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                         + ", ".join(k for k, v_ in fz1.items() if not v_["match"]))
    regression["frozen_files_sha256"] = {"before": fz0, "after": fz1, "all_equal_D21_before_and_after": True}
    mh = S17.module_hashes()
    mh["sha256"][Path(__file__).name] = S17.sha256_file(Path(__file__))
    plan_sha_after = S17.sha256_file(ROOT / PLAN_REL)
    if plan_sha_after != PLAN_SHA256:
        raise SystemExit("ABORT (no output written): the plan file changed during the run")
    config = {"tag": tag, "dataset": DATASET.get(tag), "mode": mode, "plan": PLAN, "audit": AUDIT_REL, "seeds": seeds,
              "role": ("confirmation seeds: values reported alongside the main tags" if tag.endswith("_cf") else
                       ("main tag (reading rule)" if tag in MAIN_TAGS else "additional tag: reported values")),
              "delta": A1.DELTA_FWER, "alpha_scale": A1.ALPHA_SCALE, "workers": a.workers,
              "ED": "cc_s6_early_deferral.decide_C (policy C), eta_def = 0.2 (CP interval of level 0.8 for early deferral), "
                    "called unmodified; shots from the ladder's record (fresh default_rng(1000 + seed) / (2000 + seed))",
              "interval": "two-sided 95% t interval over seeds (cc_s6_early_deferral.t_interval)"}
    if mode == "matched":
        config.update({"comparison_grid": "E2.LAMBDA_GRID (28) x delta_shot {0.01, 0.05, 0.10} = 84, Bonferroni delta/84 "
                                          "(E2.certify), largest calibration acceptance deployed",
                       "matched_cost": "cc_s23_sequential_baselines.matched_cost (unmodified): c_s = mean calibration shots of "
                                       "the ED configuration; pool = certified budgets of the nine (stored S11 fixed9) with "
                                       "M <= c_s plus M* = floor(c_s) (cc_s11_fine_fixed.fixed_record); comparator = largest "
                                       "cal_accepted (ties -> smaller M); empty pool -> 0; uncertified family -> "
                                       "-(coverage of the largest-cal_accepted certified budget of the nine)",
                       "reading_rule": MATCHED_READING, "within_abs_mean": WITHIN_ABS_MEAN})
    else:
        config.update({"policies": POLICIES7, "n_chains": N_CHAINS7, "n_configurations": N_CHAINS7 * N_LAM,
                       "chain_labels": CHAIN_LABELS7, "lambda_grid": [float(x) for x in A1.LAMBDA_GRID],
                       "dshot_grid": [float(x) for x in A1.DSHOT_GRID], "budgets": BUDGETS,
                       "level_per_chain": LEVEL_EXT, "level_divisor": EXT_DIVISOR,
                       "order": "lambda descending in every chain (A1.primary_order, 21 chains)",
                       "enumeration_order_for_ties": "M64, M128, M256, M512, M1024, ladder, ED; inside a policy delta_shot then "
                                                     "lambda ascending; the first maximum of the calibration coverage is "
                                                     "deployed (a ladder/ED tie is deployed as the ladder)",
                       "streams": {"cal": "fresh default_rng(1000 + seed) per policy (ED: the ladder's generator)",
                                   "test": "fresh default_rng(2000 + seed) per deployed configuration"},
                       "conventions": {"undeployed_grid": "test coverage 0 for a grid without a deployable configuration at B "
                                                          "(counted per tag and B)",
                                       "shots_difference": "test mean shots over the seeds deployed by both grids",
                                       "joint_grid": "stored S8 per_seed[].procedures.fs_d54 (18 chains, delta/54)",
                                       "fixed_only_grid": "stored S21 per_seed[].levels.delta_over_3.fixed_only (15 chains, "
                                                          "delta/45)",
                                       "nominal_level_delta": "not run (only the family level delta/3 is evaluated)"},
                       "reading_rule": EXT_READING, "no_loss_margin": NO_LOSS_MARGIN})
    out = {"config": config,
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "script_sha256": S17.sha256_file(Path(__file__)),
                          "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
                          "command_line": [Path(sys.executable).name] + (list(argv) if argv is not None else sys.argv),
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "free_memory_gb_at_start": mem0,
                          "plan_sha256": plan_sha_after, "plan_sha256_expected": PLAN_SHA256,
                          "audit_sha256": {AUDIT_REL: (S17.sha256_file(ROOT / AUDIT_REL) if (ROOT / AUDIT_REL).exists()
                                                       else None)},
                          "modules": mh,
                          "stored_file_sha256": {p.name: S17.sha256_file(p) for p in paths.values()},
                          "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": regression, "summary": summary, "per_seed": rows}
    S21.write_exclusive(out_path, out)
    if mode == "matched":
        c = summary["g_match_cal"]["ED"]
        log(f"  ED g_match^cal mean {c['mean']:+.4f} CI [{c['ci95_t'][0]:+.4f}, {c['ci95_t'][1]:+.4f}] positive "
            f"{c['n_positive']}/{len(rows)} | branch {summary['reading_rule']['branch']}")
    else:
        for B in BUDGETS:
            cell = summary["by_budget"][str(B)]
            f, j = cell["vs_fixed_only"]["coverage_difference"], cell["vs_joint"]["coverage_difference"]
            log(f"  B={B:>4} ext-fixed_only {f['mean']:+.4f} [{f['ci95_t'][0]:+.4f}, {f['ci95_t'][1]:+.4f}] | ext-joint "
                f"{j['mean']:+.4f} [{j['ci95_t'][0]:+.4f}, {j['ci95_t'][1]:+.4f}] | ED {cell['n_extended_deploys_ED']} "
                f"ladder {cell['n_extended_deploys_ladder']} undeployed {cell['n_seeds_extended_undeployed']}")
        log(f"  primary branch {summary['primary']['branch']}")
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
