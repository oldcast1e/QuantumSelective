# -*- coding: utf-8 -*-
"""S38 - calibration shot budget curve: certified coverage when every calibration input has one shot record shared by all
policies, for record lengths R and calibration sizes n (total calibration shots n x R).

Plan:  docs/03_protocols/06_audit_response_plan_v18.md section 4 (final; its SHA-256 is checked at the start and at the end of
       every run and the run is refused when it differs)
Audit: docs/05_review/40_fable_audit_plan_v18.md (required changes R2, R5, R9; recommendation 8)

Shared record (plan 4.2). Per seed traj = A1.ladder_sim(p_cal, default_rng(A1.SEED_CAL + seed)) once: cumulative class-1 counts at
64, 128, 256, 512, 1024 shots. Fixed M = A1.STAGES[j] decides with A1.fixed_decide(traj[j], M, lam, dsh); the truncated ladders
L2s = (64, 128) and L3s = (64, 128, 256) and the main ladder (A1 name 'ladder') decide with cc_s37_regime_map.ladder_decide_g on
traj[:number of stages] (stage level delta_shot / number of stages).
Cells: R = 64 (M64; 3 chains, delta/9), R = 128 (M64, M128, L2s; 9 chains, delta/27), R = 256 (M64, M128, M256, L3s; 12 chains,
delta/36), R = 1024 (the six main policies; 18 chains, delta/54); family-wise delta/3 per cell, lambda-descending order. References:
Bonferroni of the cell (delta / (3 x configurations)) and the uniform fallback of S36 (fb_w0: every node L/20, L = the cell's
chain level). n in (390, 500, 1000, 1500, 3000, full): n above the calibration size is an empty cell; n equal to it is the full
split (no redraw); below it the redraws r = 0..9 of subsample_bin with key [38001, g, seed, r, n] (S35a's `bin` call order on the
calibration split as the pool). Per (seed, n, r, R): accepted and error counts summed over the drawn rows of the shared decision
arrays, p-values at the main target alpha = A1.alpha_from_dev(d), A1.fixed_sequence_reject, deployments for the budgets B <= R with
cc_s37_regime_map.select_and_deploy_g (calibration coverage and mean shots of the subsample; test on the stored test split, a fresh
default_rng(A1.SEED_TEST + seed) per configuration).

Regression and structural checks (plan 4.4; any failure stops the run without output):
  1. per-policy fresh draws (A1.config_decisions, n = full, 18 chains, delta/54) through select_and_deploy_g equal the stored
     cc_s8_fs_levels_<tag>.json fs_d54 (level, n_certified, chain_prefix_len, by_budget) exactly; alpha and n_cal too.
  2. the shared record's M64 and ladder chains (acceptance and error per input) equal A1.config_decisions exactly.
  3. n = full, R = 64: the delta/9 certified set contains the main M64 chains' delta/54 set.
  4. every subsample has n rows without repetition and the drawn class-1 count; its sums equal the decision functions called
     directly on the subsample's rows (every configuration, every redraw).
  5. the same (seed, n, r): the M64 chains' accepted and error counts are the same in every R.
The comparison of the full shared record with the stored fs_d54 deployments (plan 4.3) is reported, not a stop condition.

Usage:  python scripts/20_analysis/cc_s38_calibration_budget.py --tag sb_ts [--workers 2] [--checks-only] [--label X]
Outputs (created exclusively, never overwritten): <out-dir>/cc_s38_calibration_budget_<tag>[_<label>].json and
<out-dir>/log_s38_<tag>[_<label>].txt. --checks-only writes nothing and prints no new value. CPU only, one BLAS thread.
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
import cc_s33_procedures as S33  # noqa: E402  (paired_summary)
import cc_s35_resplit as S35  # noqa: E402  (`bin` design: partition_bin, MAX_EXTRA_DRAWS)
import cc_s36_fallback as S36  # noqa: E402  (plan hash, driver helpers, fallback_reject, init_levels, compare_tree)
import cc_s37_regime_map as S37  # noqa: E402  (ladder_decide_g, stage_tables, select_and_deploy_g, RESTRICTED6)

PLAN = "docs/03_protocols/06_audit_response_plan_v18.md section 4 (S38)"

# ---- tag registration (plan section 1: the five tags are registered here directly) ------------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)), "mg_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
TAG_INDEX = {"q12_ts": 0, "sb_ts": 1, "mg_ts": 2, "q12_ts_cf": 3, "sb_ts_cf": 4}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb", "mg_ts": "mg"}
MAIN_TAGS = ("q12_ts", "sb_ts", "mg_ts")

# ---- fixed definitions (plan section 4) -------------------------------------------------------------------------------
DELTA = A1.DELTA_FWER
LAM = A1.LAMBDA_GRID
DSH = A1.DSHOT_GRID
NL, NDS = len(LAM), len(DSH)
STAGES = tuple(int(s) for s in A1.STAGES)
BUDGETS = tuple(int(b) for b in A1.BUDGETS)
R_LIST = (64, 128, 256, 1024)
N_LIST = (390, 500, 1000, 1500, 3000, "full")
N_REDRAWS = 10
SUB_KEY = 38001
SHOT_CAP = 10 ** 5
THRESHOLDS = (0.90, 0.95, 0.975)
RULE_THRESHOLD = 0.95
REF_BUDGET = 256
STORED_CHECK_MARGIN = 0.005
QUOTE_CELL = {"T5": (390, 256, 256), "T5_pointer": (1500, 64, 64)}
CHECK_CELLS = ((390, 256), (1500, 64), (500, 128))
TRUNCATED = {"L2s": (64, 128), "L3s": (64, 128, 256)}


def _fixed(M: int) -> dict:
    return {"name": f"M{M}", "kind": "fixed", "M": int(M)}


def _ladder(name: str, stages) -> dict:
    return {"name": name, "kind": "ladder", "stages": tuple(int(s) for s in stages)}


ALL_POLICIES = [_fixed(M) for M in STAGES] + [_ladder("L2s", TRUNCATED["L2s"]), _ladder("L3s", TRUNCATED["L3s"]),
                                              _ladder("ladder", STAGES)]
POL = {p["name"]: p for p in ALL_POLICIES}
CELL_POLICIES = {64: ["M64"], 128: ["M64", "M128", "L2s"], 256: ["M64", "M128", "M256", "L3s"],
                 1024: ["M64", "M128", "M256", "M512", "M1024", "ladder"]}
N_CHAINS = {R: len(v) * NDS for R, v in CELL_POLICIES.items()}
CHAIN_LEVEL = {R: DELTA / (3 * N_CHAINS[R]) for R in R_LIST}
BONF_LEVEL = {R: DELTA / (3 * N_CHAINS[R] * NL) for R in R_LIST}
assert N_CHAINS == {64: 3, 128: 9, 256: 12, 1024: 18}
assert CHAIN_LEVEL[64] == DELTA / 9 and CHAIN_LEVEL[128] == DELTA / 27 and CHAIN_LEVEL[256] == DELTA / 36
assert CHAIN_LEVEL[1024] == DELTA / 54 == S36.LEVELS["d3"]["L"] and BONF_LEVEL[1024] == DELTA / 1080
assert [POL[n]["name"] for n in CELL_POLICIES[1024]] == list(A1.POLICIES)


def _pol_shots(name: str) -> int:
    p = POL[name]
    return p["M"] if p["kind"] == "fixed" else p["stages"][-1]


assert all(max(_pol_shots(n) for n in CELL_POLICIES[R]) == R for R in R_LIST)


def b_star(R: int) -> int:
    """Representative budget of a cell: min(R, 256)."""
    return min(int(R), REF_BUDGET)


def cell_budgets(R: int) -> list:
    return [B for B in BUDGETS if B <= R]


def chain_labels(names) -> list:
    return [f"{n}|dshot={d}" for n in names for d in DSH]


# ------------------------------------------------------------------------------------- calibration subsample (`bin`)
def subsample_bin(y_pool, n: int, key) -> tuple:
    """S35a's `bin` call order on a pool: G = default_rng(key), c1 = G.binomial(n, N_1 / N) (redrawn with the same generator while
    infeasible), rows = the first n - c1 of G.permutation(class-0 rows) and the first c1 of G.permutation(class-1 rows).
    Returns (rows, c1, extra draws)."""
    y = np.asarray(y_pool).astype(int)
    if not np.isin(y, (0, 1)).all():
        raise SystemExit("REFUSED: labels outside {0, 1}")
    n_p, n_1, n = int(len(y)), int((y == 1).sum()), int(n)
    if not 0 <= n <= n_p:
        raise SystemExit(f"REFUSED: n {n} outside [0, {n_p}]")
    G = np.random.default_rng(list(key))
    q = n_1 / n_p
    c1 = int(G.binomial(n, q))
    extra = 0
    while c1 > n_1 or n - c1 > n_p - n_1:
        extra += 1
        if extra > S35.MAX_EXTRA_DRAWS:
            raise SystemExit(f"STOP: no feasible class-1 count after {S35.MAX_EXTRA_DRAWS} draws (key {list(key)})")
        c1 = int(G.binomial(n, q))
    perm0 = G.permutation(np.flatnonzero(y == 0))
    perm1 = G.permutation(np.flatnonzero(y == 1))
    rows = np.concatenate([perm0[:n - c1], perm1[:c1]]).astype(np.int64)
    return rows, c1, extra


def n_cells(n_cal: int) -> dict:
    """Per n of N_LIST: 'redraw' (n < n_cal), 'full' (the full split, once), 'same_as_full' (n == n_cal), 'empty' (n > n_cal)."""
    out = {}
    for n in N_LIST:
        if n == "full":
            out["full"] = "full"
        elif n < n_cal:
            out[str(n)] = "redraw"
        elif n == n_cal:
            out[str(n)] = "same_as_full"
        else:
            out[str(n)] = "empty"
    return out


def total_shots(n_key: str, R: int, n_cal: int) -> int:
    return (n_cal if n_key == "full" else int(n_key)) * int(R)


# ------------------------------------------------------------------------------------- shared record decisions
def shared_decisions(pc, yc, seed: int) -> dict:
    """Per policy name: acceptance and error [3, 20, n] and (ladders) shots [3, 20, n] from one shared record, plus the record."""
    yc = np.asarray(yc).astype(int)
    traj = A1.ladder_sim(pc, np.random.default_rng(A1.SEED_CAL + seed))
    out = {"traj": traj, "policies": {}}
    for pol in ALL_POLICIES:
        n = len(yc)
        acc = np.zeros((NDS, NL, n), bool)
        err = np.zeros((NDS, NL, n), bool)
        shots = None
        if pol["kind"] == "fixed":
            M = pol["M"]
            k = traj[STAGES.index(M)]
            for j, dsh in enumerate(DSH):
                for h, lam in enumerate(LAM):
                    a, pred = A1.fixed_decide(k, M, lam, dsh)
                    acc[j, h], err[j, h] = a, a & (pred != yc)
        else:
            st = pol["stages"]
            t = traj[:len(st)]
            shots = np.zeros((NDS, NL, n), np.int16)
            for j, dsh in enumerate(DSH):
                tabs = S37.stage_tables(st, dsh)
                for h, lam in enumerate(LAM):
                    a, pred, sh = S37.ladder_decide_g(t, lam, dsh, st, tabs)
                    acc[j, h], err[j, h], shots[j, h] = a, a & (pred != yc), sh.astype(np.int16)
        out["policies"][pol["name"]] = {"acc": acc, "err": err, "shots": shots}
    return out


def counts(shared: dict, names, rows=None) -> dict:
    """Accepted and error counts and mean shots [chains, 20] of the policies `names` on the rows (None = every row)."""
    m, e, cost = [], [], []
    for nm in names:
        x = shared["policies"][nm]
        acc, err = (x["acc"], x["err"]) if rows is None else (x["acc"][..., rows], x["err"][..., rows])
        m.append(acc.sum(-1))
        e.append(err.sum(-1))
        if x["shots"] is None:
            cost.append(np.full((NDS, NL), float(POL[nm]["M"])))
        else:
            sh = x["shots"] if rows is None else x["shots"][..., rows]
            cost.append(sh.mean(-1))
    return {"m": np.concatenate(m).astype(np.int64), "e": np.concatenate(e).astype(np.int64), "cost": np.concatenate(cost)}


def direct_counts(traj, yc, rows, names) -> dict:
    """The same counts from the decision functions called directly on the rows' records (regression 4)."""
    yr = np.asarray(yc).astype(int)[rows]
    m, e, cost = [], [], []
    for nm in names:
        pol = POL[nm]
        mm, ee, cc = np.zeros((NDS, NL), np.int64), np.zeros((NDS, NL), np.int64), np.zeros((NDS, NL))
        if pol["kind"] == "fixed":
            M = pol["M"]
            k = traj[STAGES.index(M)][rows]
            for j, dsh in enumerate(DSH):
                for h, lam in enumerate(LAM):
                    a, pred = A1.fixed_decide(k, M, lam, dsh)
                    mm[j, h], ee[j, h], cc[j, h] = a.sum(), (a & (pred != yr)).sum(), float(M)
        else:
            st = pol["stages"]
            t = [x[rows] for x in traj[:len(st)]]
            for j, dsh in enumerate(DSH):
                tabs = S37.stage_tables(st, dsh)
                for h, lam in enumerate(LAM):
                    a, pred, sh = S37.ladder_decide_g(t, lam, dsh, st, tabs)
                    mm[j, h], ee[j, h], cc[j, h] = a.sum(), (a & (pred != yr)).sum(), sh.mean()
        m.append(mm)
        e.append(ee)
        cost.append(cc)
    return {"m": np.concatenate(m), "e": np.concatenate(e), "cost": np.concatenate(cost)}


# ------------------------------------------------------------------------------------- one cell
def certify_cell(p, R: int) -> dict:
    C = N_CHAINS[R]
    order = A1.primary_order(LAM, n_chains=C)
    L = CHAIN_LEVEL[R]
    fb0, _lev = S36.fallback_reject(p, order, S36.init_levels(0.0, L, L / NL, C, NL))
    return {"fs": A1.fixed_sequence_reject(p, order, L), "bonf": A1.single_config_reject(p, BONF_LEVEL[R]), "fb0": fb0}


REF_KEYS = ("policy", "lambda", "dshot", "cal_cov", "cal_cost", "test_cov", "test_risk", "held")


def run_cell(cnt: dict, n_sub: int, R: int, alpha: float, pt, yt, seed: int, cache: dict) -> dict:
    """Certification and deployments of one (n, r, R)."""
    names = CELL_POLICIES[R]
    pols = [POL[n] for n in names]
    p = A1.binom_pvalues(cnt["e"], cnt["m"], alpha)
    cert = certify_cell(p, R)
    out = {}
    for proc, mk in cert.items():
        certified, by, _ch = S37.select_and_deploy_g(mk, cnt["m"], n_sub, cnt["cost"], pt, yt, seed, alpha, pols,
                                                     cell_budgets(R), cache)
        if proc != "fs":
            by = {B: (None if x is None else {k: x[k] for k in REF_KEYS}) for B, x in by.items()}
        out[proc] = {"n_certified": len(certified), "by_budget": by}
    out["fs"]["chain_prefix_len"] = {lb: int(cert["fs"][c].sum()) for c, lb in enumerate(chain_labels(names))}
    out["_cert_fs"] = cert["fs"]
    return out


# ------------------------------------------------------------------------------------- one seed
def analyse_seed(d, seed: int, g: int, stored8: dict, checks_only: bool) -> dict:
    pc, pt = np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])
    yc, yt = np.asarray(d["y_cal"]).astype(int), np.asarray(d["y_test"]).astype(int)
    n_cal = len(yc)
    alpha = A1.alpha_from_dev(d)
    bad = []
    if alpha != stored8["alpha"]:
        bad.append(f"alpha {alpha!r} vs stored {stored8['alpha']!r}")
    if n_cal != stored8["n_cal"]:
        bad.append(f"n_cal {n_cal} vs stored {stored8['n_cal']}")
    cache = {}
    # ---- regression 1: per-policy fresh draws through select_and_deploy_g
    acc18, err18, cost18 = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    m18, e18 = acc18.sum(-1), err18.sum(-1)
    p18 = A1.binom_pvalues(e18, m18, alpha)
    cert18 = A1.fixed_sequence_reject(p18, A1.primary_order(LAM), DELTA / 54)
    certified, by18, _c = S37.select_and_deploy_g(cert18, m18, n_cal, cost18, pt, yt, seed, alpha, S37.RESTRICTED6,
                                                  list(BUDGETS), cache)
    rec1 = {"level": DELTA / 54, "n_certified": len(certified),
            "chain_prefix_len": {lb: int(cert18[c].sum()) for c, lb in enumerate(A1.CHAIN_LABELS)}, "by_budget": by18}
    S36.compare_tree(rec1, stored8["fs_d54"], "R1 fs_d54", bad, tol=0.0)
    # ---- regression 2: shared record's M64 and ladder chains equal the per-policy draws
    sh = shared_decisions(pc, yc, seed)
    for nm, c0 in (("M64", 0), ("ladder", 15)):
        x = sh["policies"][nm]
        if not (np.array_equal(x["acc"], acc18[c0:c0 + NDS]) and np.array_equal(x["err"], err18[c0:c0 + NDS])):
            bad.append(f"shared record {nm} chains differ from A1.config_decisions")
    lad_cost = sh["policies"]["ladder"]["shots"].mean(-1)
    if not np.array_equal(lad_cost, cost18[15:18]):
        bad.append("shared record ladder mean shots differ from A1.config_decisions")
    del acc18, err18
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): " + " | ".join(bad[:6]))
    ck = {"n_configs_shared_equal_A1": 2 * NDS * NL, "n_subsamples": 0, "n_direct_count_comparisons": 0,
          "n_M64_equal_across_R": 0, "n_full_R64_contains_main_M64": 0}
    # ---- cells
    plan = n_cells(n_cal)
    draws, cells = {}, {}
    N_1 = int((yc == 1).sum())
    for n_key, kind in plan.items():
        if kind not in ("full", "redraw"):
            continue
        reps = [None] if kind == "full" else list(range(N_REDRAWS))
        draws[n_key] = []
        for r in reps:
            if r is None:
                rows, n_sub = None, n_cal
            else:
                n_sub = int(n_key)
                rows, c1, extra = subsample_bin(yc, n_sub, [SUB_KEY, g, seed, r, n_sub])
                # regression 4: size, class-1 count, no repetition, direct calls
                if len(rows) != n_sub or len(np.unique(rows)) != n_sub or int((yc[rows] == 1).sum()) != c1:
                    raise SystemExit(f"REGRESSION FAILED seed {seed} n {n_sub} r {r}: subsample size, class count or "
                                     f"repetition (no output written)")
                draws[n_key].append({"r": r, "c1": c1, "extra_draws": extra})
                ck["n_subsamples"] += 1
            cnt_all = counts(sh, [p["name"] for p in ALL_POLICIES], rows)
            if rows is not None:
                dc = direct_counts(sh["traj"], yc, rows, [p["name"] for p in ALL_POLICIES])
                if not (np.array_equal(dc["m"], cnt_all["m"]) and np.array_equal(dc["e"], cnt_all["e"])
                        and np.array_equal(dc["cost"], cnt_all["cost"])):
                    raise SystemExit(f"REGRESSION FAILED seed {seed} n {n_sub} r {r}: subsample sums differ from the "
                                     f"direct decisions (no output written)")
                ck["n_direct_count_comparisons"] += int(dc["m"].size)
            idx = {p["name"]: i for i, p in enumerate(ALL_POLICIES)}
            m64 = None
            for R in R_LIST:
                rows_c = np.concatenate([np.arange(idx[nm] * NDS, idx[nm] * NDS + NDS) for nm in CELL_POLICIES[R]])
                cnt = {k: v[rows_c] for k, v in cnt_all.items()}
                # regression 5: the M64 chains are the same in every R
                cur = (cnt["m"][:NDS].copy(), cnt["e"][:NDS].copy())
                if m64 is None:
                    m64 = cur
                elif not (np.array_equal(m64[0], cur[0]) and np.array_equal(m64[1], cur[1])):
                    raise SystemExit(f"REGRESSION FAILED seed {seed} n {n_sub} r {r}: M64 counts differ across R")
                ck["n_M64_equal_across_R"] += 1
                res = run_cell(cnt, n_sub, R, alpha, pt, yt, seed, cache)
                cf = res.pop("_cert_fs")
                if n_key == "full" and R == 64:
                    # regression 3: delta/9 set contains the main M64 chains' delta/54 set
                    if (cert18[:NDS] & ~cf).any():
                        raise SystemExit(f"REGRESSION FAILED seed {seed}: the full R = 64 set (delta/9) does not contain "
                                         f"the main M64 chains' set (no output written)")
                    ck["n_full_R64_contains_main_M64"] += 1
                cells.setdefault(f"n={n_key}|R={R}", []).append({"r": r, "n": n_sub, **res})
    if checks_only:
        return {"checks": ck}
    row = {"seed": seed, "n_cal": n_cal, "n_test": int(len(yt)), "N_1": N_1, "alpha": alpha, "n_plan": plan,
           "draws": draws, "cells": cells,
           "stored_fs_d54_by_budget": {B: (None if x is None else {k: x[k] for k in ("policy", "lambda", "dshot", "test_cov")})
                                       for B, x in stored8["fs_d54"]["by_budget"].items()}}
    return {"checks": ck, "row": row}


def seed_task(t: dict) -> dict:
    t0 = time.time()
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    r = analyse_seed(d, seed, t["g"], t["stored8"], t["checks_only"])
    out = {"seed": seed, "checks": r["checks"], "elapsed_sec": round(time.time() - t0, 2), "peak_rss_mb": S36.peak_rss_mb()}
    if not t["checks_only"]:
        out["row"] = r["row"]
    return out


# ------------------------------------------------------------------------------------- summary and rules
def _cov0(x) -> float:
    return x["test_cov"] if x is not None else 0.0


def _seed_mean(entries, proc: str, B: int) -> float:
    return float(np.mean([_cov0(e[proc]["by_budget"].get(str(B))) for e in entries]))


def summarise(rows: list, tag: str) -> dict:
    n_seeds = len(rows)
    n_cal = rows[0]["n_cal"]
    if any(r["n_cal"] != n_cal for r in rows):
        raise SystemExit("internal: calibration size differs between seeds")
    plan = n_cells(n_cal)
    full = {B: [_seed_mean(r["cells"]["n=full|R=1024"], "fs", B) for r in rows] for B in BUDGETS}
    out = {"n_seeds": n_seeds, "seeds": [r["seed"] for r in rows], "n_cal": n_cal, "n_plan": plan,
           "reference_full_record": {str(B): S17.summ(full[B]) for B in BUDGETS},
           "reference_b": {"budget": REF_BUDGET, "summary": S17.summ(full[REF_BUDGET])}, "cells": {}}
    for n_key, kind in plan.items():
        src = "full" if kind in ("full", "same_as_full") else n_key
        for R in R_LIST:
            for B in cell_budgets(R):
                key = f"n={n_key}|R={R}|B={B}"
                if kind == "empty":
                    out["cells"][key] = {"n": n_key, "R": R, "B": B, "empty": True}
                    continue
                ents = [r["cells"][f"n={src}|R={R}"] for r in rows]
                per_seed = [_seed_mean(e, "fs", B) for e in ents]
                deps = [[x["fs"]["by_budget"].get(str(B)) for x in e] for e in ents]
                n_pairs = sum(len(x) for x in deps)
                n_dep = sum(x is not None for xs in deps for x in xs)
                blk = {"n": n_key, "R": R, "B": B, "empty": False, "kind": kind, "same_as_full": kind == "same_as_full",
                       "is_full_split": kind in ("full", "same_as_full"), "b_star": b_star(R), "is_b_star": B == b_star(R),
                       "total_calibration_shots": total_shots("full" if src == "full" else n_key, R, n_cal),
                       "n_redraws": len(deps[0]) if deps else 0,
                       "test_cov": S17.summ(per_seed), "per_seed_test_cov": per_seed,
                       "deployed_fraction": (n_dep / n_pairs) if n_pairs else None,
                       "n_seed_redraws_deployed": n_dep, "n_seed_redraws": n_pairs,
                       "n_seeds_all_redraws_deployed": int(sum(all(x is not None for x in xs) for xs in deps)),
                       "n_seed_redraws_test_risk_above_target": int(sum(
                           x is not None and x["test_risk"] is not None and not x["held"] for xs in deps for x in xs)),
                       "n_seed_redraws_test_risk_undefined": int(sum(x is not None and x["test_risk"] is None
                                                                     for xs in deps for x in xs)),
                       "mean_n_certified": S17.summ([float(np.mean([x["fs"]["n_certified"] for x in e])) for e in ents]),
                       "difference_vs_full_same_budget": S33.paired_summary([a - b for a, b in zip(per_seed, full[B])]),
                       "difference_vs_full_b256": S33.paired_summary([a - b for a, b in zip(per_seed, full[REF_BUDGET])]),
                       "references": {proc: {"test_cov": S17.summ([_seed_mean(e, proc, B) for e in ents]),
                                             "n_seed_redraws_deployed": int(sum(x[proc]["by_budget"].get(str(B)) is not None
                                                                                for e in ents for x in e))}
                                      for proc in ("bonf", "fb0")}}
                out["cells"][key] = blk
    # plan 4.3: the full shared record against the stored fs_d54 deployments
    cmp43 = {}
    for B in BUDGETS:
        pairs = [(r["cells"]["n=full|R=1024"][0]["fs"]["by_budget"].get(str(B)), r["stored_fs_d54_by_budget"].get(str(B)))
                 for r in rows]
        ps = S33.paired_summary([_cov0(a) - _cov0(b) for a, b in pairs])
        changed = int(sum((a is None) != (b is None) or (a is not None and b is not None and
                                                         (a["policy"], a["lambda"], a["dshot"]) !=
                                                         (b["policy"], b["lambda"], b["dshot"])) for a, b in pairs))
        cmp43[str(B)] = {"all_seeds": ps, "n_seeds_configuration_changed": changed}
    b = cmp43[str(REF_BUDGET)]["all_seeds"]
    cmp43["check_b256"] = {"abs_mean_at_most_0.005": bool(b["mean"] is not None and abs(b["mean"]) <= STORED_CHECK_MARGIN),
                           "interval_contains_0": (None if b["ci95_t"] is None else bool(b["ci95_t"][0] <= 0 <= b["ci95_t"][1])),
                           "status": b["status"]}
    out["shared_vs_stored_fs_d54"] = cmp43
    out["r38_1_cells"] = [k for k in r38_1_keys(plan, n_cal)]
    out["r38_2"] = {f"{thr:g}": r38_2_select(out, thr) for thr in THRESHOLDS}
    out["rule_threshold"] = RULE_THRESHOLD
    out["role"] = "rules" if tag in MAIN_TAGS else "table only (new-seed tag)"
    out["quote_cells"] = {nm: f"n={v[0]}|R={v[1]}|B={v[2]}" for nm, v in QUOTE_CELL.items()}
    return out


def r38_1_keys(plan: dict, n_cal: int) -> list:
    """The cells of plan R38-1: numeric n x R <= 10^5 (at B*), in N_LIST x R_LIST order (n equal to the split counts as full)."""
    keys = []
    for n_key in plan:
        if n_key == "full" or plan[n_key] == "empty":
            continue
        for R in R_LIST:
            if int(n_key) * R <= SHOT_CAP:
                keys.append(f"n={n_key}|R={R}|B={b_star(R)}")
    return keys


def r38_2_select(summary: dict, thr: float) -> dict:
    """Plan R38-2: among the cells (unique n: the redraw sizes and the full split) with (i) mean test coverage at B* >= thr x the
    full-record value at B = 256 and (ii) every seed deployed in every redraw, the smallest total calibration shots (ties: the
    smaller R). Without such a cell, 'none' and the smallest cell meeting (ii) alone."""
    ref = summary["reference_b"]["summary"]["mean"]
    n_seeds = summary["n_seeds"]
    cands = []
    for key, c in summary["cells"].items():
        if c.get("empty") or c.get("same_as_full") or not c["is_b_star"]:
            continue
        cond_i = bool(ref is not None and c["test_cov"]["mean"] is not None and c["test_cov"]["mean"] >= thr * ref)
        cond_ii = bool(c["n_seeds_all_redraws_deployed"] == n_seeds)
        cands.append((c["total_calibration_shots"], c["R"], key, cond_i, cond_ii))
    cands.sort(key=lambda x: (x[0], x[1]))
    both = [x for x in cands if x[3] and x[4]]
    only_ii = [x for x in cands if x[4]]
    return {"threshold": thr, "reference_mean_b256": ref, "threshold_value": (thr * ref) if ref is not None else None,
            "cell": both[0][2] if both else None, "total_calibration_shots": both[0][0] if both else None,
            "none": not both, "smallest_cell_meeting_ii_only": (only_ii[0][2] if (not both and only_ii) else None),
            "n_candidates": len(cands)}


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S38: calibration shot budget curve with a shared shot record")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S8 result")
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
    out_path = od / f"cc_s38_calibration_budget_{stem}.json"
    log_path = od / f"log_s38_{stem}.txt"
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
    path8 = rd / f"cc_s8_fs_levels_{tag}.json"
    _b8, s8 = S36.stored_rows(path8, plan_seeds)
    mem0 = S21.free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")
    log = S36.open_log(None if a.checks_only else log_path)
    try:
        t0 = time.time()
        t_start = _dt.datetime.now().isoformat(timespec="seconds")
        log(f"S38 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads={S36.thread_env()} | "
            f"free memory {mem0} GB | plan SHA-256 matches | frozen files match | "
            f"{'CHECKS ONLY' if a.checks_only else ('PARTIAL run' if seeds != plan_seeds else 'full run')} | start {t_start}")
        tasks = [{"h": "-", "seed": s, "g": TAG_INDEX[tag], "dump": str(dumps[s]), "checks_only": a.checks_only,
                  "stored8": {"alpha": s8[s]["alpha"], "n_cal": s8[s]["n_cal"], "fs_d54": s8[s]["procedures"]["fs_d54"]}}
                 for s in seeds]
        res = S36.run_seed_tasks(seed_task, tasks, a.workers, log,
                                 lambda r, i, n, el: (f"  seed {r['seed']:2d} done ({i}/{n}, {el:.0f}s; seed "
                                                      f"{r['elapsed_sec']:.0f}s, peak working set {r['peak_rss_mb']} MB)"))
        rows = [res[s] for s in seeds]
        ck = [r["checks"] for r in rows]
        tot = {k: int(sum(c[k] for c in ck)) for k in ck[0]}
        regression = {
            "1_fresh_draws_equal_stored_S8_fs_d54": {
                "stored_file": path8.name, "compared": "level, n_certified, chain_prefix_len, by_budget (every key); alpha, n_cal",
                "exact": True, "n_seeds": len(rows), "pass": True},
            "2_shared_M64_and_ladder_equal_A1_config_decisions": {"n_configurations": tot["n_configs_shared_equal_A1"],
                                                                  "exact": True, "pass": True},
            "3_full_R64_contains_main_M64": {"n_seeds": tot["n_full_R64_contains_main_M64"], "pass": True},
            "4_subsamples": {"n_subsamples": tot["n_subsamples"],
                             "n_direct_count_comparisons": tot["n_direct_count_comparisons"],
                             "compared": "size, class-1 count, no repetition; accepted and error counts and mean shots of "
                                         "every configuration against the decision functions on the rows", "pass": True},
            "5_M64_equal_across_R": {"n_comparisons": tot["n_M64_equal_across_R"], "pass": True},
            "n_seeds": len(rows), "seeds": seeds}
        log(f"  PASS regression 1 (S8 fs_d54 exact), 2, 3, 4 ({tot['n_subsamples']} subsamples), 5 for {len(rows)} seeds")
        if a.checks_only:
            log(f"checks only: all checks pass ({time.time() - t0:.1f}s); nothing new printed, nothing written")
            return {"regression": regression, "timing": {"seconds": round(time.time() - t0, 1),
                                                         "per_seed": {r["seed"]: r["elapsed_sec"] for r in rows},
                                                         "peak_rss_mb": {r["seed"]: r["peak_rss_mb"] for r in rows}}}
        per_seed = [r["row"] for r in rows]
        summary = summarise(per_seed, tag)
        fz1 = S36.final_guard(__file__, script_sha)
        prov = S36.base_provenance(__file__, script_sha, plan_sha, t_start, t0, argv, a.workers, mem0, fz0, fz1)
        prov["stored_file_sha256"] = {path8.name: S17.sha256_file(path8)}
        prov["dumps_sha256"] = {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds}
        prov["per_seed_timing"] = {str(r["seed"]): {"elapsed_sec": r["elapsed_sec"], "peak_rss_mb": r["peak_rss_mb"]}
                                   for r in rows}
        config = {
            "tag": tag, "dataset": DATASET[tag], "g": TAG_INDEX[tag], "plan": PLAN, "audit": S36.AUDIT_REL, "seeds": seeds,
            "partial": seeds != plan_seeds,
            "role": ("main tag: descriptive values on the already opened calibration and test splits" if tag in MAIN_TAGS
                     else "new-seed tag: table only, not used in the rules"),
            "shared_record": "A1.ladder_sim(p_cal, default_rng(1000 + seed)) once per seed; fixed M = A1.STAGES[j] reads "
                             "traj[j]; truncated ladders read traj[:stages]",
            "cells": {str(R): {"policies": CELL_POLICIES[R], "chains": N_CHAINS[R], "chain_level": CHAIN_LEVEL[R],
                               "bonferroni_level": BONF_LEVEL[R], "budgets": cell_budgets(R), "b_star": b_star(R)}
                      for R in R_LIST},
            "truncated_ladders": {k: list(v) for k, v in TRUNCATED.items()},
            "n_list": [str(n) for n in N_LIST], "n_redraws": N_REDRAWS, "subsample_key": f"[{SUB_KEY}, g, seed, r, n]",
            "target": "alpha = A1.alpha_from_dev(d) (0.8 x development error), a design input not counted in the "
                      "calibration shots",
            "references": {"bonf": "Bonferroni of the cell, delta / (3 x configurations)",
                           "fb0": "S36 uniform fallback: every node L / 20 at the cell's chain level L (not used in the rules)"},
            "summary_convention": "per seed the mean over the redraws (0 where nothing is deployed), then the mean and 95% t "
                                  "interval over the seeds; differences against (a) the full record at the same budget and "
                                  "(b) the full record at B = 256 (n = full, R = 1024, shared record)",
            "thresholds": list(THRESHOLDS), "rule_threshold": RULE_THRESHOLD, "shot_cap": SHOT_CAP,
            "quote_cells": {nm: f"n={v[0]}|R={v[1]}|B={v[2]}" for nm, v in QUOTE_CELL.items()},
            "independent_check_cells": [f"n={n}|R={R}" for n, R in CHECK_CELLS]}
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
