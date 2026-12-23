# -*- coding: utf-8 -*-
"""S35a - redrawing the calibration sample from the pooled calibration and test rows (no class stratification) and
recomputing the main result (certified deployment on the joint grid) with the same code.

Plan:  docs/03_protocols/06_audit_response_plan_v17.md sections 0, 1, 2, 4 (Q3) and 5 (frozen; its SHA-256 is checked at
       the start and at the end of every run and the run is refused when it differs)

Definitions (plan section 2, fixed before the run and not changed after the results):
  Tags and seeds: q12_ts, sb_ts, mg_ts seeds 0..19; q12_ts_cf seeds 20..29; sb_ts_cf seeds 20..39. Tag index g (random keys
    only): q12_ts 0, sb_ts 1, mg_ts 2, q12_ts_cf 3, sb_ts_cf 4.
  Pool of seed s: the stored calibration rows followed by the stored test rows, in stored order (size N_p = n_cal + n_test,
    N_1 rows of class 1). Class shares of the pool pi_y = N_y / N_p.
  Design `bin` (main): re-draw r in 0..9, G = numpy.random.default_rng([35001, g, s, r]); c1 = G.binomial(n_cal, N_1 / N_p),
    drawn again from the same generator while c1 > N_1 or n_cal - c1 > N_p - N_1 (the number of extra draws is recorded and
    logged); then G.permutation(class-0 pool row indices, ascending array) and after it G.permutation(class-1 pool row
    indices, ascending array); calibration = the first n_cal - c1 rows of the class-0 permutation followed by the first c1
    rows of the class-1 permutation; test = every other pool row in ascending pool index.
  Design `srs` (auxiliary): G = numpy.random.default_rng([35002, g, s, r]); perm = G.permutation(N_p); calibration =
    perm[:n_cal], test = perm[n_cal:] (in that order).
  Computation per (design, r, seed): S8's per-seed analysis for fs_d54, bonf_d360, fs_d18 and B in {64, 128, 256, 512, 1024}
    (A1.config_decisions -> A1.binom_pvalues -> S8.certify -> A1.select_and_deploy). S8.analyse_seed takes every stream from
    the dump's seed, so the A1 functions are called directly in S8's order: A1 adds its stream base to its `seed` argument,
    and passing s + 100 r gives calibration shots default_rng(1000 + s + 100 r) (fresh per policy) and test shots
    default_rng(2000 + s + 100 r) (fresh per deployed configuration). The development split, the development-order
    computation (A1.compute_orders, dev shots 3000 + s) and the target alpha (A1.alpha_from_dev) use the stored development
    rows and the true seed s, unchanged.
  Record per (design, r, seed, procedure, budget): A1.select_and_deploy's nine keys (selected configuration, calibration
    coverage and mean shots, test coverage, test selective risk, test mean shots, held), the deployed flag, test risk above
    alpha (deployed, risk defined and > alpha), the class-wise test counts (rows, accepted, accepted errors; recomputed with
    S14.test_decisions on the same stream and checked against A1's overall values exactly) and the class-reweighted values
    coverage_w = sum_y pi_y (accepted_y / n_y), risk_w = sum_y pi_y (errors_y / n_y) / coverage_w (n_y = test rows of class y);
    and per (design, r, seed) the class-1 count of the new calibration split.
  An undeployed (seed, r, procedure, budget) has test coverage 0 in every mean, interval and difference; every mean is over
    all seeds of the tag.

Regression (any difference stops the run without output; plan section 2):
  (1) the stored calibration and test splits with the r = 0 streams reproduce results/cc_s8_fs_levels_<tag>.json for every
      seed, the three procedures and the five budgets (alpha, n_cal, level, n_certified, chain_prefix_len and the nine
      A1.select_and_deploy keys, exact as S8.compare_by_budget);
  (2) for the r = 0 partition of both designs and every seed, the values equal those of the unmodified S8.analyse_seed called
      on an in-memory copy of the dump in which only p_exact_cal, y_cal, p_exact_test, y_test are replaced (same keys, exact).

Summary per design, tag and budget (plan section 2 items 1 to 4) and the reading rule Q3 (plan section 4, design `bin`; it
applies to q12_ts, sb_ts, mg_ts and is evaluated for every tag).

Usage:  python scripts/20_analysis/cc_s35_resplit.py --tag sb_ts [--workers 2] [--out-dir D] [--label X [--seeds 0,1]]
Outputs <out-dir>/cc_s35_resplit_<tag>[_<label>].json and the log <out-dir>/log_s35_resplit_<tag>[_<label>].txt, both
created exclusively (the run is refused when either exists). CPU only (numpy / scipy), one BLAS thread per process.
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
import cc_s8_fs_levels as S8  # noqa: E402  (PROCEDURES, certify, level_of, analyse_seed, compare_by_budget)
import cc_s14_classwise as S14  # noqa: E402  (test_decisions, overall: A1.select_and_deploy's test step)
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, seed_files, sha256_file, run_tasks, summ)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (write_exclusive, interval_side, free_memory_gb)

PLAN = "docs/03_protocols/06_audit_response_plan_v17.md section 2 (S35a)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v17.md"
PLAN_SHA256 = "d88054db3e48eaf125fe7657fc617a39647fe20c15646b1da41fa5b1686b855f"

# ---- tags (plan section 1 and section 2 "target") ---------------------------------------------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)), "mg_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
TAG_INDEX = {"q12_ts": 0, "sb_ts": 1, "mg_ts": 2, "q12_ts_cf": 3, "sb_ts_cf": 4}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb", "mg_ts": "mg"}
Q3_TAGS = ("q12_ts", "sb_ts", "mg_ts")

# ---- fixed definitions (plan section 2) -------------------------------------------------------------------------------
DESIGNS = ("bin", "srs")
DESIGN_KEY = {"bin": 35001, "srs": 35002}
N_REDRAWS = 10
STREAM_STEP = 100                       # calibration 1000 + s + 100 r, test 2000 + s + 100 r
PROCS = ("fs_d54", "bonf_d360", "fs_d18")
BASELINE = "bonf_d360"
GAIN_PROCS = ("fs_d54", "fs_d18")
COVERING = "fs_d54"
BUDGETS = list(A1.BUDGETS)
Q3_DESIGN = "bin"
Q3_BUDGET = 256
Q3_TOL = 0.01
CLASSES = (0, 1)
A1_KEYS = ("policy", "lambda", "dshot", "cal_cov", "cal_cost", "test_cov", "test_risk", "test_cost", "held")
MAX_EXTRA_DRAWS = 1_000_000              # safety stop of the feasibility loop (never reached when 0 <= n_cal <= N_p)
KEY = "-"
assert BUDGETS == [64, 128, 256, 512, 1024] and A1.N_CHAINS == 18 and A1.N_LAM == 20 and A1.L_JOINT == 360
assert all(p in S8.PROCEDURES for p in PROCS)
assert S8.PROCEDURES["fs_d54"][:3] == ("fs", "primary", 54) and S8.PROCEDURES["fs_d18"][:3] == ("fs", "primary", 18)
assert S8.PROCEDURES["bonf_d360"][:3] == ("bonf", None, 360)
assert A1.SEED_CAL == 1000 and A1.SEED_TEST == 2000 and A1.SEED_DEV == 3000


# ------------------------------------------------------------------------------------- streams
def stream_offset(s: int, r: int) -> int:
    """A1's `seed` argument for re-draw r of seed s: A1 adds 1000 (calibration) or 2000 (test) to it."""
    return int(s) + STREAM_STEP * int(r)


def cal_stream(s: int, r: int) -> int:
    return A1.SEED_CAL + stream_offset(s, r)


def test_stream(s: int, r: int) -> int:
    return A1.SEED_TEST + stream_offset(s, r)


# ------------------------------------------------------------------------------------- pool and partitions
def make_pool(d):
    """(p_pool, y_pool, n_cal): stored calibration rows followed by the stored test rows, in stored order."""
    pc, pt = np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])
    yc, yt = np.asarray(d["y_cal"]), np.asarray(d["y_test"])
    if pc.shape[0] != yc.shape[0] or pt.shape[0] != yt.shape[0]:
        raise SystemExit("REFUSED: probability and label arrays differ in length")
    return np.concatenate([pc, pt]), np.concatenate([yc, yt]), int(len(yc))


def _labels(y_pool) -> np.ndarray:
    y = np.asarray(y_pool).astype(int)
    if not np.isin(y, CLASSES).all():
        raise SystemExit("REFUSED: labels outside {0, 1}")
    return y


def partition_bin(y_pool, n_cal: int, g: int, s: int, r: int):
    """Design `bin` (plan section 2). Returns (calibration indices, test indices, info with c1 and the extra draws)."""
    y = _labels(y_pool)
    n_p, n_1 = int(len(y)), int((y == 1).sum())
    n_cal = int(n_cal)
    if not 0 <= n_cal <= n_p:
        raise SystemExit(f"REFUSED: n_cal {n_cal} outside [0, N_p = {n_p}]")
    G = np.random.default_rng([DESIGN_KEY["bin"], int(g), int(s), int(r)])
    q = n_1 / n_p
    c1 = int(G.binomial(n_cal, q))
    extra = 0
    while c1 > n_1 or n_cal - c1 > n_p - n_1:
        extra += 1
        if extra > MAX_EXTRA_DRAWS:
            raise SystemExit(f"STOP: no feasible class-1 count after {MAX_EXTRA_DRAWS} draws (g {g}, seed {s}, r {r})")
        c1 = int(G.binomial(n_cal, q))
    perm0 = G.permutation(np.flatnonzero(y == 0))
    perm1 = G.permutation(np.flatnonzero(y == 1))
    cal = np.concatenate([perm0[:n_cal - c1], perm1[:c1]]).astype(np.int64)
    keep = np.ones(n_p, dtype=bool)
    keep[cal] = False
    test = np.flatnonzero(keep).astype(np.int64)
    return cal, test, {"c1": c1, "extra_draws": extra}


def partition_srs(y_pool, n_cal: int, g: int, s: int, r: int):
    """Design `srs` (plan section 2): perm = G.permutation(N_p), calibration perm[:n_cal], test perm[n_cal:]."""
    y = _labels(y_pool)
    n_p = int(len(y))
    if not 0 <= int(n_cal) <= n_p:
        raise SystemExit(f"REFUSED: n_cal {n_cal} outside [0, N_p = {n_p}]")
    G = np.random.default_rng([DESIGN_KEY["srs"], int(g), int(s), int(r)])
    perm = G.permutation(n_p)
    return perm[:int(n_cal)].astype(np.int64), perm[int(n_cal):].astype(np.int64), {"c1": None, "extra_draws": None}


def partition(design: str, y_pool, n_cal: int, g: int, s: int, r: int):
    if design == "bin":
        cal, test, info = partition_bin(y_pool, n_cal, g, s, r)
    elif design == "srs":
        cal, test, info = partition_srs(y_pool, n_cal, g, s, r)
    else:
        raise ValueError(f"unknown design {design!r}")
    check_partition(cal, test, len(y_pool), n_cal, f"{design} g {g} seed {s} r {r}")
    return cal, test, info


def check_partition(cal, test, n_p: int, n_cal: int, where: str) -> None:
    both = np.concatenate([np.asarray(cal), np.asarray(test)])
    if len(cal) != n_cal or len(both) != n_p or not np.array_equal(np.bincount(both, minlength=n_p), np.ones(n_p, np.int64)):
        raise SystemExit(f"INTERNAL CHECK FAILED ({where}): the calibration and test indices are not a partition of the pool "
                         f"with {n_cal} calibration rows")


# ------------------------------------------------------------------------------------- the per-partition computation
def analyse_partition(p_cal, y_cal, p_test, y_test, s: int, r: int, alpha: float, o_pri, o_dev, procs=PROCS) -> dict:
    """S8.analyse_seed's computation for one calibration / test split with the streams of re-draw r (A1's functions called
    one by one in S8's order). Returns {procedure: {n_certified, by_budget (A1's nine keys or None)[, chain_prefix_len]}}."""
    yc = np.asarray(y_cal).astype(int)
    n_cal = len(yc)
    off = stream_offset(s, r)
    acc, err, cost = A1.config_decisions(np.asarray(p_cal), yc, A1.SEED_CAL, off)
    m = acc.sum(-1)
    k = err.sum(-1)
    p = A1.binom_pvalues(k, m, alpha)
    del acc, err
    out = {}
    for name in procs:
        cert = S8.certify(p, name, o_pri, o_dev)
        certified, by_budget = A1.select_and_deploy(cert, m, n_cal, cost, np.asarray(p_test), y_test, off, alpha)
        rec = {"n_certified": len(certified), "by_budget": by_budget}
        if S8.PROCEDURES[name][0] == "fs":
            rec["chain_prefix_len"] = {A1.CHAIN_LABELS[c]: int(cert[c].sum()) for c in range(A1.N_CHAINS)}
        out[name] = rec
    return out


def compare_procedures(ours: dict, ref: dict, check_level: bool = False) -> list:
    """Mismatches between two {procedure: record} blocks: n_certified, chain_prefix_len (fixed-sequence procedures) and the
    by_budget dicts (S8.compare_by_budget, exact); with check_level the stored level equals S8.level_of."""
    bad = []
    for name in PROCS:
        o, st = ours[name], ref.get(name)
        if st is None:
            bad.append(f"{name}: missing in the reference")
            continue
        if check_level and float(st["level"]) != S8.level_of(name):
            bad.append(f"{name}: stored level {st['level']!r} vs {S8.level_of(name)!r}")
        if o["n_certified"] != st["n_certified"]:
            bad.append(f"{name}: n_certified {o['n_certified']} vs {st['n_certified']}")
        if S8.PROCEDURES[name][0] == "fs" and o.get("chain_prefix_len") != st.get("chain_prefix_len"):
            bad.append(f"{name}: chain_prefix_len differs")
        bad += [f"{name}: {x}" for x in S8.compare_by_budget(o["by_budget"], st["by_budget"])]
    return bad


def class_counts(acc, pred, y):
    """([n_0, n_1], [accepted_0, accepted_1], [errors among accepted_0, _1]) by the true label."""
    acc, pred, y = np.asarray(acc, bool), np.asarray(pred), np.asarray(y).astype(int)
    n = [int((y == c).sum()) for c in CLASSES]
    a = [int((acc & (y == c)).sum()) for c in CLASSES]
    e = [int((acc & (y == c) & (pred != y)).sum()) for c in CLASSES]
    return n, a, e


def reweighted(n_y, a_y, e_y, pi):
    """coverage_w = sum_y pi_y a_y / n_y and risk_w = (sum_y pi_y e_y / n_y) / coverage_w; (None, None) when a test class is
    empty, risk_w None when coverage_w = 0."""
    if any(int(n) == 0 for n in n_y):
        return None, None
    cov = float(sum(pi[i] * a_y[i] / n_y[i] for i in range(len(CLASSES))))
    if not cov > 0:
        return cov, None
    err = float(sum(pi[i] * e_y[i] / n_y[i] for i in range(len(CLASSES))))
    return cov, err / cov


def augment(raw: dict, p_test, y_test, s: int, r: int, alpha: float, pi) -> dict:
    """Records of plan section 2 'record' from A1's by_budget: the nine keys, the deployed flag, risk above alpha, class-wise
    test counts (S14.test_decisions on test stream 2000 + s + 100 r; its overall coverage, risk and mean shots must equal
    A1's exactly) and the class-reweighted coverage and risk."""
    yt = np.asarray(y_test).astype(int)
    pt = np.asarray(p_test)
    off = stream_offset(s, r)
    cache = {}
    out = {}
    for name in PROCS:
        by = {}
        for B in BUDGETS:
            x = raw[name]["by_budget"].get(str(B))
            if x is None:
                by[str(B)] = {"deployed": False}
                continue
            key = (x["policy"], x["lambda"], x["dshot"])
            if key not in cache:
                acc, pred, tcost = S14.test_decisions(pt, x["policy"], x["lambda"], x["dshot"], off)
                cov, risk = S14.overall(acc, pred, yt)
                n_y, a_y, e_y = class_counts(acc, pred, yt)
                if (sum(n_y) != len(yt) or sum(a_y) != int(acc.sum())
                        or sum(e_y) != int((acc & (pred != yt)).sum())):
                    raise SystemExit(f"INTERNAL CHECK FAILED seed {s} r {r} {name} B={B}: class counts do not sum to the "
                                     f"overall counts")
                cache[key] = (cov, risk, tcost, (n_y, a_y, e_y))
            cov, risk, tcost, (n_y, a_y, e_y) = cache[key]
            if cov != x["test_cov"] or risk != x["test_risk"] or tcost != x["test_cost"]:
                raise SystemExit(f"INTERNAL CHECK FAILED seed {s} r {r} {name} B={B}: the class-wise redraw differs from "
                                 f"A1.select_and_deploy ({cov!r}, {risk!r}, {tcost!r}) vs ({x['test_cov']!r}, "
                                 f"{x['test_risk']!r}, {x['test_cost']!r})")
            cw, rw = reweighted(n_y, a_y, e_y, pi)
            rec = {"deployed": True, **{k_: x[k_] for k_ in A1_KEYS},
                   "test_risk_above_alpha": bool(x["test_risk"] is not None and x["test_risk"] > alpha),
                   "test_n_class": list(n_y), "test_accepted_class": list(a_y), "test_errors_class": list(e_y),
                   "test_cov_w": cw, "test_risk_w": rw,
                   "test_risk_w_above_alpha": bool(rw is not None and rw > alpha)}
            by[str(B)] = rec
        out[name] = {"n_certified": int(raw[name]["n_certified"]), "by_budget": by}
    return out


# ------------------------------------------------------------------------------------- worker task
def seed_task(t: dict) -> dict:
    """Everything for one seed: regression (1) on the stored split, then both designs and the ten re-draws with
    regression (2) at r = 0. Returns {"row": JSON-ready per-seed row, "timing": seconds}."""
    t_all = time.time()
    d = np.load(t["dump"])
    s = int(d["seed"])
    if s != t["seed"]:
        raise SystemExit(f"seed field {s} differs from task seed {t['seed']}")
    g = int(t["g"])
    pc, pt = np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])
    yc, yt = np.asarray(d["y_cal"]), np.asarray(d["y_test"])
    p_pool, y_pool, n_cal = make_pool(d)
    yi = _labels(y_pool)
    n_p, n_1 = int(len(yi)), int((yi == 1).sum())
    pi = [(n_p - n_1) / n_p, n_1 / n_p]
    alpha = A1.alpha_from_dev(d)
    st = t["stored_s8"]
    bad = []
    if alpha != st["alpha"]:
        bad.append(f"alpha {alpha!r} vs stored {st['alpha']!r}")
    if n_cal != st["n_cal"]:
        bad.append(f"n_cal {n_cal} vs stored {st['n_cal']}")
    if bad:
        raise SystemExit(f"REGRESSION (1) FAILED seed {s} vs stored S8 (no output written): " + " | ".join(bad))
    timing = {}
    t1 = time.time()
    o_pri, o_dev, _dp, _dc = A1.compute_orders(d, s, alpha)
    timing["dev_orders"] = time.time() - t1

    # ---- regression (1): stored split, r = 0 streams, against the stored S8 file
    t1 = time.time()
    raw = analyse_partition(pc, yc, pt, yt, s, 0, alpha, o_pri, o_dev)
    bad = compare_procedures(raw, st["procedures"], check_level=True)
    if bad:
        raise SystemExit(f"REGRESSION (1) FAILED seed {s} vs stored cc_s8_fs_levels (no output written): " + " | ".join(bad[:6]))
    stored_split = {"n_cal_class1": int((np.asarray(yc).astype(int) == 1).sum()),
                    "n_test_class": [int((np.asarray(yt).astype(int) == c).sum()) for c in CLASSES],
                    "procedures": augment(raw, pt, yt, s, 0, alpha, pi)}
    timing["stored_split"] = time.time() - t1

    designs, timing["partitions"], timing["s8_check"] = {}, {}, {}
    full = None
    for design in DESIGNS:
        lst, tl = [], []
        for r in range(N_REDRAWS):
            t1 = time.time()
            cal, test, info = partition(design, yi, n_cal, g, s, r)
            p_c, y_c, p_t, y_t = p_pool[cal], y_pool[cal], p_pool[test], y_pool[test]
            raw = analyse_partition(p_c, y_c, p_t, y_t, s, r, alpha, o_pri, o_dev)
            n_c1 = int((np.asarray(y_c).astype(int) == 1).sum())
            if design == "bin" and n_c1 != info["c1"]:
                raise SystemExit(f"INTERNAL CHECK FAILED seed {s} r {r}: calibration class-1 count {n_c1} differs from c1 "
                                 f"{info['c1']}")
            rec = {"r": r, "c1": info["c1"], "extra_draws": info["extra_draws"], "n_cal_class1": n_c1,
                   "n_test_class": [int((np.asarray(y_t).astype(int) == c).sum()) for c in CLASSES],
                   "streams": {"cal": cal_stream(s, r), "test": test_stream(s, r)},
                   "procedures": augment(raw, p_t, y_t, s, r, alpha, pi)}
            tl.append(time.time() - t1)
            if r == 0:
                # ---- regression (2): the unmodified S8.analyse_seed on an in-memory copy with the four arrays replaced
                t2 = time.time()
                if full is None:
                    full = {k_: d[k_] for k_ in d.files}
                dc = dict(full)
                dc.update({"p_exact_cal": p_c, "y_cal": y_c, "p_exact_test": p_t, "y_test": y_t})
                ref = S8.analyse_seed(dc, procs=PROCS)
                bad = []
                if ref["alpha"] != alpha or ref["n_cal"] != n_cal or int(ref["seed"]) != s:
                    bad.append(f"alpha / n_cal / seed ({ref['alpha']!r}, {ref['n_cal']}, {ref['seed']}) vs ({alpha!r}, "
                               f"{n_cal}, {s})")
                bad += compare_procedures(raw, ref["procedures"])
                if bad:
                    raise SystemExit(f"REGRESSION (2) FAILED seed {s} design {design} r = 0 vs the unmodified "
                                     f"S8.analyse_seed (no output written): " + " | ".join(bad[:6]))
                timing["s8_check"][design] = time.time() - t2
            lst.append(rec)
        designs[design] = lst
        timing["partitions"][design] = tl
    timing["total"] = time.time() - t_all
    row = {"seed": s, "g": g, "alpha": alpha, "n_cal": n_cal, "n_test": int(len(yt)), "n_dev": int(len(d["y_dev"])),
           "N_p": n_p, "N_1": n_1, "pool_class_share": {str(c): pi[i] for i, c in enumerate(CLASSES)},
           "stored_split": stored_split, "designs": designs,
           "regression": {"1_stored_split_equals_stored_S8": True,
                          "2_r0_equals_unmodified_S8_analyse_seed": {dz: True for dz in DESIGNS}}}
    return {"row": row, "timing": timing}


# ------------------------------------------------------------------------------------- statistics
def tstat(values) -> dict:
    """Mean with a two-sided 95% t interval over the defined values (None values are counted, not used)."""
    v = [float(x) for x in values if x is not None]
    s = S17.summ(v)
    out = {"n": s["n"], "n_undefined": int(len(list(values)) - len(v)), "mean": s["mean"], "sd": s["sd"],
           "ci95_t": s["ci95_t"]}
    if v:
        out.update({"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))})
    return out


def paired(values) -> dict:
    """Same-seed differences: mean and two-sided 95% t interval (n - 1 df). sd 0 keeps the degenerate interval [mean, mean]
    and says so; n < 2 has no interval."""
    vals = list(values)
    out = tstat(vals)
    v = [float(x) for x in vals if x is not None]
    out.update({"n_positive": int(sum(x > 0 for x in v)), "n_negative": int(sum(x < 0 for x in v)),
                "n_zero": int(sum(x == 0 for x in v))})
    if out["n"] < 2:
        out.update({"ci95_t": None, "status": "n < 2: no interval"})
    elif out["sd"] == 0:
        out["status"] = "sd 0: degenerate interval [mean, mean]"
    else:
        out["status"] = "computed"
    out["interval_side"] = S21.interval_side(out["ci95_t"])
    return out


def _sub(a, b):
    return None if (a is None or b is None) else float(a) - float(b)


def _avg(vals):
    return None if (not vals or any(v is None for v in vals)) else float(np.mean(vals))


def cov0(x: dict) -> float:
    """Test coverage, 0 when nothing is deployed (plan section 2)."""
    return float(x["test_cov"]) if x["deployed"] else 0.0


def covw0(x: dict):
    """Class-reweighted test coverage, 0 when nothing is deployed (None when a test class is empty)."""
    if not x["deployed"]:
        return 0.0
    return None if x["test_cov_w"] is None else float(x["test_cov_w"])


def _over(x: dict, w: bool = False) -> bool:
    return bool(x["deployed"] and x["test_risk_w_above_alpha" if w else "test_risk_above_alpha"])


def _rec(row: dict, design: str, r: int, proc: str, B) -> dict:
    return row["designs"][design][r]["procedures"][proc]["by_budget"][str(B)]


def _stored(row: dict, proc: str, B) -> dict:
    return row["stored_split"]["procedures"][proc]["by_budget"][str(B)]


def _n_redraws(rows: list, design: str) -> int:
    ns = {len(row["designs"][design]) for row in rows}
    if len(ns) != 1:
        raise SystemExit(f"internal: re-draw counts differ across seeds ({sorted(ns)})")
    return ns.pop()


def item1_r0(rows: list, design: str, B) -> dict:
    """Plan item 1: r = 0 means over all seeds (undeployed coverage 0), deployed seeds, test risk above alpha, paired gains
    against bonf_d360 (raw and class-reweighted)."""
    out = {"procedures": {}, "paired_minus_bonf_d360": {}}
    for proc in PROCS:
        xs = [_rec(row, design, 0, proc, B) for row in rows]
        dep = [x for x in xs if x["deployed"]]
        out["procedures"][proc] = {
            "n_seeds": len(rows), "deployed_seeds": len(dep),
            "undeployed_seeds": [row["seed"] for row, x in zip(rows, xs) if not x["deployed"]],
            "test_cov_all_seeds_undeployed_as_0": tstat([cov0(x) for x in xs]),
            "test_risk_deployed": tstat([x["test_risk"] for x in dep]),
            "test_mean_shots_deployed": tstat([x["test_cost"] for x in dep]),
            "n_test_risk_above_alpha": int(sum(_over(x) for x in xs)),
            "seeds_test_risk_above_alpha": [row["seed"] for row, x in zip(rows, xs) if _over(x)],
            "reweighted": {"test_cov_all_seeds_undeployed_as_0": tstat([covw0(x) for x in xs]),
                           "test_risk_deployed": tstat([x["test_risk_w"] for x in dep]),
                           "n_test_risk_above_alpha": int(sum(_over(x, True) for x in xs)),
                           "seeds_test_risk_above_alpha": [row["seed"] for row, x in zip(rows, xs) if _over(x, True)]}}
    for fs in GAIN_PROCS:
        a = [_rec(row, design, 0, fs, B) for row in rows]
        b = [_rec(row, design, 0, BASELINE, B) for row in rows]
        out["paired_minus_bonf_d360"][fs] = {"raw": paired([cov0(x) - cov0(y) for x, y in zip(a, b)]),
                                             "reweighted": paired([_sub(covw0(x), covw0(y)) for x, y in zip(a, b)])}
    return out


def item2_redraw_average(rows: list, design: str, B) -> dict:
    """Plan item 2: per seed the average over the re-draws, its seed mean, and the same-seed difference against the stored
    (stratified) split with a 95% t interval; coverage of every procedure and the gain against bonf_d360 (the class-reweighted
    version is added, its stored value is the stored split reweighted by the pool shares)."""
    n_r = _n_redraws(rows, design)
    out = {"n_redraws": n_r, "procedures": {}, "gain_minus_bonf_d360": {}}
    for proc in PROCS:
        avg = [_avg([cov0(_rec(row, design, r, proc, B)) for r in range(n_r)]) for row in rows]
        st = [cov0(_stored(row, proc, B)) for row in rows]
        avgw = [_avg([covw0(_rec(row, design, r, proc, B)) for r in range(n_r)]) for row in rows]
        stw = [covw0(_stored(row, proc, B)) for row in rows]
        out["procedures"][proc] = {
            "seed_mean_of_redraw_average": tstat(avg), "stored_split": tstat(st),
            "difference_redraw_average_minus_stored": paired([_sub(a, b) for a, b in zip(avg, st)]),
            "reweighted": {"seed_mean_of_redraw_average": tstat(avgw), "stored_split": tstat(stw),
                           "difference_redraw_average_minus_stored": paired([_sub(a, b) for a, b in zip(avgw, stw)])}}
    for fs in GAIN_PROCS:
        g_avg = [_avg([cov0(_rec(row, design, r, fs, B)) - cov0(_rec(row, design, r, BASELINE, B)) for r in range(n_r)])
                 for row in rows]
        g_st = [cov0(_stored(row, fs, B)) - cov0(_stored(row, BASELINE, B)) for row in rows]
        g_avgw = [_avg([_sub(covw0(_rec(row, design, r, fs, B)), covw0(_rec(row, design, r, BASELINE, B)))
                        for r in range(n_r)]) for row in rows]
        g_stw = [_sub(covw0(_stored(row, fs, B)), covw0(_stored(row, BASELINE, B))) for row in rows]
        out["gain_minus_bonf_d360"][fs] = {
            "seed_mean_of_redraw_average": tstat(g_avg), "stored_split": tstat(g_st),
            "difference_redraw_average_minus_stored": paired([_sub(a, b) for a, b in zip(g_avg, g_st)]),
            "reweighted": {"seed_mean_of_redraw_average": tstat(g_avgw), "stored_split": tstat(g_stw),
                           "difference_redraw_average_minus_stored": paired([_sub(a, b) for a, b in zip(g_avgw, g_stw)])}}
    return out


def _range(vals):
    v = [x for x in vals if x is not None]
    return {"by_redraw": vals, "min": (min(v) if v else None), "max": (max(v) if v else None)}


def item3_redraw_range_and_counts(rows: list, design: str, B) -> dict:
    """Plan item 3: minimum and maximum over the re-draws of the re-draw-level mean coverage (all seeds, undeployed 0) and gain;
    over all (seed, r) the undeployed cases and the cases with test risk above alpha (raw and reweighted)."""
    n_r = _n_redraws(rows, design)
    out = {"n_redraws": n_r, "procedures": {}, "gain_minus_bonf_d360": {}}
    for proc in PROCS:
        means = [float(np.mean([cov0(_rec(row, design, r, proc, B)) for row in rows])) for r in range(n_r)]
        meansw = [_avg([covw0(_rec(row, design, r, proc, B)) for row in rows]) for r in range(n_r)]
        xs = [_rec(row, design, r, proc, B) for row in rows for r in range(n_r)]
        out["procedures"][proc] = {
            "redraw_mean_test_cov": _range(means), "reweighted_redraw_mean_test_cov": _range(meansw),
            "n_cases": len(xs), "n_undeployed": int(sum(not x["deployed"] for x in xs)),
            "n_test_risk_above_alpha": int(sum(_over(x) for x in xs)),
            "n_test_risk_above_alpha_reweighted": int(sum(_over(x, True) for x in xs))}
    for fs in GAIN_PROCS:
        gm = [float(np.mean([cov0(_rec(row, design, r, fs, B)) - cov0(_rec(row, design, r, BASELINE, B)) for row in rows]))
              for r in range(n_r)]
        gmw = [_avg([_sub(covw0(_rec(row, design, r, fs, B)), covw0(_rec(row, design, r, BASELINE, B))) for row in rows])
               for r in range(n_r)]
        out["gain_minus_bonf_d360"][fs] = {"redraw_mean_gain": _range(gm), "reweighted_redraw_mean_gain": _range(gmw)}
    return out


def item4_class1_count(rows: list, design: str) -> dict:
    """Plan item 4: range of the class-1 count of the new calibration split over all (seed, r)."""
    c = [rec["n_cal_class1"] for row in rows for rec in row["designs"][design]]
    st = [row["stored_split"]["n_cal_class1"] for row in rows]
    out = {"n_cases": len(c), "min": (min(c) if c else None), "max": (max(c) if c else None),
           "mean": (float(np.mean(c)) if c else None),
           "stored_split_n_cal_class1": {"min": (min(st) if st else None), "max": (max(st) if st else None)},
           "by_seed": {str(row["seed"]): [rec["n_cal_class1"] for rec in row["designs"][design]] for row in rows}}
    if design == "bin":
        ex = [rec["extra_draws"] for row in rows for rec in row["designs"][design]]
        out["extra_binomial_draws_total"] = int(sum(ex))
        out["cases_with_extra_draws"] = int(sum(e > 0 for e in ex))
    return out


def q3_rule(design_summary: dict, n_seeds: int, tag: str) -> dict:
    """Reading rule Q3 (plan section 4) on design `bin`; evaluated for every tag, applies to q12_ts, sb_ts, mg_ts."""
    bb = design_summary["by_budget"]
    dep = {str(B): bb[str(B)]["item1_r0"]["procedures"][COVERING]["deployed_seeds"] for B in BUDGETS}
    i_holds = bool(n_seeds > 0 and all(v == n_seeds for v in dep.values()))
    pii = bb[str(Q3_BUDGET)]["item1_r0"]["paired_minus_bonf_d360"][COVERING]["raw"]
    ii_holds = bool(pii["ci95_t"] is not None and pii["ci95_t"][0] > 0)
    piii = bb[str(Q3_BUDGET)]["item2_redraw_average"]["procedures"][COVERING]["difference_redraw_average_minus_stored"]
    iii_val = piii["mean"]
    iii_holds = bool(iii_val is not None and abs(iii_val) <= Q3_TOL)
    return {"design": Q3_DESIGN, "applies_to_reading_rule": tag in Q3_TAGS, "rule_tags": list(Q3_TAGS), "n_seeds": n_seeds,
            "i_fs_d54_deploys_every_seed_at_every_budget_r0": {"holds": i_holds, "deployed_seeds_by_budget": dep},
            "ii_r0_B256_fs_d54_minus_bonf_d360_interval_above_0": {
                "holds": ii_holds, "n": pii["n"], "mean": pii["mean"], "sd": pii["sd"], "ci95_t": pii["ci95_t"],
                "status": pii["status"]},
            "iii_B256_fs_d54_abs_mean_redraw_average_minus_stored_at_most_0.01": {
                "holds": iii_holds, "mean_difference": iii_val, "abs_mean_difference": (abs(iii_val) if iii_val is not None
                                                                                        else None),
                "tolerance": Q3_TOL, "ci95_t": piii["ci95_t"]},
            "holds": bool(i_holds and ii_holds and iii_holds)}


def summarise(rows: list, tag: str, partial: bool = False) -> dict:
    out = {"n_seeds": len(rows), "seeds": [row["seed"] for row in rows], "partial": bool(partial),
           "undeployed_rule": "test coverage 0 for an undeployed (seed, r, procedure, budget) in every mean, interval and "
                              "difference; means over all seeds listed",
           "designs": {}}
    for design in DESIGNS:
        if not rows or design not in rows[0]["designs"]:
            continue
        out["designs"][design] = {
            "by_budget": {str(B): {"item1_r0": item1_r0(rows, design, B),
                                   "item2_redraw_average": item2_redraw_average(rows, design, B),
                                   "item3_redraw_range_and_counts": item3_redraw_range_and_counts(rows, design, B)}
                          for B in BUDGETS},
            "item4_calibration_class1_count": item4_class1_count(rows, design)}
    if Q3_DESIGN in out["designs"]:
        out["q3"] = q3_rule(out["designs"][Q3_DESIGN], len(rows), tag)
    return out


# ------------------------------------------------------------------------------------- driver helpers
def clean(o):
    """JSON-ready copy: numpy scalars to Python, non-finite floats to None (counted), tuples to lists."""
    n = [0]

    def rec(x):
        if isinstance(x, dict):
            return {str(k): rec(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [rec(v) for v in x]
        if isinstance(x, (bool, np.bool_)):
            return bool(x)
        if isinstance(x, (int, np.integer)):
            return int(x)
        if isinstance(x, (float, np.floating)):
            f = float(x)
            if not math.isfinite(f):
                n[0] += 1
                return None
            return f
        return x
    return rec(o), n[0]


def thread_env() -> dict:
    return {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def check_plan() -> str:
    got = S17.sha256_file(ROOT / PLAN_REL)
    if got != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {got} differs from the embedded {PLAN_SHA256}")
    return got


def _stored_rows(path: Path, seeds: list) -> dict:
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = {int(r["seed"]): r for r in blob["per_seed"]}
    if sorted(rows) != sorted(seeds):
        raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {path.name} differ from the plan {sorted(seeds)}")
    return rows


def _parse_seeds(text: str, plan_seeds: list) -> list:
    try:
        sel = [int(x) for x in text.split(",") if x.strip() != ""]
    except ValueError:
        raise SystemExit(f"REFUSED: --seeds must be comma-separated integers, got {text!r}")
    if not sel or len(set(sel)) != len(sel) or any(x not in plan_seeds for x in sel):
        raise SystemExit(f"REFUSED: --seeds {text!r} must be distinct seeds of the plan {plan_seeds}")
    return [x for x in plan_seeds if x in sel]


def build_parser():
    ap = argparse.ArgumentParser(description="S35a: calibration sample redrawn from the pooled calibration and test rows")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (at most 4)")
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S8 file are read here")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the JSON and the log are written (never overwritten)")
    ap.add_argument("--label", default=None, help="letters and digits; appended to the output and log file names")
    ap.add_argument("--seeds", default=None, help="comma-separated subset of the plan seeds (smoke runs; needs --label; the "
                                                  "JSON is marked partial)")
    return ap


def config_block(tag: str, seeds: list, partial: bool) -> dict:
    return {
        "tag": tag, "dataset": DATASET.get(tag), "tag_index_g": TAG_INDEX[tag], "plan": PLAN, "seeds": seeds,
        "plan_seeds": TAG_SEEDS[tag], "partial": bool(partial),
        "role": ("main seeds of the task; reading rule Q3 applies" if tag in Q3_TAGS else
                 "confirmation seeds: table values only (Q3 evaluated, not a reading-rule input)"),
        "pool": "stored calibration rows followed by stored test rows, stored order; N_p = n_cal + n_test, N_1 class-1 rows; "
                "pool class shares pi_y = N_y / N_p",
        "designs": {
            "bin": "G = default_rng([35001, g, s, r]); c1 = G.binomial(n_cal, N_1 / N_p), drawn again from G while c1 > N_1 or "
                   "n_cal - c1 > N_p - N_1 (extra draws recorded); G.permutation(class-0 pool indices, ascending) then "
                   "G.permutation(class-1 pool indices, ascending); calibration = first n_cal - c1 of the class-0 "
                   "permutation followed by the first c1 of the class-1 permutation; test = the other pool rows in "
                   "ascending pool index (main design)",
            "srs": "G = default_rng([35002, g, s, r]); perm = G.permutation(N_p); calibration = perm[:n_cal], test = "
                   "perm[n_cal:] (auxiliary design)"},
        "n_redraws": N_REDRAWS, "redraws": list(range(N_REDRAWS)),
        "streams": {"cal": "fresh default_rng(1000 + s + 100 r) per policy (A1.config_decisions with seed argument s + 100 r)",
                    "test": "fresh default_rng(2000 + s + 100 r) per deployed configuration (A1.select_and_deploy with seed "
                            "argument s + 100 r; the class-wise redraw S14.test_decisions uses the same stream)",
                    "dev_order": "A1.compute_orders(d, s, alpha): fresh default_rng(3000 + s) per policy, true seed s",
                    "alpha": "A1.alpha_from_dev on the stored development rows (0.8 x dev error of the exact classifier)"},
        "procedures": {n: {"kind": S8.PROCEDURES[n][0], "order": S8.PROCEDURES[n][1], "level": S8.level_of(n),
                           "level_expr": f"delta/{S8.PROCEDURES[n][2]}", "role": S8.PROCEDURES[n][3]} for n in PROCS},
        "baseline": BASELINE, "budgets": BUDGETS, "delta": A1.DELTA_FWER, "alpha_scale": A1.ALPHA_SCALE,
        "selection": "A1.select_and_deploy (unmodified): per budget, max calibration coverage among certified with calibration "
                     "mean shots <= B + 1e-9, first maximum in A1's enumeration order",
        "record": "per (design, r, seed, procedure, budget): deployed; when deployed A1's nine keys (policy, lambda, dshot, "
                  "cal_cov, cal_cost = calibration mean shots, test_cov, test_risk = test selective risk, test_cost = test "
                  "mean shots, held), test_risk_above_alpha (risk defined and > alpha), test_n_class / test_accepted_class / "
                  "test_errors_class (classes 0, 1 by the true label), test_cov_w, test_risk_w, test_risk_w_above_alpha; "
                  "per (design, r, seed): c1 (bin), extra_draws (bin), n_cal_class1, n_test_class, streams",
        "reweighting": "coverage_w = sum_y pi_y (accepted_y / n_y); risk_w = sum_y pi_y (errors_y / n_y) / coverage_w (errors "
                       "among accepted; n_y = test rows of class y; pi_y = pool class shares); None when a test class is "
                       "empty, risk_w None when coverage_w = 0",
        "undeployed": "test coverage 0 in every mean, interval and difference; all means over all seeds of the run",
        "stored_value": "stored_split: the stored (stratified) calibration and test split with the r = 0 streams, equal to "
                        "results/cc_s8_fs_levels_<tag>.json by regression (1); its reweighted values use the pool shares",
        "interval": "two-sided 95% t interval over seeds (n - 1 df, S17.summ); sd 0 keeps the degenerate interval [mean, "
                    "mean]; n < 2 no interval",
        "q3": "design bin: (i) at r = 0 fs_d54 deploys every seed at every budget; (ii) at r = 0, B = 256 the 95% t interval "
              "of the same-seed difference fs_d54 - bonf_d360 (test coverage, undeployed 0) lies above 0 (lower end > 0); "
              "(iii) at B = 256, |mean over seeds of (fs_d54 test coverage averaged over the ten re-draws - stored coverage)| "
              "<= 0.01; Q3 holds when (i), (ii) and (iii) hold; the rule applies to q12_ts, sb_ts, mg_ts"}


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("REFUSED: --label must be letters and digits")
    if a.seeds is not None and a.label is None:
        raise SystemExit("REFUSED: --seeds is allowed only together with --label")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    plan_seeds = list(TAG_SEEDS[tag])
    seeds = _parse_seeds(a.seeds, plan_seeds) if a.seeds is not None else plan_seeds
    partial = a.seeds is not None
    stem = tag + (f"_{a.label}" if a.label else "")
    out_path = od / f"cc_s35_resplit_{stem}.json"
    log_path = od / f"log_s35_resplit_{stem}.txt"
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
    if sorted(dumps) != sorted(plan_seeds):
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {plan_seeds}")
    s8_path = rd / f"cc_s8_fs_levels_{tag}.json"
    s8_rows = _stored_rows(s8_path, plan_seeds)
    mem0 = S21.free_memory_gb()
    od.mkdir(parents=True, exist_ok=True)
    try:
        logf = open(log_path, "x", encoding="utf-8")
    except FileExistsError:
        raise SystemExit(f"REFUSED: log {log_path} already exists")

    def log(msg):
        print(msg, flush=True)
        logf.write(str(msg) + "\n")
        logf.flush()

    t0 = time.time()
    t_start = _dt.datetime.now().isoformat(timespec="seconds")
    try:
        log(f"S35a [{tag}] g={TAG_INDEX[tag]} seeds {seeds} ({len(seeds)}{', PARTIAL' if partial else ''}) | designs "
            f"{list(DESIGNS)} x {N_REDRAWS} re-draws | procedures {list(PROCS)} | workers={a.workers} threads={thread_env()} | "
            f"free memory {mem0} GB | plan SHA-256 {plan_sha} matches | frozen modules match | start {t_start}")
        log(f"  output {out_path} | log {log_path}")
        tasks = [{"h": KEY, "seed": s, "g": TAG_INDEX[tag], "dump": str(dumps[s]),
                  "stored_s8": {"alpha": s8_rows[s]["alpha"], "n_cal": s8_rows[s]["n_cal"],
                                "procedures": {n: s8_rows[s]["procedures"][n] for n in PROCS}}} for s in seeds]
        res = S17.run_tasks(seed_task, tasks, a.workers, "seeds", log)
        rows = [res[(KEY, s)]["row"] for s in seeds]
        timing = {str(s): res[(KEY, s)]["timing"] for s in seeds}
        for row in rows:
            s = row["seed"]
            tm = timing[str(s)]
            b = row["designs"]["bin"]
            c1 = [x["c1"] for x in b]
            ex = [x["extra_draws"] for x in b]
            sc1 = [x["n_cal_class1"] for x in row["designs"]["srs"]]
            part = [v for dz in DESIGNS for v in tm["partitions"][dz]]
            log(f"  seed {s:>2}: regression (1) stored split = stored S8 and (2) r = 0 bin / srs = S8.analyse_seed: exact | "
                f"N_p {row['N_p']} N_1 {row['N_1']} n_cal {row['n_cal']} stored n_cal class 1 "
                f"{row['stored_split']['n_cal_class1']} | bin c1 {c1} extra binomial draws {sum(ex)} "
                f"(per r {ex}) | srs class 1 {min(sc1)}..{max(sc1)} | {tm['total']:.1f}s (per partition "
                f"{np.mean(part):.2f}s, S8 checks {sum(tm['s8_check'].values()):.1f}s)")
        n_cells = len(rows) * len(PROCS) * len(BUDGETS)
        regression = {
            "1_stored_split_equals_stored_S8": {
                "compared": "stored calibration and test split, r = 0 streams: alpha, n_cal, level, n_certified, "
                            "chain_prefix_len and the nine A1.select_and_deploy keys (selected configuration, held, "
                            "calibration coverage and mean shots, test coverage, risk, mean shots) at the five budgets vs "
                            "cc_s8_fs_levels_<tag>.json per_seed[].procedures.{fs_d54, bonf_d360, fs_d18} (S8.compare_by_budget, "
                            "exact)", "stored_file": s8_path.name, "n_seeds": len(rows), "n_cells": n_cells, "exact": True,
                "pass": True},
            "2_r0_partitions_equal_unmodified_S8_analyse_seed": {
                "compared": "r = 0 partition of each design: S8.analyse_seed (unmodified) on an in-memory copy of the dump with "
                            "only p_exact_cal, y_cal, p_exact_test, y_test replaced; alpha, n_cal, n_certified, "
                            "chain_prefix_len and the nine keys at the five budgets, exact", "designs": list(DESIGNS),
                "n_seeds": len(rows), "n_cells": n_cells * len(DESIGNS), "exact": True, "pass": True},
            "internal": {"partitions_are_partitions_of_the_pool": True, "bin_calibration_class1_count_equals_c1": True,
                         "class_wise_redraw_equals_A1_overall_values": True},
            "result": "PASS (a failed check stops the run without output)"}
        log(f"  PASS regression (1): stored split = stored S8 ({n_cells} seed x procedure x budget cells, exact)")
        log(f"  PASS regression (2): r = 0 partitions of {list(DESIGNS)} = unmodified S8.analyse_seed "
            f"({n_cells * len(DESIGNS)} cells, exact)")
        summary = summarise(rows, tag, partial)
        fz1 = S17.frozen_state()
        if not all(v_["match"] for v_ in fz1.values()):
            raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                             + ", ".join(k for k, v_ in fz1.items() if not v_["match"]))
        if S17.sha256_file(Path(__file__)) != script_sha or S17.sha256_file(ROOT / PLAN_REL) != PLAN_SHA256:
            raise SystemExit("ABORT (no output written): the script or the plan changed during the run")
        mh = S17.module_hashes()
        mh["sha256"][Path(__file__).name] = script_sha
        elapsed = round(time.time() - t0, 1)
        out = {"config": config_block(tag, seeds, partial),
               "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}", "script_sha256": script_sha,
                              "plan": PLAN_REL, "plan_sha256": plan_sha, "plan_sha256_embedded": PLAN_SHA256,
                              "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
                              "command_line": [Path(sys.executable).name] + (list(argv) if argv is not None
                                                                             else sys.argv[1:]),
                              "process_argv": [Path(sys.executable).name] + list(sys.argv),
                              "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                              "platform": platform.platform(), "thread_env": thread_env(), "workers": a.workers,
                              "free_memory_gb_at_start": mem0,
                              "frozen_modules": {"before": fz0, "after": fz1, "all_equal_D21_before_and_after": True},
                              "modules": mh, "stored_file_sha256": {s8_path.name: S17.sha256_file(s8_path)},
                              "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                              "log_file": log_path.name, "timing_sec_per_seed": timing, "elapsed_sec": elapsed},
               "regression": regression, "summary": summary, "per_seed": rows, "partial": bool(partial)}
        out, n_conv = clean(out)
        out["provenance"]["non_finite_values_converted_to_null"] = n_conv
        S21.write_exclusive(out_path, out)
        for design in DESIGNS:
            bb = summary["designs"][design]["by_budget"][str(Q3_BUDGET)]
            i1 = bb["item1_r0"]
            g54 = i1["paired_minus_bonf_d360"][COVERING]["raw"]
            d2 = bb["item2_redraw_average"]["procedures"][COVERING]["difference_redraw_average_minus_stored"]
            r3 = bb["item3_redraw_range_and_counts"]["procedures"][COVERING]
            ci = g54["ci95_t"]
            log(f"  {design} B={Q3_BUDGET}: r=0 cov fs_d54 {i1['procedures']['fs_d54']['test_cov_all_seeds_undeployed_as_0']['mean']:.4f}"
                f" bonf_d360 {i1['procedures']['bonf_d360']['test_cov_all_seeds_undeployed_as_0']['mean']:.4f} gain "
                f"{g54['mean']:+.4f} CI {('[%+.4f, %+.4f]' % tuple(ci)) if ci else g54['status']} | re-draw average - stored "
                f"(fs_d54) {d2['mean']:+.4f} | re-draw mean cov fs_d54 {r3['redraw_mean_test_cov']['min']:.4f}.."
                f"{r3['redraw_mean_test_cov']['max']:.4f} | undeployed {r3['n_undeployed']}/{r3['n_cases']} | risk > alpha "
                f"{r3['n_test_risk_above_alpha']} (reweighted {r3['n_test_risk_above_alpha_reweighted']})")
        q3 = summary["q3"]
        log(f"  Q3 (bin; applies to the reading rule: {q3['applies_to_reading_rule']}): (i) "
            f"{q3['i_fs_d54_deploys_every_seed_at_every_budget_r0']['holds']} (ii) "
            f"{q3['ii_r0_B256_fs_d54_minus_bonf_d360_interval_above_0']['holds']} (iii) "
            f"{q3['iii_B256_fs_d54_abs_mean_redraw_average_minus_stored_at_most_0.01']['holds']} -> holds {q3['holds']}"
            f"{' (PARTIAL seed subset)' if partial else ''}")
        log(f"wrote {out_path} ({elapsed}s)")
        return 0
    except BaseException as e:
        log(f"ABORTED ({type(e).__name__}): {e}")
        raise
    finally:
        logf.close()


if __name__ == "__main__":
    raise SystemExit(main())
