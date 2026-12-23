# -*- coding: utf-8 -*-
"""S39 - analysis of the class-weighted retraining (new tags q12_tsw, sb_tsw, mg_tsw) against the main models.

Plan:  docs/03_protocols/06_audit_response_plan_v18b.md sections 2 and 3 (final; its SHA-256 is checked at the start and the end
       of every run and the run is refused when it differs)
Audit: docs/05_review/39_fable_audit_plan_v18b.md (change R5, recommendations 3 and 4, section 4, traps 11 to 15)

Order of the chain (run_s39_chain.py): A1 and S8 of the new tag first (they write cc_a1_fixed_sequence_<tag>.json and
cc_s8_fs_levels_<tag>.json), then this script. It never calls cc_s34_prior_threshold.main (that would place the threshold at
the class prior, an analysis the plan does not contain); it imports the S34 functions and calls them with tau = 1/2.

Blocks per seed (new model = dump cc_<tag>_seed<s>.npz, main model = dump cc_<main>_seed<s>.npz):
  a         plan 2 (a): the stored S8 deployments of the new tag (fs_d54 primary, fs_d18, bonf_d360, bonf_d1080; target
            alpha = 0.8 x dev error of the new model, A1.alpha_from_dev) redrawn with default_rng(2000 + seed) on A1's path
            (S34.half_redraw) for the class-wise accepted and error counts; the redraw must equal the stored test coverage,
            risk and mean shots exactly. The overall-target path of S34 (iu_pvalues with one class, certify, deploy_tau at
            1/2) must reproduce the stored S8 of the new tag at the four levels (n_certified, chain prefixes, nine keys).
  a_main    the same redraw of the stored S8 deployments of the main model (its own alpha); at fs_d54 the class counts
            must equal the stored cc_s34_prior_threshold_<main>.json per_seed[].half_threshold_fs_d54 exactly (trap 15).
  a_common  table-only row (plan R4, audit recommendation 4, the S13 common-target way): the overall target alpha of the
            main model (stored S8) applied to the new model on the same path (tau = 1/2, four levels).
  b         plan 2 (b): class-wise targets alpha_y = 0.8 x share of the dev inputs of class y with 1{p_1 >= 1/2} != y
            (S34.class_targets_tau(p_dev, y_dev, 0.5)), intersection-union p-values (S34.iu_pvalues), the four levels
            (S34.certify), deployment S34.deploy_tau(..., tau = 1/2, alpha_class = targets) with the new model's own alpha
            (trap 14).
  b_main    the main model on the path of (b) (paired counterpart; equals the stored S27 at B = 256 and 1024 for sb_ts and
            mg_ts, regression (2); no stored file exists for q12_ts).
  c         plan 2 (c): the stored S34 targets of the main model (results/cc_s34_prior_threshold_<main>.json per_seed[].
            alpha_class, the JSON floats as they are, string keys, trap 13) applied to the new model at tau = 1/2 in the same
            call as (b).
  c_main    the stored S34 deployments of the main model (paired counterpart of R2, read from the stored file).
  d         plan 2 (d): accuracy, balanced accuracy, class error rates (argmax prediction, as the training runner records its
            test metrics) and NLL = -mean log max(p_y, 1e-12) on the dev and test splits from the exact probabilities, for both
            models; the main model's test accuracy and balanced accuracy must equal the stored merged training JSON exactly,
            and so must the new model's.
Checks per seed: S34 regression (1) (config_decisions_tau at 1/2 equals A1.config_decisions on the calibration split, exact),
class counts sum to the totals, and the checks named above. Any failure stops the run without output.

Summary per block, level and budget: certified seeds, deployed seeds, test coverage (mean over all seeds with undeployed = 0
and over the deployed seeds, 95% t intervals), deployments whose test risk is above the target (overall target for a and
a_common; for b and c a class risk defined and above its alpha_y), pooled class-wise error rate and coverage, pooled overall
selective risk, and same-seed differences new - counterpart (mean and 95% t interval): test coverage (all seeds and seeds
deployed by both), class 1 and class 0 error rates and coverages among accepted inputs (pairs: both deployed and the class has
at least one accepted input in both; dropped seeds counted by reason), each with the R3 wording code (below / above /
contains_0 from the interval; fewer than 10 pairs: no direction). Balanced accuracy differences come from (d).

Plan regressions (1) to (3) run on the main tags (run_s39_chain.py --regress, function regress_task here); a passing record
of that run is required (--regress-record) and is summarised in the output's `regression` block.

Usage (through the chain runner, which registers the tag):  run_s39_chain.py --tag sb_tsw --regress-record <record.json>
Output results/cc_s39_class_weight_<tag>.json (exclusive create). CPU only, numpy / scipy, one BLAS thread per process.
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
import cc_s8_fs_levels as S8  # noqa: E402  (compare_by_budget)
import cc_s14_classwise as S14  # noqa: E402  (classwise)
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, seed_files, sha256_file, run_tasks, summ)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (write_exclusive, free_memory_gb)
import cc_s27_classwise_certificate as S27  # noqa: E402  (dev_class_targets: recorded beside the 1/2 targets)
import cc_s34_prior_threshold as S34  # noqa: E402  (the functions of plan 2 (b), (c); never S34.main)

PLAN = "docs/03_protocols/06_audit_response_plan_v18b.md sections 2 and 3 (S39)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v18b.md"
PLAN_SHA256 = "750a9c521a7ed5607641fd211909ecb6c727ac73335da21862523aed38d5c0b0"
AUDIT_REL = "docs/05_review/39_fable_audit_plan_v18b.md"
AUDIT_SHA256 = "82afc65f029346c127f84aebf8da7a7b9b76fad923aa350c0735e3dd20b25206"

# ---- plan constants ---------------------------------------------------------------------------------------------------
NEW_TAGS = {"q12_tsw": {"main": "q12_ts", "dataset": "cc", "task": "Credit Card"},
            "sb_tsw": {"main": "sb_ts", "dataset": "sb", "task": "Spambase"},
            "mg_tsw": {"main": "mg_ts", "dataset": "mg", "task": "MAGIC"}}
MAIN_TAGS = ("q12_ts", "sb_ts", "mg_ts")
S27_MAIN_TAGS = ("sb_ts", "mg_ts")                    # main tags with a stored S27 file (regression (2))
# ---- tag registration (run_s39_chain.py adds the new tag before main(); nothing else changes) -------------------------
TAG_SEEDS: dict = {}
DATASET: dict = {}

SEEDS = list(range(20))
HALF = 0.5
LEVEL_ORDER = ("fs_d54", "fs_d18", "bonf_d1080", "bonf_d360")      # plan 2: fs_d54 primary; the others in the tables
PRIMARY = "fs_d54"
BUDGETS = list(A1.BUDGETS)
R_BUDGET = 256
BODY_RULE_MIN = 18                                     # R1 (the S34 threshold)
MIN_N_DIRECTION = 10                                   # R3: fewer pairs -> no direction
CLASSES = (0, 1)
BLOCKS = ("a", "a_common", "b", "c")
COUNTERPART = {"a": "a_main", "a_common": "a_main", "b": "b_main", "c": "c_main"}
TARGET_TEXT = {"a": "overall alpha of the new model (A1.alpha_from_dev, 0.8 x dev error)",
               "a_common": "overall alpha of the main model (stored S8 of the main tag), applied to the new model",
               "b": "class-wise alpha_y = 0.8 x dev share of class y with 1{p_1 >= 1/2} != y, new model",
               "c": "class-wise alpha_y of the main model stored by S34 (cc_s34_prior_threshold_<main>.json)"}
COUNTERPART_TEXT = {"a": "main model, stored S8 deployments redrawn (A1 path), its own alpha",
                    "a_common": "main model, stored S8 deployments redrawn (A1 path), its own alpha",
                    "b": "main model on the path of (b) (tau = 1/2, its own 1/2 targets)",
                    "c": "stored S34 of the main model (threshold at the class prior, the same alpha_y)"}
QUANTITIES = (("err1", 1, "error_rate_accepted"), ("err0", 0, "error_rate_accepted"),
              ("cov1", 1, "coverage"), ("cov0", 0, "coverage"))
# plan values quoted in sections 0 and 3 (checked against the stored S34 files; half a unit of the last digit)
PLAN_S34_B256 = {"q12_ts": {"n_deployed": 5, "cov_all": (0.0865, 4), "cov_deployed": (0.346, 3), "err1_all": (0.907, 3)},
                 "sb_ts": {"n_deployed": 18, "cov_all": (0.5603, 4), "cov_deployed": (0.623, 3), "err1_all": (0.153, 3)},
                 "mg_ts": {"n_deployed": 16, "cov_all": (0.4410, 4), "cov_deployed": (0.551, 3), "err1_all": (0.495, 3)}}
TOL = S34.TOL                                          # 1e-12
REAL_KEYS = ("lambda", "dshot", "cal_cov", "cal_cost", "test_cov", "test_risk", "test_cost")
KEY = "-"
assert A1.N_CHAINS == 18 and A1.N_LAM == 20 and set(LEVEL_ORDER) == set(S34.LEVELS)


# ------------------------------------------------------------------------------------- small definitions
def balanced_accuracy(pred, y) -> float:
    """cc_core.balanced_accuracy, the same arithmetic (mean over the present classes of the class recall)."""
    rec = []
    for c in CLASSES:
        m = y == c
        if m.sum() == 0:
            continue
        rec.append(float((pred[m] == c).mean()))
    return float(np.mean(rec))


def full_metrics(p, y) -> dict:
    """Plan 2 (d) on one split: argmax prediction, exact probabilities, no shots."""
    p, y = np.asarray(p, float), np.asarray(y).astype(int)
    pred = p.argmax(1)
    pt = p[np.arange(len(y)), y]
    return {"n": int(len(y)), "acc": float((pred == y).mean()), "bacc": balanced_accuracy(pred, y),
            "error_class": {str(c): (float((pred[y == c] != c).mean()) if (y == c).any() else None) for c in CLASSES},
            "nll": float(-np.log(np.maximum(pt, 1e-12)).mean()),
            "n_p1_exactly_half": int((p[:, 1] == HALF).sum())}


def wording_code(ps: dict) -> str:
    """R3: the wording is fixed by the 95% t interval of the paired difference only."""
    if ps is None or ps.get("n", 0) < MIN_N_DIRECTION:
        return "n_below_10"
    if ps.get("ci95_t") is None:
        return "no_interval"
    side = S21.interval_side(ps["ci95_t"])
    return {"below": "below", "above": "above", "contains_0": "contains_0"}[side]


def paired(values) -> dict:
    """S34.paired_summary (mean, sd, 95% t interval; n < 2 or sd 0: no interval) plus the R3 wording code."""
    ps = S34.paired_summary(values)
    ps["wording"] = wording_code(ps)
    return ps


def _cls(rec, y):
    return rec["class"][str(y)]


def pair_quantity(new_recs, main_recs, seeds, y: int, field: str) -> dict:
    """R3 pairs: both models deployed and the class has at least one accepted test input in both; dropped seeds by reason."""
    vals, used, drop = [], [], {"no_deployment": [], "no_accepted_input": []}
    for s, a, b in zip(seeds, new_recs, main_recs):
        if a is None or b is None:
            drop["no_deployment"].append(s)
        elif _cls(a, y)["n_accepted"] == 0 or _cls(b, y)["n_accepted"] == 0:
            drop["no_accepted_input"].append(s)
        else:
            vals.append(float(_cls(a, y)[field]) - float(_cls(b, y)[field]))
            used.append(s)
    out = paired(vals)
    out.update({"seeds": used, "n_dropped": {k: len(v) for k, v in drop.items()}, "dropped_seeds": drop})
    return out


def coverage_pairs(new_recs, main_recs) -> dict:
    """Test coverage, new - counterpart: all seeds (undeployed coverage 0) and the seeds deployed by both."""
    allv = [(0.0 if a is None else a["test_cov"]) - (0.0 if b is None else b["test_cov"]) for a, b in zip(new_recs, main_recs)]
    both = [a["test_cov"] - b["test_cov"] for a, b in zip(new_recs, main_recs) if a is not None and b is not None]
    return {"all_seeds_undeployed_as_0": paired(allv), "deployed_by_both": paired(both)}


# ------------------------------------------------------------------------------------- the paths of plan 2
def overall_levels(m, k, n_cal, cost, pt, yt, seed, alpha_target, cache, levels=LEVEL_ORDER) -> dict:
    """Overall target (one class) at tau = 1/2 on the S34 path: iu_pvalues, certify, deploy_tau (A1's enumeration and draws)."""
    order = A1.primary_order(A1.LAMBDA_GRID)
    p, _ = S34.iu_pvalues(np.asarray(m)[None], np.asarray(k)[None], [alpha_target])
    out = {}
    for name in levels:
        cert = S34.certify(p, name, order)
        certified, by = S34.deploy_tau(cert, m, n_cal, cost, pt, yt, seed, alpha_target, HALF, None, cache)
        rec = {"level": S34.level_of(name), "n_certified": len(certified), "by_budget": by}
        if S34.LEVELS[name][0] == "fs":
            rec["chain_prefix_len"] = S34.chain_prefix(cert)
        out[name] = rec
    return out


def classwise_levels(my, ky, m, n_cal, cost, pt, yt, seed, alpha, tau, alpha_y, cache, levels=LEVEL_ORDER) -> dict:
    """Class-wise targets alpha_y given from outside (plan 2 (b) and (c), regression (3)): S34.iu_pvalues, S34.certify,
    S34.deploy_tau(..., tau, alpha_class=alpha_y) with the overall alpha of the same model (trap 14)."""
    order = A1.primary_order(A1.LAMBDA_GRID)
    p, P = S34.iu_pvalues(my, ky, alpha_y)
    out = {}
    for name in levels:
        cert = S34.certify(p, name, order)
        certified, by = S34.deploy_tau(cert, m, n_cal, cost, pt, yt, seed, alpha, tau, alpha_y, cache)
        rec = {"level": S34.level_of(name), "n_certified": len(certified), "by_budget": by}
        if S34.LEVELS[name][0] == "fs":
            rec["chain_prefix_len"] = S34.chain_prefix(cert)
            rec["first_node"] = S34.first_node_report(cert, p, P, my, alpha_y, order)
        out[name] = rec
    return out


def half_counts(pc, yc, seed):
    """S34 regression (1) and the class counts at tau = 1/2 on the calibration split."""
    acc_a, err_a, cost_a = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    acc_h, err_h, cost_h, _pred = S34.config_decisions_tau(pc, yc, A1.SEED_CAL, seed, HALF)
    same = bool(np.array_equal(acc_h, acc_a) and np.array_equal(err_h, err_a) and np.array_equal(cost_h, cost_a))
    del acc_a, err_a, _pred
    if not same:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): S34 (1) config_decisions_tau at 1/2 differs from "
                         f"A1.config_decisions")
    m, k, my, ky = S34.class_counts(acc_h, err_h, yc)
    return m, k, my, ky, cost_h, int(acc_h.sum())


def counts_of(rec) -> dict:
    return {str(y): [rec["class"][str(y)]["n"], rec["class"][str(y)]["n_accepted"], rec["class"][str(y)]["n_errors_accepted"]]
            for y in CLASSES}


def redraw_levels(pt, yt, s8_row: dict, seed: int, alpha: float, compare_overall: dict | None) -> dict:
    """Plan 2 (a): the stored S8 deployments redrawn on A1's path (S34.half_redraw: exact equality with the stored test
    coverage, risk, mean shots). With `compare_overall` (the overall_levels output) the class counts must equal those of the
    S34-path deployment of the same level and budget."""
    out = {}
    for name in LEVEL_ORDER:
        st = s8_row["procedures"][name]
        by = {}
        for B in BUDGETS:
            sb = st["by_budget"].get(str(B))
            by[str(B)] = None if sb is None else S34.half_redraw(pt, yt, sb, seed, alpha)
            if compare_overall is not None:
                other = compare_overall[name]["by_budget"][str(B)]
                if (by[str(B)] is None) != (other is None) or (other is not None and counts_of(other) != counts_of(by[str(B)])):
                    raise SystemExit(f"INTERNAL CHECK FAILED seed {seed} {name} B={B}: class counts of the S34-path deployment "
                                     f"differ from the redrawn stored S8 deployment")
        out[name] = {"level": st["level"], "n_certified": st["n_certified"], "by_budget": by}
    return out


def compare_overall_with_s8(seed: int, ov: dict, s8_row: dict) -> list:
    bad = []
    for name in LEVEL_ORDER:
        st = s8_row["procedures"][name]
        if abs(float(st["level"]) - S34.level_of(name)) > TOL:
            bad.append(f"{name}: stored level {st['level']} vs {S34.level_of(name)}")
        if ov[name]["n_certified"] != st["n_certified"]:
            bad.append(f"{name}: n_certified {ov[name]['n_certified']} vs stored {st['n_certified']}")
        if "chain_prefix_len" in ov[name] and ov[name]["chain_prefix_len"] != st.get("chain_prefix_len"):
            bad.append(f"{name}: chain_prefix_len differs from the stored one")
        bad += [f"{name}: {x}" for x in S8.compare_by_budget(S34.nine_keys(ov[name]["by_budget"]), st["by_budget"])]
    return bad


def compare_deployments(seed: int, ours: dict, stored: dict, label: str) -> tuple:
    """Regression (3): n_certified and, at the five budgets, the nine keys (reals within 1e-12, the rest exact) and the class
    counts n_accepted, n_errors_accepted (exact) of one level; chain_prefix_len exact as well."""
    bad, mx = [], 0.0
    if ours["n_certified"] != stored["n_certified"]:
        bad.append(f"seed {seed} {label}: n_certified {ours['n_certified']} vs stored {stored['n_certified']}")
    if "chain_prefix_len" in stored and ours.get("chain_prefix_len") != stored["chain_prefix_len"]:
        bad.append(f"seed {seed} {label}: chain_prefix_len differs")
    for B in BUDGETS:
        x, s = ours["by_budget"].get(str(B)), stored["by_budget"].get(str(B))
        if (x is None) != (s is None):
            bad.append(f"seed {seed} {label} B={B}: deployed {x is not None} vs stored {s is not None}")
            continue
        if x is None:
            continue
        for key in ("policy", "held"):
            if x[key] != s[key]:
                bad.append(f"seed {seed} {label} B={B}: {key} {x[key]!r} vs stored {s[key]!r}")
        for key in REAL_KEYS:
            mx = max(mx, S34._close(x[key], s[key], f"seed {seed} {label} B={B} {key}", bad))
        for y in CLASSES:
            for key in ("n_accepted", "n_errors_accepted"):
                if x["class"][str(y)][key] != s["class"][str(y)][key]:
                    bad.append(f"seed {seed} {label} B={B} class[{y}].{key} {x['class'][str(y)][key]} vs stored "
                               f"{s['class'][str(y)][key]}")
    return bad, mx


def _load(path):
    d = np.load(path)
    return {k: d[k] for k in ("seed", "p_exact_cal", "y_cal", "p_exact_test", "y_test", "p_exact_dev", "y_dev")}


def _split(d):
    return (np.asarray(d["p_exact_cal"]), np.asarray(d["y_cal"]).astype(int), np.asarray(d["p_exact_test"]),
            np.asarray(d["y_test"]).astype(int), np.asarray(d["p_exact_dev"]), np.asarray(d["y_dev"]).astype(int))


def _strip_stored(levels: dict) -> dict:
    """Stored S34 level records without the first-node detail (the counterpart of (c))."""
    return {name: {"level": v["level"], "n_certified": v["n_certified"], "by_budget": v["by_budget"]}
            for name, v in levels.items() if name in LEVEL_ORDER}


# ------------------------------------------------------------------------------------- worker tasks
def seed_task(t: dict) -> dict:
    """All blocks of one seed (new tag); SystemExit on any failed check."""
    d, dm = _load(t["dump"]), _load(t["main_dump"])
    seed = int(d["seed"])
    if seed != t["seed"] or int(dm["seed"]) != t["seed"]:
        raise SystemExit(f"seed field differs from task seed {t['seed']}")
    pc, yc, pt, yt, pdev, ydev = _split(d)
    mpc, myc, mpt, myt, mpdev, mydev = _split(dm)
    checks = {}
    # the split is the main model's (the training runner's --verify checked it; checked again on the labels)
    for nm, a_, b_ in (("y_cal", yc, myc), ("y_test", yt, myt), ("y_dev", ydev, mydev)):
        if not np.array_equal(a_, b_):
            raise SystemExit(f"CHECK FAILED seed {seed}: {nm} of the new dump differs from the main dump")
    n_cal = len(yc)
    alpha = A1.alpha_from_dev(d)
    alpha_main = A1.alpha_from_dev(dm)
    s8n, s8m, s34m = t["stored_s8_new"], t["stored_s8_main"], t["stored_s34_main"]
    bad = []
    if alpha != s8n["alpha"]:
        bad.append(f"alpha {alpha!r} vs stored S8 of the new tag {s8n['alpha']!r}")
    if n_cal != s8n["n_cal"]:
        bad.append(f"n_cal {n_cal} vs stored S8 {s8n['n_cal']}")
    if alpha_main != s8m["alpha"] or alpha_main != s34m["alpha"]:
        bad.append(f"main alpha {alpha_main!r} vs stored S8 {s8m['alpha']!r} / S34 {s34m['alpha']!r}")
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): " + " | ".join(bad))

    # ---- new model: S34 regression (1) and the class counts at 1/2
    m, k, my, ky, cost, n_acc = half_counts(pc, yc, seed)
    checks["s34_1_new_n_cal_accepted"] = n_acc
    cache = {}
    # ---- (a) overall-target path equals the stored S8 of the new tag; redraw of the stored deployments
    ov = overall_levels(m, k, n_cal, cost, pt, yt, seed, alpha, cache)
    bad = compare_overall_with_s8(seed, ov, s8n)
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): overall-target path vs stored S8 of the new "
                         f"tag: " + " | ".join(bad[:6]))
    block_a = redraw_levels(pt, yt, s8n, seed, alpha, ov)
    # ---- a_common: the main model's overall alpha on the new model
    block_ac = overall_levels(m, k, n_cal, cost, pt, yt, seed, alpha_main, cache)
    # ---- (b) class-wise targets at 1/2
    alpha_b = S34.class_targets_tau(pdev, ydev, HALF)
    alpha_arg = S27.dev_class_targets(pdev, ydev)
    block_b = classwise_levels(my, ky, m, n_cal, cost, pt, yt, seed, alpha, HALF, alpha_b, cache)
    # ---- (c) stored S34 targets of the main model, the JSON floats as they are
    alpha_c = [s34m["alpha_class"][str(y)] for y in CLASSES]
    block_c = classwise_levels(my, ky, m, n_cal, cost, pt, yt, seed, alpha, HALF, alpha_c, cache)
    checks["n_test_configurations_drawn_new"] = len(cache)

    # ---- main model: redraw of its stored S8 deployments (trap 15) and its (b) path
    mm, mk, mmy, mky, mcost, mn_acc = half_counts(mpc, myc, seed)
    checks["s34_1_main_n_cal_accepted"] = mn_acc
    mcache = {}
    block_am = redraw_levels(mpt, myt, s8m, seed, alpha_main, None)
    half_st = s34m["half_threshold_fs_d54"]
    for B in BUDGETS:
        x, s = block_am[PRIMARY]["by_budget"][str(B)], half_st.get(str(B))
        if (x is None) != (s is None) or (x is not None and (counts_of(x) != counts_of(s)
                                                             or x["test_risk_above_alpha"] != s["test_risk_above_alpha"])):
            raise SystemExit(f"REGRESSION FAILED seed {seed} B={B} (no output written): main fs_d54 class counts differ from "
                             f"the stored S34 half_threshold_fs_d54")
    alpha_bm = S34.class_targets_tau(mpdev, mydev, HALF)
    block_bm = classwise_levels(mmy, mky, mm, len(myc), mcost, mpt, myt, seed, alpha_main, HALF, alpha_bm, mcache)
    reg2 = None
    if t["stored_s27_main"] is not None:
        bad2, mx2 = S34.compare_s27(seed, alpha_bm, block_bm[PRIMARY]["n_certified"], block_bm[PRIMARY]["chain_prefix_len"],
                                    block_bm[PRIMARY]["by_budget"], t["stored_s27_main"])
        if bad2:
            raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): main (b) path vs stored S27: "
                             + " | ".join(bad2[:6]))
        reg2 = mx2

    # ---- (d)
    dnew = {sp: full_metrics(p_, y_) for sp, p_, y_ in (("dev", pdev, ydev), ("test", pt, yt), ("cal", pc, yc))}
    dmain = {sp: full_metrics(p_, y_) for sp, p_, y_ in (("dev", mpdev, mydev), ("test", mpt, myt), ("cal", mpc, myc))}
    for who, dd, vq in (("main", dmain, t["main_vqc"]), ("new", dnew, t["new_vqc"])):
        if vq is None:
            continue
        if dd["test"]["acc"] != vq["test_acc"] or dd["test"]["bacc"] != vq["test_bacc"]:
            raise SystemExit(f"CHECK FAILED seed {seed}: {who} test accuracy / balanced accuracy from the dump differ from the "
                             f"stored merged training JSON")
    row ={"seed": seed, "alpha": alpha, "alpha_main": alpha_main, "n_cal": n_cal, "n_test": int(len(yt)),
           "n_dev": int(len(ydev)),
           "n_cal_class": {str(y): int((yc == y).sum()) for y in CLASSES},
           "n_test_class": {str(y): int((yt == y).sum()) for y in CLASSES},
           "n_dev_class": {str(y): int((ydev == y).sum()) for y in CLASSES},
           "p1_exactly_half": {"new": {sp: dnew[sp]["n_p1_exactly_half"] for sp in dnew},
                               "main": {sp: dmain[sp]["n_p1_exactly_half"] for sp in dmain}},
           "a": {"target": alpha, "levels": block_a},
           "a_main": {"target": alpha_main, "levels": block_am},
           "a_common": {"target": alpha_main, "levels": block_ac},
           "b": {"alpha_class": {str(y): alpha_b[i] for i, y in enumerate(CLASSES)},
                 "alpha_class_argmax": {str(y): alpha_arg[i] for i, y in enumerate(CLASSES)},
                 "targets_differ_from_argmax": bool(alpha_b != alpha_arg),
                 "alpha_zero_class": bool(any(a_ is None or a_ == 0 for a_ in alpha_b)),
                 "no_dev_input_class": [str(y) for i, y in enumerate(CLASSES) if alpha_b[i] is None],
                 "levels": block_b},
           "b_main": {"alpha_class": {str(y): alpha_bm[i] for i, y in enumerate(CLASSES)},
                      "alpha_zero_class": bool(any(a_ is None or a_ == 0 for a_ in alpha_bm)), "levels": block_bm,
                      "stored_s27_max_abs_diff": reg2},
           "c": {"alpha_class": {str(y): alpha_c[i] for i, y in enumerate(CLASSES)},
                 "alpha_zero_class": bool(any(a_ is None or a_ == 0 for a_ in alpha_c)), "levels": block_c},
           "c_main": {"tau": s34m["tau"], "alpha_class": s34m["alpha_class"], "levels": _strip_stored(s34m["levels"])},
           "d": {"new": dnew, "main": dmain},
           "checks": checks}
    return {"row": row}


def regress_task(t: dict) -> dict:
    """Plan regressions on one main seed: S34 (1); (2) the path of (b) against the stored S27 (sb_ts, mg_ts); (3) the stored
    S34 tau and alpha_y put into the same function path against the stored S34 fs_d54. Returns the comparison record (does
    not raise on a mismatch; the caller decides)."""
    d = _load(t["dump"])
    seed = int(d["seed"])
    pc, yc, pt, yt, pdev, ydev = _split(d)
    n_cal = len(yc)
    alpha = A1.alpha_from_dev(d)
    st34 = t["stored_s34"]
    out = {"tag": t["tag"], "seed": seed, "n_dev_p1_exactly_half": int((pdev[:, 1] == HALF).sum())}
    acc_a, err_a, cost_a = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    acc_h, err_h, cost_h, _p = S34.config_decisions_tau(pc, yc, A1.SEED_CAL, seed, HALF)
    out["s34_1_equal"] = bool(np.array_equal(acc_h, acc_a) and np.array_equal(err_h, err_a) and np.array_equal(cost_h, cost_a))
    del acc_a, err_a, _p
    m, k, my, ky = S34.class_counts(acc_h, err_h, yc)
    del acc_h, err_h
    cache = {}
    if t["stored_s27"] is not None:
        alpha_y = S34.class_targets_tau(pdev, ydev, HALF)
        lv = classwise_levels(my, ky, m, n_cal, cost_h, pt, yt, seed, alpha, HALF, alpha_y, cache, (PRIMARY,))[PRIMARY]
        bad2, mx2 = S34.compare_s27(seed, alpha_y, lv["n_certified"], lv["chain_prefix_len"], lv["by_budget"], t["stored_s27"])
        out["reg2"] = {"pass": not bad2, "mismatches": bad2[:8], "max_abs_diff": mx2}
    else:
        out["reg2"] = None
    tau = st34["tau"]
    if S34.dev_prior(ydev) != tau or alpha != st34["alpha"]:
        out["reg3"] = {"pass": False, "mismatches": [f"tau {S34.dev_prior(ydev)!r} / alpha {alpha!r} vs stored {tau!r} / "
                                                     f"{st34['alpha']!r}"], "max_abs_diff": None}
        return out
    alpha_y3 = [st34["alpha_class"][str(y)] for y in CLASSES]
    acc, err, cost, _p = S34.config_decisions_tau(pc, yc, A1.SEED_CAL, seed, tau)
    m3, k3, my3, ky3 = S34.class_counts(acc, err, yc)
    del acc, err, _p
    lv3 = classwise_levels(my3, ky3, m3, n_cal, cost, pt, yt, seed, alpha, tau, alpha_y3, cache, (PRIMARY,))[PRIMARY]
    bad3, mx3 = compare_deployments(seed, lv3, st34["levels"][PRIMARY], "fs_d54")
    out["reg3"] = {"pass": not bad3, "mismatches": bad3[:8], "max_abs_diff": mx3}
    return out


# ------------------------------------------------------------------------------------- statistics
def tsum(values) -> dict:
    return S34.tsum(values)


def _recs(rows, block, level, B):
    return [r[block]["levels"][level]["by_budget"][str(B)] for r in rows]


def _class_above(rec) -> bool:
    """A class risk defined and above its target (b, c)."""
    for y in CLASSES:
        c = rec["class"][str(y)]
        if c["error_rate_accepted"] is not None and c.get("target") is not None and c["error_rate_accepted"] > c["target"]:
            return True
    return False


def summarise_counterpart(rows, block, level, B, new_dep) -> dict:
    mrecs = _recs(rows, COUNTERPART[block], level, B)
    n = len(rows)
    dep = [i for i in range(n) if mrecs[i] is not None]
    cov = [mrecs[i]["test_cov"] if mrecs[i] is not None else 0.0 for i in range(n)]
    same = [mrecs[i] for i in new_dep if mrecs[i] is not None]
    return {"source": COUNTERPART_TEXT[block], "n_deployed": len(dep), "seeds_deployed": [rows[i]["seed"] for i in dep],
            "n_seeds_with_certified_configuration": int(sum(r[COUNTERPART[block]]["levels"][level]["n_certified"] > 0
                                                             for r in rows)),
            "test_cov_all_seeds_undeployed_as_0": tsum(cov), "test_cov_deployed_seeds": tsum([cov[i] for i in dep]),
            "pooled_all_seeds": S34.pooled_block([mrecs[i] for i in dep]),
            "pooled_same_seeds_as_new_deployments": S34.pooled_block(same),
            "n_same_seeds_as_new_deployments": len(same)}


def summarise_cell(rows: list, block: str, level: str, B: int) -> dict:
    n = len(rows)
    seeds = [r["seed"] for r in rows]
    recs = _recs(rows, block, level, B)
    mrecs = _recs(rows, COUNTERPART[block], level, B)
    dep = [i for i in range(n) if recs[i] is not None]
    drecs = [recs[i] for i in dep]
    cov = [recs[i]["test_cov"] if recs[i] is not None else 0.0 for i in range(n)]
    pol = {}
    for x in recs:
        kk = "none" if x is None else x["policy"]
        pol[kk] = pol.get(kk, 0) + 1
    classwise = block in ("b", "c")
    out = {"block": block, "level": level, "budget": B, "target": TARGET_TEXT[block], "n_seeds": n,
           "n_seeds_with_certified_configuration": int(sum(r[block]["levels"][level]["n_certified"] > 0 for r in rows)),
           "n_deployed": len(dep), "seeds_deployed": [seeds[i] for i in dep],
           "seeds_undeployed": [seeds[i] for i in range(n) if recs[i] is None], "policy_counts": pol,
           "test_cov_all_seeds_undeployed_as_0": tsum(cov), "test_cov_deployed_seeds": tsum([cov[i] for i in dep]),
           "mean_test_risk_deployed_defined": S34._mean([x["test_risk"] for x in drecs if x["test_risk"] is not None]),
           "n_test_risk_undefined": int(sum(x["test_risk"] is None for x in drecs)),
           "pooled": S34.pooled_block(drecs),
           "mean_test_cost_deployed": S34._mean([x["test_cost"] for x in drecs])}
    if classwise:
        out["n_test_risk_above_target"] = int(sum(_class_above(x) for x in drecs))
        out["target_rule"] = "a class risk defined and above its alpha_y"
        out["n_both_classes_held"] = int(sum(bool(x["both_classes_held"]) for x in drecs))
        out["n_deployments_with_undefined_class_risk"] = int(sum(bool(x["class_risk_undefined"]) for x in drecs))
        out["n_overall_test_risk_above_own_alpha"] = int(sum(bool(x["test_risk_above_alpha"]) for x in drecs))
        out["n_seeds_alpha_zero_class"] = int(sum(r[block]["alpha_zero_class"] for r in rows))
    else:
        out["n_test_risk_above_target"] = int(sum(bool(x["test_risk_above_alpha"]) for x in drecs))
        out["target_rule"] = "overall test risk defined and above the block's overall target"
    out["counterpart"] = summarise_counterpart(rows, block, level, B, dep)
    out["paired_new_minus_counterpart"] = {"test_cov": coverage_pairs(recs, mrecs)}
    for name, y, field in QUANTITIES:
        out["paired_new_minus_counterpart"][name] = pair_quantity(recs, mrecs, seeds, y, field)
    return out


def summarise_d(rows: list) -> dict:
    out = {}
    for sp in ("dev", "test", "cal"):
        blk = {}
        for met in ("acc", "bacc", "nll", "err0", "err1"):
            def get(r, who):
                x = r["d"][who][sp]
                return x["error_class"][met[-1]] if met.startswith("err") else x[met]
            nv = [get(r, "new") for r in rows]
            mv = [get(r, "main") for r in rows]
            ok = [i for i in range(len(rows)) if nv[i] is not None and mv[i] is not None]
            blk[met] = {"new": tsum([nv[i] for i in ok]), "main": tsum([mv[i] for i in ok]),
                        "paired_new_minus_main": paired([nv[i] - mv[i] for i in ok])}
        out[sp] = blk
    return out


def summarise(rows: list, tag: str, stored34_summary: dict, training: dict) -> dict:
    main = NEW_TAGS[tag]["main"]
    out = {"n_seeds": len(rows), "tag": tag, "main_tag": main,
           "alpha": {"new": tsum([r["alpha"] for r in rows]), "main": tsum([r["alpha_main"] for r in rows])},
           "alpha_class": {blk: {str(y): tsum([r[blk]["alpha_class"][str(y)] for r in rows
                                                if r[blk]["alpha_class"][str(y)] is not None]) for y in CLASSES}
                           for blk in ("b", "b_main", "c")},
           "blocks": {}}
    for blk in BLOCKS:
        out["blocks"][blk] = {name: {str(B): summarise_cell(rows, blk, name, B) for B in BUDGETS} for name in LEVEL_ORDER}
    out["d"] = summarise_d(rows)
    # ---- missing cases (plan 3)
    out["missing_cases"] = {
        "ga_b_seeds_alpha_zero_or_no_dev_input": [r["seed"] for r in rows if r["b"]["alpha_zero_class"]],
        "ga_c_seeds_alpha_zero_or_missing": [r["seed"] for r in rows if r["c"]["alpha_zero_class"]],
        "ra_dev_p1_exactly_half_by_seed": {str(r["seed"]): r["p1_exactly_half"]["new"]["dev"] for r in rows},
        "ra_flagged_seeds": [r["seed"] for r in rows if r["p1_exactly_half"]["new"]["dev"] > 0],
        "b_targets_differ_from_argmax_seeds": [r["seed"] for r in rows if r["b"]["targets_differ_from_argmax"]]}
    # ---- R1 value of this tag
    cb = out["blocks"]["b"][PRIMARY][str(R_BUDGET)]
    out["R1"] = {"value_b_fs_d54_B256_n_deployed": cb["n_deployed"], "n_seeds": cb["n_seeds"], "threshold": BODY_RULE_MIN,
                 "at_or_above_threshold": bool(cb["n_deployed"] >= BODY_RULE_MIN),
                 "note": "R1 is read only when all three tags are present (plan 3 (ma)); this is the value of one tag"}
    # ---- R2
    cc = out["blocks"]["c"][PRIMARY][str(R_BUDGET)]
    st = stored34_summary["levels"][PRIMARY]["by_budget"][str(R_BUDGET)]
    out["R2"] = {"s39": {"n_deployed": cc["n_deployed"], "test_cov_all_seeds_undeployed_as_0": cc["test_cov_all_seeds_undeployed_as_0"],
                         "test_cov_deployed_seeds": cc["test_cov_deployed_seeds"]},
                 "s34_stored": {"n_deployed": st["n_deployed"],
                                "test_cov_all_seeds_undeployed_as_0": st["test_cov_all_seeds_undeployed_as_0"],
                                "test_cov_deployed_seeds": st["test_cov_deployed_seeds"],
                                "n_seeds_alpha_zero_class": st["n_seeds_alpha_zero_class"]},
                 "s34_counterpart_recomputed_from_per_seed": {
                     "n_deployed": cc["counterpart"]["n_deployed"],
                     "test_cov_all_seeds_undeployed_as_0": cc["counterpart"]["test_cov_all_seeds_undeployed_as_0"]["mean"],
                     "test_cov_deployed_seeds": cc["counterpart"]["test_cov_deployed_seeds"]["mean"]},
                 "paired_s39_minus_s34": cc["paired_new_minus_counterpart"]["test_cov"]}
    # ---- R3
    ca = out["blocks"]["a"][PRIMARY][str(R_BUDGET)]
    hs = stored34_summary["levels"][PRIMARY]["by_budget"][str(R_BUDGET)]["half_threshold_fs_d54"]["all_seeds"]
    out["R3"] = {"new_pooled": ca["pooled"], "new_n_deployed": ca["n_deployed"],
                 "main_all_seeds_pooled": ca["counterpart"]["pooled_all_seeds"],
                 "main_all_seeds_pooled_stored_s34": {str(y): {k: hs["pooled"]["class"][str(y)][k] for k in
                                                               ("pooled_accepted", "pooled_errors_accepted", "pooled_n",
                                                                "pooled_error_rate_accepted", "pooled_coverage")}
                                                      for y in CLASSES},
                 "main_same_seeds_as_new_deployments_pooled": ca["counterpart"]["pooled_same_seeds_as_new_deployments"],
                 "paired": {name: ca["paired_new_minus_counterpart"][name] for name, _, _ in QUANTITIES}}
    out["training"] = training
    return out


# ------------------------------------------------------------------------------------- driver helpers
def check_plan() -> str:
    got = S17.sha256_file(ROOT / PLAN_REL)
    if got != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {got} differs from the embedded {PLAN_SHA256}")
    return got


def frozen_ok(label: str) -> dict:
    fz = S17.frozen_state()
    if not all(v["match"] for v in fz.values()):
        raise SystemExit(f"{label}: a frozen file differs from the D21 hash: " + ", ".join(k for k, v in fz.items() if not v["match"]))
    return fz


def _rows(path: Path, seeds) -> tuple:
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = {int(r["seed"]): r for r in blob["per_seed"]}
    if sorted(rows) != list(seeds):
        raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {path.name} differ from the plan {list(seeds)}")
    return blob, rows


def _merged(path: Path, seeds) -> dict:
    if not path.exists():
        raise SystemExit(f"REFUSED: merged training file {path} is missing (it exists only after 20 seeds and --verify)")
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("complete") is not True or list(m.get("seeds", [])) != list(seeds):
        raise SystemExit(f"REFUSED: {path.name} is not a complete merge of seeds {seeds[0]}..{seeds[-1]}")
    return m


def plan_constant_check(main: str, s34_summary: dict) -> dict:
    """The S34 values the plan quotes (sections 0 and 3) equal the stored file within half a unit of the last digit."""
    c = s34_summary["levels"][PRIMARY]["by_budget"][str(R_BUDGET)]
    got = {"n_deployed": c["n_deployed"], "cov_all": c["test_cov_all_seeds_undeployed_as_0"]["mean"],
           "cov_deployed": c["test_cov_deployed_seeds"]["mean"],
           "err1_all": c["half_threshold_fs_d54"]["all_seeds"]["pooled"]["class"]["1"]["pooled_error_rate_accepted"]}
    exp = PLAN_S34_B256[main]
    res = {}
    for k, v in exp.items():
        if k == "n_deployed":
            ok = got[k] == v
        else:
            val, nd = v
            ok = got[k] is not None and abs(got[k] - val) <= 0.5 * 10 ** (-nd) + 1e-12
        res[k] = {"plan": v if k == "n_deployed" else v[0], "stored": got[k], "match": bool(ok)}
    res["n_seeds_alpha_zero_class"] = {"plan": 0, "stored": c["n_seeds_alpha_zero_class"],
                                       "match": bool(c["n_seeds_alpha_zero_class"] == 0)}
    return res


def load_regress_record(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"REFUSED: regression record {path} is missing (run run_s39_chain.py --regress first)")
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec.get("status") != "ok" or rec.get("mode") != "regress":
        raise SystemExit(f"REFUSED: regression record {path} has status {rec.get('status')!r}")
    for k in ("1", "2", "3", "s34_1"):
        if not rec.get("regressions", {}).get(k, {}).get("pass"):
            raise SystemExit(f"REFUSED: regression ({k}) did not pass in {path}")
    cur = {}
    for key, h in rec.get("module_sha256_before", {}).items():
        folder, name = key.split("/", 1)
        p = (HERE if folder == "20_analysis" else HERE.parent / "10_experiments") / name
        cur[key] = S17.sha256_file(p)
    if cur != rec.get("module_sha256_before"):
        raise SystemExit(f"REFUSED: a module differs from the one the regression record {path.name} was made with")
    if cur.get(f"20_analysis/{Path(__file__).name}") != S17.sha256_file(Path(__file__)):
        raise SystemExit("REFUSED: the regression record does not cover this script")
    return rec


def build_parser():
    ap = argparse.ArgumentParser(description="S39: class-weighted retraining against the main models (plan v18b)")
    ap.add_argument("--tag", required=True, help="new tag registered by run_s39_chain.py (q12_tsw, sb_tsw, mg_tsw)")
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/), stored S8, S27, S34 and merged files")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (1 or 2)")
    ap.add_argument("--min-free-gb", type=float, default=1.0)
    ap.add_argument("--regress-record", required=True, help="record of run_s39_chain.py --regress (status ok)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    if tag not in NEW_TAGS or tag not in TAG_SEEDS:
        raise SystemExit(f"REFUSED: tag {tag!r} is not a registered new tag (registered: {sorted(TAG_SEEDS)}; run through "
                         f"run_s39_chain.py)")
    if not 1 <= a.workers <= 2:
        raise SystemExit("REFUSED: 1 or 2 worker processes")
    main_tag = NEW_TAGS[tag]["main"]
    out_path = od / f"cc_s39_class_weight_{tag}.json"
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    plan_sha = check_plan()
    fz0 = frozen_ok("REFUSED")
    script_sha = S17.sha256_file(Path(__file__))
    reg_path = Path(a.regress_record)
    reg_rec = load_regress_record(reg_path)
    seeds = list(TAG_SEEDS[tag])
    if seeds != SEEDS:
        raise SystemExit(f"REFUSED: seeds {seeds} differ from the plan 0..19")
    dumps = S17.seed_files(rd / "instances", tag)
    mdumps = S17.seed_files(rd / "instances", main_tag)
    if sorted(dumps) != seeds or sorted(mdumps) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} / main {sorted(mdumps)} differ from the plan")
    merged_new = _merged(rd / f"cc_{tag}.json", seeds)
    for s in seeds:
        rec_sha = (merged_new.get("sha256") or {}).get(str(s), {}).get("dump")
        if rec_sha is not None and rec_sha != S17.sha256_file(dumps[s]):
            raise SystemExit(f"REFUSED: dump of seed {s} differs from the SHA-256 recorded at the merge")
    merged_main = _merged(rd / f"cc_{main_tag}.json", seeds)
    paths = {"s8_new": rd / f"cc_s8_fs_levels_{tag}.json", "s8_main": rd / f"cc_s8_fs_levels_{main_tag}.json",
             "s34_main": rd / f"cc_s34_prior_threshold_{main_tag}.json",
             "merged_new": rd / f"cc_{tag}.json", "merged_main": rd / f"cc_{main_tag}.json"}
    _b8n, s8n = _rows(paths["s8_new"], seeds)
    _b8m, s8m = _rows(paths["s8_main"], seeds)
    b34, s34m = _rows(paths["s34_main"], seeds)
    s27m = None
    if main_tag in S27_MAIN_TAGS:
        paths["s27_main"] = rd / f"cc_s27_classwise_certificate_{main_tag}.json"
        _b27, s27m = _rows(paths["s27_main"], seeds)
    const = plan_constant_check(main_tag, b34["summary"])
    if not all(v["match"] for v in const.values()):
        raise SystemExit(f"REFUSED: the stored S34 values differ from the values the plan quotes: {const}")
    vqc_main = {int(r["seed"]): r["vqc"] for r in merged_main["runs"]}
    vqc_new = {int(r["seed"]): r["vqc"] for r in merged_new["runs"]}
    mem0 = S21.free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")

    def log(msg):
        print(msg, flush=True)

    t0 = time.time()
    t_start = _dt.datetime.now().isoformat(timespec="seconds")
    log(f"S39 [{tag} vs {main_tag}] seeds 0..19 | workers={a.workers} | free memory {mem0} GB | plan SHA-256 matches | "
        f"regression record {reg_path.name} ok | start {t_start}")
    tasks = [{"h": KEY, "tag": tag, "seed": s, "dump": str(dumps[s]), "main_dump": str(mdumps[s]),
              "stored_s8_new": s8n[s], "stored_s8_main": s8m[s], "stored_s34_main": s34m[s],
              "stored_s27_main": (s27m[s] if s27m is not None else None),
              "main_vqc": vqc_main[s], "new_vqc": vqc_new[s]} for s in seeds]
    res = S17.run_tasks(seed_task, tasks, a.workers, "seeds", log)
    rows = [res[(KEY, s)]["row"] for s in seeds]
    training = {"source": paths["merged_new"].name, "class_weight_by_seed": merged_new.get("class_weight_by_seed"),
                "selected_step_by_seed": merged_new.get("selected_step_by_seed"),
                "selected_step_by_dev_nll_by_seed": merged_new.get("selected_step_by_dev_nll_by_seed"),
                "n_seeds_same_step_both_criteria": merged_new.get("n_seeds_same_step_both_criteria"),
                "torch_threads": merged_new.get("torch_threads"), "steps": merged_new.get("steps"),
                "n_qubits": merged_new.get("n_qubits"), "select": merged_new.get("select")}
    summary = summarise(rows, tag, b34["summary"], training)
    # stored-summary cross-checks (trap 15)
    ca = summary["blocks"]["a"][PRIMARY][str(R_BUDGET)]["counterpart"]["pooled_all_seeds"]["class"]
    hs = summary["R3"]["main_all_seeds_pooled_stored_s34"]
    for y in CLASSES:
        if (ca[str(y)]["pooled_accepted"], ca[str(y)]["pooled_errors_accepted"]) != (hs[str(y)]["pooled_accepted"],
                                                                                     hs[str(y)]["pooled_errors_accepted"]):
            raise SystemExit(f"CHECK FAILED: pooled main class {y} counts differ from the stored S34 summary")
    r2 = summary["R2"]
    rc, rs = r2["s34_counterpart_recomputed_from_per_seed"], r2["s34_stored"]
    if rc["n_deployed"] != rs["n_deployed"] or abs(rc["test_cov_all_seeds_undeployed_as_0"]
                                                   - rs["test_cov_all_seeds_undeployed_as_0"]["mean"]) > TOL:
        raise SystemExit("CHECK FAILED: S34 counterpart values from per_seed differ from the stored S34 summary")
    s8sum = _b8m["summary"]["procedures"]
    for name in LEVEL_ORDER:
        for B in BUDGETS:
            cp = summary["blocks"]["a"][name][str(B)]["counterpart"]
            st = s8sum[name]["by_budget"][str(B)]
            if cp["n_deployed"] != st["deployed_seeds"]:
                raise SystemExit(f"CHECK FAILED: main {name} B={B} deployed seeds differ from the stored S8 summary")
            m_ = cp["test_cov_deployed_seeds"]["mean"]
            if (m_ is None) != (st["mean_test_cov"] is None) or (m_ is not None and abs(m_ - st["mean_test_cov"]) > TOL):
                raise SystemExit(f"CHECK FAILED: main {name} B={B} mean test coverage differs from the stored S8 summary")
            n_above = summary["blocks"]["a"][name][str(B)]["counterpart"]["pooled_all_seeds"]["n_test_risk_above_alpha"]
            if n_above != st["test_risk_above_alpha"]:
                raise SystemExit(f"CHECK FAILED: main {name} B={B} test-risk-above-alpha count differs from the stored S8")
    fz1 = frozen_ok("ABORT (no output written)")
    if S17.sha256_file(Path(__file__)) != script_sha or S17.sha256_file(ROOT / PLAN_REL) != PLAN_SHA256:
        raise SystemExit("ABORT (no output written): the script or the plan changed during the run")
    regression = {
        "plan_regressions_main_tags": {"record": str(reg_path), "record_sha256": S17.sha256_file(reg_path),
                                       "status": reg_rec["status"], "started": reg_rec.get("started"),
                                       "results": {k: {kk: vv for kk, vv in v.items() if kk not in ("per_seed",)}
                                                   for k, v in reg_rec["regressions"].items()}},
        "s34_1_half_threshold_decisions_equal_A1": {"compared": "acceptance, error, cost arrays of config_decisions_tau(1/2) "
                                                                "vs A1.config_decisions, calibration split, new and main "
                                                                "model, every seed", "n_seeds": len(rows), "pass": True},
        "a_overall_path_equals_stored_S8_new_tag": {"levels": list(LEVEL_ORDER), "compared": "n_certified, chain_prefix_len, "
                                                    "nine keys at five budgets (exact)", "pass": True},
        "a_redraw_equals_stored_S8": {"compared": "test_cov, test_risk, test_cost of every stored deployment of the new and "
                                                  "main tag at the four levels, exact; class counts equal the S34-path "
                                                  "deployment", "pass": True},
        "a_main_fs_d54_class_counts_equal_stored_S34": {"pass": True},
        "a_main_summary_equals_stored_S8_summary": {"compared": "deployed seeds, mean test coverage (1e-12), test risk above "
                                                                "alpha at four levels and five budgets", "pass": True},
        "b_main_path_equals_stored_S27": ({"applies": True, "pass": True,
                                           "max_abs_diff": max(r["b_main"]["stored_s27_max_abs_diff"] for r in rows)}
                                          if s27m is not None else
                                          {"applies": False, "reason": "no stored S27 file for this main tag"}),
        "d_equals_stored_merged": {"compared": "test accuracy and balanced accuracy of both models vs the merged training "
                                               "JSON, exact", "pass": True},
        "r3_main_all_seeds_pooled_equals_stored_S34": {"pass": True},
        "r2_s34_counterpart_equals_stored_S34_summary": {"pass": True},
        "plan_constants_equal_stored_S34": {**const, "pass": True},
        "frozen_files_sha256": {"before": fz0, "after": fz1, "all_equal_D21_before_and_after": True}}
    mh = S17.module_hashes()
    mh["sha256"][Path(__file__).name] = script_sha
    audit_sha = S17.sha256_file(ROOT / AUDIT_REL) if (ROOT / AUDIT_REL).exists() else None
    config = {"tag": tag, "main_tag": main_tag, "task": NEW_TAGS[tag]["task"], "dataset": DATASET.get(tag), "plan": PLAN,
              "audit": AUDIT_REL, "seeds": seeds, "delta": A1.DELTA_FWER, "alpha_scale": A1.ALPHA_SCALE, "budgets": BUDGETS,
              "tau": HALF, "levels": {k: {"kind": S34.LEVELS[k][0], "divisor": S34.LEVELS[k][1], "level": S34.level_of(k),
                                          "role": S34.LEVELS[k][2]} for k in LEVEL_ORDER},
              "blocks": {b: {"target": TARGET_TEXT[b], "counterpart": COUNTERPART_TEXT[b]} for b in BLOCKS},
              "definition": {
                  "pairs_class_quantities": "R3: both models deployed and the class has >= 1 accepted test input in both; "
                                            "dropped seeds by reason (no_deployment, no_accepted_input); the same pair rule "
                                            "for the error rate and the coverage of a class",
                  "wording": "95% t interval of the paired difference: below 0 -> below, above 0 -> above, contains 0 -> "
                             "contains_0; n < 10 -> n_below_10 (no direction); sd 0 or n < 2 -> no_interval",
                  "coverage_conventions": "mean over all seeds with undeployed coverage 0, and mean over the deployed seeds",
                  "class_coverage": "accepted inputs of the class / test inputs of the class",
                  "d_prediction": "argmax of the exact probabilities (as the training runners record test accuracy); the "
                                  "count of inputs with p_1 exactly 1/2 is recorded per split",
                  "above_target": "a, a_common: overall test risk defined and above the block's overall target; b, c: some "
                                  "class risk defined and above its alpha_y"},
              "streams": {"cal": "fresh default_rng(1000 + seed) per policy", "test": "fresh default_rng(2000 + seed) per "
                                                                                       "deployed configuration"}}
    out = {"config": config,
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}", "script_sha256": script_sha,
                          "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
                          "command_line": [Path(sys.executable).name] + (list(argv) if argv is not None else sys.argv[1:]),
                          "process_argv": [Path(sys.executable).name] + list(sys.argv),
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "thread_env": S34.thread_env(), "workers": a.workers,
                          "free_memory_gb_at_start": mem0, "plan_sha256": plan_sha, "plan_sha256_embedded": PLAN_SHA256,
                          "audit_sha256": audit_sha, "audit_sha256_embedded": AUDIT_SHA256,
                          "audit_sha256_matches_embedded": bool(audit_sha == AUDIT_SHA256), "modules": mh,
                          "stored_file_sha256": {p_.name: S17.sha256_file(p_) for p_ in paths.values()},
                          "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                          "main_dumps_sha256": {mdumps[s].name: S17.sha256_file(mdumps[s]) for s in seeds},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": regression, "summary": summary, "per_seed": rows}
    out = S34.clean(out)
    S21.write_exclusive(out_path, out)
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
