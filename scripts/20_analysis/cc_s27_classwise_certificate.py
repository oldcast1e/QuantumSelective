# -*- coding: utf-8 -*-
"""S27 - class-wise certification of the selective risk by an intersection-union test.

Plan:  docs/03_protocols/06_audit_response_plan_v14c.md section 3 (final, SHA-256 checked at every run)
Audit: docs/05_review/26_fable_audit_plan_v14c.md sections 1 and 3 (traps 10 to 14)

Definition. For a configuration c, the class-wise selective risk is R_y(c) = Pr(Yhat != Y | A = 1, Y = y), y in {0, 1}, with the
target alpha_y = 0.8 x (error rate of the argmax prediction `p_exact_dev` over the dev inputs whose true label is y). On the
calibration split the number of accepted inputs of class y and the number of their errors give the binomial p-value
P_{c,y} = F_Bin(k_y; m_y, alpha_y) (`A1.binom_pvalues`); the p-value of the configuration is max(P_{c,0}, P_{c,1}), the
intersection-union test of the two hypotheses (no correction for the number of classes). A configuration with no accepted input
of some class is not certified (its p-value is NaN, which never rejects and ends the chain); a seed with alpha_y = 0 for a class
has no certified configuration (counted, not an error). Procedure: the 360-configuration joint grid, lambda-descending fixed
sequence at delta/54 per chain; deployment is `A1.select_and_deploy` unchanged (calibration coverage over all inputs, budget on
the calibration mean shots; its `alpha` argument only fills `held`). Class-wise test risk = share of wrong predictions among
the accepted test inputs of true class y (`cc_s14_classwise.classwise`).

Applicability (fixed before the run): the task's main tag has mean `runs[].train_info.selected_dev_bacc` >= 0.70 in
results/cc_<main tag>.json; a confirmation tag follows its task. Tags that do not meet the criterion are refused (no statistic).

Regression (stops without output): (a) the same code path with the overall accepted count, error count and overall target alpha
(one "class") equals the stored S8 `fs_d54` deployment (by_budget, n_certified, chain_prefix_len, level, alpha, n_cal); (b) on
every configuration the two class counts sum to the overall accepted and error counts; (c) the recomputed test decisions of
every deployed configuration have the overall coverage, risk and cost of `A1.select_and_deploy`, exactly.

Usage:  python scripts/20_analysis/cc_s27_classwise_certificate.py --tag sb_ts [--workers 4] [--checks-only | --criterion-only]
Tag registration lives in TAG_SEEDS, DATASET and TASK_MAIN_TAG so that a thin runner can add a tag before main(). Outputs are
never overwritten. CPU only, one BLAS thread per process.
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
import cc_s14_classwise as S14  # noqa: E402  (test_decisions, classwise)
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, run_tasks, summ, sha256_file, TOL)
import cc_s20_cal_selected_comparator as S20  # noqa: E402  (CLASS_NAME)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (compare_by_budget, interval_side, write_exclusive)
from cc_s6_early_deferral import describe  # noqa: E402  (frozen)

PLAN = "docs/03_protocols/06_audit_response_plan_v14c.md section 3 (S27)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v14c.md"
PLAN_SHA256 = "56aaf207794b11a4ca6eb741ac50b5af1897f051fe9080a2eb397831c055de4b"
AUDIT_REL = "docs/05_review/26_fable_audit_plan_v14c.md"

# ---- tag registration (a thin runner may add entries; nothing else needs to change) -----------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb"}
TASK_MAIN_TAG = {"q12_ts": "q12_ts", "q12_ts_cf": "q12_ts", "sb_ts": "sb_ts", "sb_ts_cf": "sb_ts"}
MAIN_TAGS = ("q12_ts", "sb_ts")

# ---- fixed definitions ----------------------------------------------------------------------------------------------
TOL = S17.TOL
KEY = "-"
DEV_BACC_MIN = 0.70
CLASSES = (0, 1)
BUDGETS_REPORTED = (256, 1024)
RULE_BUDGET = 256
N_CHAINS = A1.N_CHAINS
JOINT_DIVISOR = 3 * N_CHAINS                           # 54
LEVEL = A1.DELTA_FWER / JOINT_DIVISOR
assert JOINT_DIVISOR == 54
READING = {"all_deployed": "every seed of the tag deploys at B = 256: 'is certified' may be written without a count",
           "partial": "some but not all seeds deploy at B = 256: 'class-wise targets are certified in k of n seeds, with a "
                      "coverage of x at B = 256' (n개 시드 가운데 k개에서 인증되며 B = 256의 커버리지는 x)",
           "none_deployed": "no seed deploys at B = 256: the tag is left out of the body sentence"}


# ------------------------------------------------------------------------------------- criterion
def dev_bacc_criterion(tag: str, rd: Path) -> dict:
    """Mean `selected_dev_bacc` over the 20 seeds of the task's main tag (stored classifier results, no analysis value)."""
    main = TASK_MAIN_TAG[tag]
    path = rd / f"cc_{main}.json"
    if not path.exists():
        raise SystemExit(f"REFUSED: {path} is missing (needed for the dev balanced accuracy criterion)")
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    if sorted(int(r["seed"]) for r in runs) != TAG_SEEDS[main]:
        raise SystemExit(f"REFUSED: seeds of {path.name} runs differ from the plan {TAG_SEEDS[main]}")
    vals = [float(r["train_info"]["selected_dev_bacc"]) for r in runs]
    mean = float(np.mean(vals))
    return {"main_tag": main, "file": path.name, "n_runs": len(vals), "mean_selected_dev_bacc": mean,
            "threshold": DEV_BACC_MIN, "meets": bool(mean >= DEV_BACC_MIN)}


# ------------------------------------------------------------------------------------- the definition
def dev_class_targets(pdev, ydev, scale: float = A1.ALPHA_SCALE) -> list:
    """alpha_y = scale x error rate of the argmax prediction over the dev inputs of true class y (None if none)."""
    pdev, ydev = np.asarray(pdev), np.asarray(ydev).astype(int)
    pred = pdev.argmax(1)
    out = []
    for y in CLASSES:
        sel = ydev == y
        out.append(float(scale * (pred[sel] != y).mean()) if sel.any() else None)
    return out


def class_certify(m_y, k_y, alphas, level, order):
    """Intersection-union certification. m_y, k_y: [K, C, H] accepted / error counts per class (K = 1 is the overall test);
    alphas: K targets. Returns (cert [C, H], p [C, H]).

    p = max over the K classes of F_Bin(k; m, alpha_y) (`A1.binom_pvalues`, 1 when m = 0). A configuration with m = 0 for some
    class gets p = NaN (never rejected, ends its chain); a zero target makes every p NaN (no certified configuration).
    """
    m_y, k_y = np.asarray(m_y), np.asarray(k_y)
    K = m_y.shape[0]
    use = [0.0 if a is None else a for a in alphas]                 # a missing target is handled below (all p NaN)
    P = np.stack([A1.binom_pvalues(k_y[i], m_y[i], use[i]) for i in range(K)])
    p = P.max(axis=0)
    p = np.where((m_y == 0).any(axis=0), np.nan, p)
    if any(a is None or a == 0 for a in alphas):
        p = np.full(p.shape, np.nan)
    return A1.fixed_sequence_reject(p, order, level), p


# ------------------------------------------------------------------------------------- per seed
def class_seed_task(t: dict) -> dict:
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    yc = np.asarray(d["y_cal"]).astype(int)
    n_cal = len(yc)
    pt, yt = np.asarray(d["p_exact_test"]), np.asarray(d["y_test"]).astype(int)
    alpha_all = A1.alpha_from_dev(d)
    alpha_y = dev_class_targets(d["p_exact_dev"], d["y_dev"])
    st8 = t["stored_s8"]
    s8 = st8["procedures"]["fs_d54"]
    for name, a_, b_ in (("alpha", alpha_all, st8["alpha"]), ("n_cal", n_cal, st8["n_cal"])):
        if abs(float(a_) - float(b_)) > TOL:
            raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): {name} {a_} vs stored S8 {b_}")
    acc, err, cost = A1.config_decisions(np.asarray(d["p_exact_cal"]), yc, A1.SEED_CAL, seed)   # counted before the del
    m_tot, k_tot = acc.sum(-1), err.sum(-1)
    m_y = np.stack([acc[..., yc == y].sum(-1) for y in CLASSES])
    k_y = np.stack([err[..., yc == y].sum(-1) for y in CLASSES])
    del acc, err
    if not (np.array_equal(m_y.sum(0), m_tot) and np.array_equal(k_y.sum(0), k_tot)):
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): class counts do not sum to the overall counts")
    order = A1.primary_order(A1.LAMBDA_GRID)
    # (a) the same code path with one "class" (the overall counts and the overall target) equals the stored S8 fs_d54
    cert_all, _ = class_certify(m_tot[None], k_tot[None], [alpha_all], LEVEL, order)
    certified_all, by_all = A1.select_and_deploy(cert_all, m_tot, n_cal, cost, pt, yt, seed, alpha_all)
    diffs, mx = S21.compare_by_budget(json.loads(json.dumps(by_all, default=float)), s8["by_budget"])
    bad = list(diffs)
    if len(certified_all) != s8["n_certified"]:
        bad.append(f"n_certified {len(certified_all)} vs stored {s8['n_certified']}")
    if {A1.CHAIN_LABELS[c]: int(cert_all[c].sum()) for c in range(N_CHAINS)} != s8["chain_prefix_len"]:
        bad.append("chain_prefix_len differs from the stored one")
    if abs(float(s8["level"]) - LEVEL) > TOL:
        bad.append(f"level {LEVEL} vs stored {s8['level']}")
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): the overall-target path differs from the stored "
                         f"S8 fs_d54: " + " | ".join(bad[:5]))
    # the class-wise certificate
    zero_target = any(a is None or a == 0 for a in alpha_y)
    cert_c, _ = class_certify(m_y, k_y, alpha_y, LEVEL, order)
    certified_c, by_c = A1.select_and_deploy(cert_c, m_tot, n_cal, cost, pt, yt, seed, alpha_all)
    row = {"seed": seed, "alpha_overall": alpha_all, "alpha_class": {str(y): alpha_y[i] for i, y in enumerate(CLASSES)},
           "alpha_zero_class": bool(zero_target), "n_cal": n_cal,
           "n_cal_class": {str(y): int((yc == y).sum()) for y in CLASSES}, "n_test": int(len(yt)),
           "n_test_class": {str(y): int((yt == y).sum()) for y in CLASSES},
           "n_certified_class": len(certified_c), "n_certified_overall": len(certified_all),
           "chain_prefix_len_class": {A1.CHAIN_LABELS[c]: int(cert_c[c].sum()) for c in range(N_CHAINS)},
           "checks": {"overall_path_equals_stored_S8_max_abs_diff": mx, "class_counts_sum_to_totals": True},
           "by_budget": {}}
    n_dec = 0
    for B in BUDGETS_REPORTED:
        st = by_c.get(str(B))
        ov = s8["by_budget"].get(str(B))
        if st is None:
            row["by_budget"][str(B)] = {"deployed": False, "overall_cert": ov}
            continue
        acc_t, pred_t, cost_t = S14.test_decisions(pt, st["policy"], st["lambda"], st["dshot"], seed)
        cov, risk = S14.overall(acc_t, pred_t, yt)
        for key, ours in (("test_cov", cov), ("test_risk", risk), ("test_cost", cost_t)):           # (c)
            if ours != st[key]:
                raise SystemExit(f"REGRESSION FAILED seed {seed} B={B} (no output written): recomputed {key} {ours} vs "
                                 f"A1.select_and_deploy {st[key]}")
        n_dec += 1
        cw = S14.classwise(acc_t, pred_t, yt)
        cls = {}
        for i, y in enumerate(CLASSES):
            c = dict(cw[str(y)])
            tgt = alpha_y[i]
            c["target"] = tgt
            c["exceeds_target"] = (None if c["error_rate_accepted"] is None or tgt is None
                                   else bool(c["error_rate_accepted"] > tgt))
            cls[str(y)] = c
        row["by_budget"][str(B)] = {"deployed": True, "policy": st["policy"], "lambda": st["lambda"], "dshot": st["dshot"],
                                    "cal_cov": st["cal_cov"], "cal_cost": st["cal_cost"], "test_cov": st["test_cov"],
                                    "test_risk": st["test_risk"], "test_cost": st["test_cost"],
                                    "test_risk_held_overall_target": st["held"], "class": cls, "overall_cert": ov}
    row["checks"]["test_decisions_equal_select_and_deploy_cells"] = n_dec
    return row


# ------------------------------------------------------------------------------------- statistics
def _cov_of(rec):
    return 0.0 if rec is None else float(rec["test_cov"])


def _mean(v):
    return float(np.mean(v)) if len(v) else None


def summarise_cell(rows: list, B: int) -> dict:
    n = len(rows)
    recs = [r["by_budget"][str(B)] for r in rows]
    dep = [x for x in recs if x["deployed"]]
    ov = [x["overall_cert"] for x in recs]
    cov_class = [x["test_cov"] if x["deployed"] else 0.0 for x in recs]
    a = [c - _cov_of(o) for c, o in zip(cov_class, ov)]
    summ = S17.summ(a)
    side = S21.interval_side(summ["ci95_t"])
    both = [(x, o) for x, o in zip(recs, ov) if x["deployed"] and o is not None]
    a_both = [x["test_cov"] - o["test_cov"] for x, o in both]
    sh = [x["test_cost"] - o["test_cost"] for x, o in both]
    out = {"budget": B, "n_seeds": n,
           "n_seeds_with_certified_class_configuration": int(sum(r["n_certified_class"] > 0 for r in rows)),
           "n_seeds_with_certified_overall_configuration": int(sum(r["n_certified_overall"] > 0 for r in rows)),
           "n_seeds_alpha_zero_class": int(sum(r["alpha_zero_class"] for r in rows)),
           "seeds_alpha_zero_class": [r["seed"] for r in rows if r["alpha_zero_class"]],
           "n_deployed_class": len(dep), "seeds_undeployed_class": [r["seed"] for r, x in zip(rows, recs) if not x["deployed"]],
           "n_deployed_overall_cert": int(sum(o is not None for o in ov)),
           "mean_test_cov_all_seeds_undeployed_as_0": float(np.mean(cov_class)),
           "mean_test_cov_deployed": _mean([x["test_cov"] for x in dep]),
           "mean_test_cov_overall_cert_all_seeds_undeployed_as_0": float(np.mean([_cov_of(o) for o in ov])),
           "mean_test_cov_overall_cert_deployed": _mean([o["test_cov"] for o in ov if o is not None]),
           "test_cov_difference_class_minus_overall_cert": {
               **summ, **(describe(np.asarray(a, float)) if a else {}), "n_positive": int(sum(x > 0 for x in a)),
               "n_negative": int(sum(x < 0 for x in a)), "n_zero": int(sum(x == 0 for x in a)), "interval_side": side,
               "interval_class": S20.CLASS_NAME[side] if side else None, "denominator": "all seeds, undeployed coverage 0"},
           "test_cov_difference_deployed_by_both": {**S17.summ(a_both), "n_both_deployed": len(both)},
           "test_shots_difference_deployed_by_both": {**S17.summ(sh), "n_both_deployed": len(both)},
           "mean_test_shots_class_deployed": _mean([x["test_cost"] for x in dep]),
           "policy_counts": {}, "class": {}}
    for x in recs:
        k = "none" if not x["deployed"] else x["policy"]
        out["policy_counts"][k] = out["policy_counts"].get(k, 0) + 1
    risks = [x["test_risk"] for x in dep if x["test_risk"] is not None]
    out["overall_test_risk_mean_deployed"] = _mean(risks)
    out["n_overall_test_risk_above_overall_target"] = int(sum(not x["test_risk_held_overall_target"] for x in dep))
    for y in CLASSES:
        ys = str(y)
        cls = [x["class"][ys] for x in dep]
        defined = [c for c in cls if c["n_accepted"] > 0]
        errs = [c["error_rate_accepted"] for c in defined]
        out["class"][ys] = {
            "coverage_mean_deployed": _mean([c["coverage"] for c in cls if c["coverage"] is not None]),
            "n_deployed_seeds_class_has_accepted_input": len(defined),
            "error_rate_accepted_mean": _mean(errs),
            "target_mean_same_seeds": _mean([c["target"] for c in defined]),
            "target_mean_all_seeds": _mean([r["alpha_class"][ys] for r in rows if r["alpha_class"][ys] is not None]),
            "n_exceed_target": int(sum(bool(c["exceeds_target"]) for c in defined)),
            "pooled_accepted": int(sum(c["n_accepted"] for c in cls)),
            "pooled_errors_accepted": int(sum(c["n_errors_accepted"] for c in cls)),
            "n_deployed_seeds_class_has_no_accepted_input": int(len(cls) - len(defined))}
    return out


def reading_branch(cell: dict) -> str:
    if cell["n_deployed_class"] == 0:
        return "none_deployed"
    return "all_deployed" if cell["n_deployed_class"] == cell["n_seeds"] else "partial"


def summarise(rows: list) -> dict:
    cells = {str(B): summarise_cell(rows, B) for B in BUDGETS_REPORTED}
    c = cells[str(RULE_BUDGET)]
    br = reading_branch(c)
    return {"n_seeds": len(rows), "level_per_chain": LEVEL, "by_budget": cells,
            "reading_rule": {"budget": RULE_BUDGET, "branch": br, "text": READING[br], "n_seeds": c["n_seeds"],
                             "n_deployed": c["n_deployed_class"],
                             "mean_test_cov_all_seeds_undeployed_as_0": c["mean_test_cov_all_seeds_undeployed_as_0"],
                             "mean_test_cov_deployed": c["mean_test_cov_deployed"],
                             "denominator_of_coverage_mean": "all n seeds, a seed without a deployed configuration counts 0"}}


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S27: class-wise certification by an intersection-union test")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/), stored S8, cc_<main tag>.json")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (1 BLAS thread each)")
    ap.add_argument("--min-free-gb", type=float, default=3.0, help="refuse to start with less free memory than this")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--checks-only", action="store_true", help="regression checks only; no output")
    g.add_argument("--criterion-only", action="store_true",
                   help="print the dev balanced accuracy criterion of the tag's task and stop (no analysis value)")
    return ap


def free_memory_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().available / 2 ** 30, 2)
    except Exception:
        return None


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    plan_sha = S17.sha256_file(ROOT / PLAN_REL)
    if plan_sha != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {plan_sha} differs from the recorded {PLAN_SHA256}")
    crit = dev_bacc_criterion(tag, rd)
    print(f"S27 [{tag}] criterion: mean selected_dev_bacc of {crit['main_tag']} = {crit['mean_selected_dev_bacc']:.6f} "
          f"(threshold {DEV_BACC_MIN}, {crit['n_runs']} runs, {crit['file']}) -> "
          f"{'applies' if crit['meets'] else 'does not apply'}", flush=True)
    if a.criterion_only:
        return {"criterion": crit}
    if not crit["meets"]:
        raise SystemExit(f"REFUSED: the dev balanced accuracy criterion (>= {DEV_BACC_MIN}) is not met for {tag}; class-wise "
                         f"targets are not applied to this task")
    out_path = od / f"cc_s27_classwise_certificate_{tag}.json"
    if out_path.exists() and not a.checks_only:
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    seeds = list(TAG_SEEDS[tag])
    dumps = S17.seed_files(rd / "instances", tag)
    if sorted(dumps) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {seeds}")
    s8_path = rd / f"cc_s8_fs_levels_{tag}.json"
    if not s8_path.exists():
        raise SystemExit(f"REFUSED: stored input {s8_path} is missing")
    s8_rows = {int(r["seed"]): r for r in json.loads(s8_path.read_text(encoding="utf-8"))["per_seed"]}
    if sorted(s8_rows) != seeds:
        raise SystemExit(f"REFUSED: stored seeds {sorted(s8_rows)} in {s8_path.name} differ from the plan {seeds}")
    mem0 = free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")

    def log(msg):
        print(msg, flush=True)

    t0 = time.time()
    t_start = _dt.datetime.now().isoformat(timespec="seconds")
    log(f"S27 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads/process="
        f"{os.environ.get('OMP_NUM_THREADS')} | free memory {mem0} GB | plan SHA-256 matches | "
        f"{'CHECKS ONLY' if a.checks_only else 'full run'} | start {t_start}")
    tasks = [{"tag": tag, "h": KEY, "seed": s, "dump": str(dumps[s]),
              "stored_s8": {k: s8_rows[s][k] for k in ("alpha", "n_cal", "procedures")}} for s in seeds]
    ph = S17.run_tasks(class_seed_task, tasks, a.workers, "seeds", log)
    rows = [ph[(KEY, s)] for s in seeds]
    regression = {
        "overall_target_path_equals_stored_S8_fs_d54": {
            "compared": "the class-wise code path with one class (overall accepted count, overall error count, overall target) "
                        "-> certification and A1.select_and_deploy vs cc_s8_fs_levels_<tag>.json per_seed[].procedures.fs_d54 "
                        "(by_budget every key, n_certified, chain_prefix_len, level, alpha, n_cal)",
            "n_seeds": len(rows), "max_abs_diff_numeric_fields": max(r["checks"]["overall_path_equals_stored_S8_max_abs_diff"]
                                                                       for r in rows), "tolerance": TOL, "pass": True},
        "class_counts_sum_to_overall_counts": {"compared": "accepted and error counts of the two classes vs the overall counts "
                                                           "on all 360 configurations of every seed",
                                               "n_seed_configurations": len(rows) * N_CHAINS * A1.N_LAM, "pass": True},
        "test_decisions_equal_select_and_deploy": {"compared": "overall test_cov, test_risk, test_cost of the recomputed test "
                                                               "decisions vs A1.select_and_deploy, exact",
                                                   "n_cells": int(sum(r["checks"]["test_decisions_equal_select_and_deploy_cells"]
                                                                      for r in rows)), "pass": True}}
    for k, v in regression.items():
        log(f"  PASS {k}: " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk not in ("pass", "compared")))
    if a.checks_only:
        log(f"checks only: all regression checks pass ({time.time() - t0:.1f}s); no output written")
        return {"regression": regression}
    summary = summarise(rows)
    fz1 = S17.frozen_state()
    if not all(v_["match"] for v_ in fz1.values()):
        raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                         + ", ".join(k for k, v_ in fz1.items() if not v_["match"]))
    plan_sha_after = S17.sha256_file(ROOT / PLAN_REL)
    if plan_sha_after != PLAN_SHA256:
        raise SystemExit("ABORT (no output written): the plan file changed during the run")
    regression["frozen_files_sha256"] = {"before": fz0, "after": fz1, "all_equal_D21_before_and_after": True}
    mh = S17.module_hashes()
    mh["sha256"][Path(__file__).name] = S17.sha256_file(Path(__file__))
    out = {"config": {"tag": tag, "dataset": DATASET.get(tag), "plan": PLAN, "audit": AUDIT_REL, "seeds": seeds,
                      "role": ("confirmation seeds: values reported alongside the main tag" if tag.endswith("_cf")
                               else "main tag"),
                      "criterion": crit, "delta": A1.DELTA_FWER, "alpha_scale": A1.ALPHA_SCALE,
                      "definition": {"class_risk": "R_y(c) = Pr(Yhat != Y | A = 1, Y = y), classes by the TRUE label",
                                     "target": "alpha_y = 0.8 x error rate of argmax p_exact_dev over the dev inputs of "
                                               "true class y",
                                     "p_value": "max(P_{c,0}, P_{c,1}), P_{c,y} = A1.binom_pvalues(k_y, m_y, alpha_y); "
                                                "intersection-union test, no correction for the number of classes; NaN when "
                                                "a class has no accepted input (not certified)",
                                     "zero_target": "alpha_y = 0 -> the seed has no certified configuration (counted)",
                                     "procedure": "360-configuration joint grid, lambda-descending fixed sequence, delta/54 "
                                                  "per chain (A1.primary_order, A1.fixed_sequence_reject)",
                                     "deployment": "A1.select_and_deploy unchanged: calibration coverage over all inputs, "
                                                   "budget on the calibration mean shots",
                                     "test_class_risk": "cc_s14_classwise.classwise error_rate_accepted per true class; "
                                                        "exceeding counted over deployed seeds with >= 1 accepted input of "
                                                        "the class",
                                     "undeployed": "test coverage 0, counted",
                                     "overall_cert": "stored S8 per_seed[].procedures.fs_d54 (delta/54 overall-risk "
                                                     "certificate, same seed)"},
                      "budgets_reported": list(BUDGETS_REPORTED), "reading_rule": READING, "workers": a.workers,
                      "streams": {"cal": "fresh default_rng(1000 + seed) per policy (A1.config_decisions)",
                                  "test": "fresh default_rng(2000 + seed) per deployed configuration"}},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "script_sha256": S17.sha256_file(Path(__file__)),
                          "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
                          "command_line": [Path(sys.executable).name] + (list(argv) if argv is not None else sys.argv),
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "free_memory_gb_at_start": mem0, "plan_sha256": plan_sha_after,
                          "plan_sha256_expected": PLAN_SHA256,
                          "audit_sha256": {AUDIT_REL: (S17.sha256_file(ROOT / AUDIT_REL) if (ROOT / AUDIT_REL).exists()
                                                       else None)},
                          "modules": mh,
                          "stored_file_sha256": {s8_path.name: S17.sha256_file(s8_path),
                                                 crit["file"]: S17.sha256_file(rd / crit["file"])},
                          "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": regression, "summary": summary, "per_seed": rows}
    S21.write_exclusive(out_path, out)
    for B in BUDGETS_REPORTED:
        c = summary["by_budget"][str(B)]
        log(f"  B={B:>4} certified {c['n_seeds_with_certified_class_configuration']}/{len(rows)} deployed "
            f"{c['n_deployed_class']}/{len(rows)} cov(all) {c['mean_test_cov_all_seeds_undeployed_as_0']:.4f} "
            f"diff to overall cert {c['test_cov_difference_class_minus_overall_cert']['mean']:+.4f}")
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
