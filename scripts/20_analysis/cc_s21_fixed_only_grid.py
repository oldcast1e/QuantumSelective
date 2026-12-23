# -*- coding: utf-8 -*-
"""S21 - joint grid versus a fixed-only grid without the ladder chains (framework ablation; plan reading rule applies).

Plan:  docs/03_protocols/06_audit_response_plan_v14.md section 2.2 (S21, required change R3)
Audit: docs/05_review/24_fable_audit_plan_v14.md sections 3 and 11 (S21 part)

Definition (plan 2.2 after R3).
  Joint grid        6 policies x 3 delta_shot = 18 chains (20 lambda each, 360 configurations): `cc_a1_fixed_sequence`.
  Fixed-only grid   the first 15 chains (fixed M = 64, 128, 256, 512, 1024), 300 configurations; the three ladder chains (15, 16, 17)
                    are filled with "not certified" in an 18 x 20 array that is handed to `A1.select_and_deploy`.
  Levels            each grid divides the family level by ITS OWN number of chains:
                      main level delta/3   joint: delta/54 per chain   fixed-only: delta/45 per chain
                      nominal level delta  joint: delta/18 per chain   fixed-only: delta/15 per chain
  Certification     `A1.config_decisions` gives the calibration counts (fresh default_rng(1000 + seed) per policy, so the
                    fixed chains are unaffected by dropping the ladder); p-values `A1.binom_pvalues`; lambda-descending
                    order `A1.primary_order`; `A1.fixed_sequence_reject(p[:15], order[:15], level)` for the fixed-only grid.
  Deployment        per budget B in {64, 128, 256, 512, 1024}: among certified configurations with calibration mean shots <= B
                    the one with the largest calibration coverage (`A1.select_and_deploy`; test shots fresh default_rng(2000 + seed)).
  Statistic         a_B = test coverage(joint) - test coverage(fixed-only), same seed, over ALL seeds; a grid with no
                    deployable configuration at B has test coverage 0 (the S13 value (i) convention) and the number of such
                    seeds is reported per (tag, level, B); the difference of test mean shots is computed over the seeds
                    deployed by both grids (n reported). Also reported: the number of seeds whose joint grid deployed the ladder.

Regression (the run stops without output on any difference, tolerance 1e-12): the joint-grid by_budget (every key), n_certified,
chain prefix lengths and alpha equal the stored results/cc_s8_fs_levels_<tag>.json per_seed[].procedures.fs_d54 (delta/54) and
results/cc_a1_fixed_sequence_<tag>.json per_seed[].procedures.primary (delta/18), matched by seed value.
Structural checks (stop without output): (i) at the same family level the certified set of the fixed-only grid contains the
set certified by the fixed chains of the joint grid; (ii) at every seed and budget at which the joint grid deploys a fixed policy,
the fixed-only grid deploys and its calibration coverage is not smaller.

Reading rule (plan 2.2), applied per tag, primary value = main level delta/3 at B = 256: interval above 0 -> "including the ladder
family raises the certified coverage"; contains 0 -> "the certified coverage of the two grids is not distinguishable from zero
difference"; below 0 -> "the grid including the ladder family has lower certified coverage". "Does not lose" only when the lower
end of the interval is above -0.005.

Usage:  python scripts/20_analysis/cc_s21_fixed_only_grid.py --tag q12_ts [--workers 4] [--checks-only]
A third-dataset tag is added by a runner through TAG_SEEDS before main(). Refuses to overwrite its output. CPU only (numpy / scipy),
one BLAS thread per process; the worker pool only splits the independent seeds, the numbers do not depend on it.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import datetime as _dt
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_a1_fixed_sequence as A1                      # noqa: E402
import cc_s17_frontier_gap as S17                      # noqa: E402  (frozen_state, module_hashes, run_tasks, summ, ...)
from cc_s6_early_deferral import describe              # noqa: E402  (frozen)

PLAN = "docs/03_protocols/06_audit_response_plan_v14.md section 2.2 (S21, R3)"
AUDIT = "docs/05_review/24_fable_audit_plan_v14.md sections 3 and 11"
PLAN_FILE = ROOT / "docs" / "03_protocols" / "06_audit_response_plan_v14.md"
PLAN_SHA256_FINAL = "bf9086b340f24971d1a17ad3c22854952034e120c660aeb65af67ca68aa87eaf"   # after the second audit
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
BUDGETS = list(A1.BUDGETS)
N_FIXED_CHAINS = 15                                    # 5 fixed policies x 3 delta_shot; chains 15..17 are the ladder
N_JOINT_CHAINS = A1.N_CHAINS                           # 18
LEVELS = {"delta_over_3": {"label": "delta/3 (main)", "joint_divisor": 54, "fixed_only_divisor": 45,
                           "stored_source": "cc_s8_fs_levels_<tag>.json per_seed[].procedures.fs_d54", "stored_file": "s8",
                           "stored_proc": "fs_d54"},
          "nominal": {"label": "delta (nominal)", "joint_divisor": 18, "fixed_only_divisor": 15,
                      "stored_source": "cc_a1_fixed_sequence_<tag>.json per_seed[].procedures.primary", "stored_file": "a1",
                      "stored_proc": "primary"}}
PRIMARY = ("delta_over_3", 256)
NO_LOSS_MARGIN = -0.005
TOL = S17.TOL
KEY = "-"
CLASS_NAME = {"above": "above zero", "contains_0": "contains zero", "below": "below zero"}
READING = {"above": "including the ladder family raises the certified coverage (사다리 계열을 넣으면 인증 커버리지가 오른다)",
           "contains_0": "the certified coverage of the two grids is not distinguishable from zero difference "
                         "(두 격자의 인증 커버리지 차이는 0과 구별되지 않는다)",
           "below": "the grid including the ladder family has lower certified coverage "
                    "(사다리 계열을 넣은 격자의 인증 커버리지가 낮다)"}


# ------------------------------------------------------------------------------------- the definition
def interval_side(ci):
    if ci is None:
        return None
    if ci[0] > 0:
        return "above"
    if ci[1] < 0:
        return "below"
    return "contains_0"


def grids_for_level(p, order, spec: dict):
    """(cert_joint [18, 20], cert_fixed_only [18, 20], joint level, fixed-only level) of one calibration p array."""
    lvl_j = A1.DELTA_FWER / spec["joint_divisor"]
    lvl_f = A1.DELTA_FWER / spec["fixed_only_divisor"]
    cert_j = A1.fixed_sequence_reject(p, order, lvl_j)
    rej_f = A1.fixed_sequence_reject(p[:N_FIXED_CHAINS], order[:N_FIXED_CHAINS], lvl_f)
    cert_f = np.zeros_like(cert_j)
    cert_f[:N_FIXED_CHAINS] = rej_f
    return cert_j, cert_f, lvl_j, lvl_f


def structural_checks(seed: int, level: str, p, order, cert_j, cert_f, by_j: dict, by_f: dict, lvl_j: float) -> None:
    """Plan R3 structural checks; SystemExit (no output) on a violation."""
    same_family = A1.fixed_sequence_reject(p[:N_FIXED_CHAINS], order[:N_FIXED_CHAINS], lvl_j)
    if not np.array_equal(same_family, cert_j[:N_FIXED_CHAINS]):
        raise SystemExit(f"STRUCTURAL CHECK FAILED seed {seed} {level}: the fixed chains of the joint grid are not "
                         f"independent of the ladder chains")
    if (cert_j[:N_FIXED_CHAINS] & ~cert_f[:N_FIXED_CHAINS]).any():
        raise SystemExit(f"STRUCTURAL CHECK FAILED seed {seed} {level}: the fixed-only certified set does not contain the "
                         f"set the joint grid certifies on its fixed chains")
    if cert_f[N_FIXED_CHAINS:].any():
        raise SystemExit(f"STRUCTURAL CHECK FAILED seed {seed} {level}: a ladder chain is certified in the fixed-only grid")
    for B in BUDGETS:
        j, f = by_j.get(str(B)), by_f.get(str(B))
        if j is not None and j["policy"] != "ladder":
            if f is None or f["cal_cov"] < j["cal_cov"]:
                raise SystemExit(f"STRUCTURAL CHECK FAILED seed {seed} {level} B={B}: the joint grid deploys {j['policy']} "
                                 f"(cal coverage {j['cal_cov']}) but the fixed-only grid has "
                                 f"{'nothing' if f is None else f['cal_cov']}")
        if f is not None and f["policy"] == "ladder":
            raise SystemExit(f"STRUCTURAL CHECK FAILED seed {seed} {level} B={B}: the fixed-only grid deployed the ladder")


# ------------------------------------------------------------------------------------- worker task
def seed_task(t: dict) -> dict:
    """One seed: the joint grid and (unless checks only) the fixed-only grid at both levels, deployed per budget."""
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    yc = np.asarray(d["y_cal"]).astype(int)
    n_cal = len(yc)
    alpha = A1.alpha_from_dev(d)
    acc, err, cost = A1.config_decisions(np.asarray(d["p_exact_cal"]), yc, A1.SEED_CAL, seed)
    m = acc.sum(-1)
    k = err.sum(-1)
    p = A1.binom_pvalues(k, m, alpha)
    del acc, err
    order = A1.primary_order(A1.LAMBDA_GRID)                # lambda descending; depends on the lambda values only
    pt, yt = np.asarray(d["p_exact_test"]), d["y_test"]
    row = {"seed": seed, "alpha": alpha, "n_cal": n_cal, "levels": {}}
    for lv, spec in LEVELS.items():
        cert_j, cert_f, lvl_j, lvl_f = grids_for_level(p, order, spec)
        certified_j, by_j = A1.select_and_deploy(cert_j, m, n_cal, cost, pt, yt, seed, alpha)
        rec = {"joint": {"level": lvl_j, "n_certified": len(certified_j),
                         "chain_prefix_len": {A1.CHAIN_LABELS[c]: int(cert_j[c].sum()) for c in range(N_JOINT_CHAINS)},
                         "by_budget": by_j}}
        if t["fixed_only"]:
            certified_f, by_f = A1.select_and_deploy(cert_f, m, n_cal, cost, pt, yt, seed, alpha)
            structural_checks(seed, lv, p, order, cert_j, cert_f, by_j, by_f, lvl_j)
            rec["fixed_only"] = {"level": lvl_f, "n_certified": len(certified_f),
                                 "chain_prefix_len": {A1.CHAIN_LABELS[c]: int(cert_f[c].sum())
                                                      for c in range(N_FIXED_CHAINS)},
                                 "by_budget": by_f}
        row["levels"][lv] = rec
    return row


# ------------------------------------------------------------------------------------- regression
def compare_by_budget(ours: dict, stored: dict, tol: float = TOL):
    """(list of differences, largest numeric difference) of two A1 by_budget dicts (None = nothing deployed)."""
    bad, mx = [], 0.0
    for B in BUDGETS:
        a, b = ours.get(str(B)), stored.get(str(B))
        if (a is None) != (b is None):
            bad.append(f"B={B}: deployed {a is not None} vs stored {b is not None}")
            continue
        if a is None:
            continue
        if set(a) != set(b):
            bad.append(f"B={B}: keys {sorted(a)} vs {sorted(b)}")
            continue
        for key in b:
            x, y = a[key], b[key]
            numeric = (isinstance(x, (int, float)) and not isinstance(x, bool)
                       and isinstance(y, (int, float)) and not isinstance(y, bool))
            if numeric:
                dif = abs(float(x) - float(y))
                mx = max(mx, dif)
                if dif > tol:
                    bad.append(f"B={B} {key}: {x} vs stored {y} (diff {dif:.3e})")
            elif x != y:
                bad.append(f"B={B} {key}: {x} vs stored {y}")
    return bad, mx


def check_joint_vs_stored(rows: list, stored: dict, level: str, source_name: str) -> dict:
    """Joint-grid values of `rows` against the stored procedure of the same level; raises on any difference."""
    spec = LEVELS[level]
    n_cells, mx, bad_all = 0, 0.0, []
    for r in rows:
        st_row = stored[r["seed"]]
        st = st_row["procedures"][spec["stored_proc"]]
        ours = r["levels"][level]["joint"]
        bad = []
        for name, a, b in (("alpha", r["alpha"], st_row["alpha"]), ("n_cal", r["n_cal"], st_row["n_cal"]),
                           ("level", ours["level"], st["level"])):
            dif = abs(float(a) - float(b))
            mx = max(mx, dif)
            if dif > TOL:
                bad.append(f"{name}: {a} vs stored {b}")
        if ours["n_certified"] != st["n_certified"]:
            bad.append(f"n_certified {ours['n_certified']} vs stored {st['n_certified']}")
        if ours["chain_prefix_len"] != st["chain_prefix_len"]:
            bad.append("chain_prefix_len differs from the stored one")
        diffs, m_ = compare_by_budget(ours["by_budget"], st["by_budget"])
        mx = max(mx, m_)
        bad += diffs
        n_cells += len(BUDGETS)
        bad_all += [f"seed {r['seed']}: {x}" for x in bad]
    if bad_all:
        raise SystemExit(f"REGRESSION FAILED (no output written): joint grid at {level} differs from {source_name}: "
                         + " | ".join(bad_all[:6]) + (f" | ... {len(bad_all)} differences in all" if len(bad_all) > 6 else ""))
    return {"compared": f"alpha, n_cal, level, n_certified, chain_prefix_len and by_budget (every key) of the joint grid vs "
                        f"{spec['stored_source']}", "n_seeds": len(rows), "n_seed_budget_cells": n_cells,
            "max_abs_diff_numeric_fields": mx, "tolerance": TOL, "pass": True}


# ------------------------------------------------------------------------------------- statistics
def _cov(b):
    return 0.0 if b is None else float(b["test_cov"])


def budget_cell(rows: list, level: str, B: int) -> dict:
    """The statistics of one (level, B) cell over the seeds of one tag."""
    j_rec = [r["levels"][level]["joint"]["by_budget"].get(str(B)) for r in rows]
    f_rec = [r["levels"][level]["fixed_only"]["by_budget"].get(str(B)) for r in rows]
    seeds = [r["seed"] for r in rows]
    a = [_cov(j) - _cov(f) for j, f in zip(j_rec, f_rec)]
    summ = S17.summ(a)
    side = interval_side(summ["ci95_t"])
    both = [(j, f) for j, f in zip(j_rec, f_rec) if j is not None and f is not None]
    shots = [float(j["test_cost"]) - float(f["test_cost"]) for j, f in both]
    pol = {}
    for j in j_rec:
        key = "none" if j is None else j["policy"]
        pol[key] = pol.get(key, 0) + 1
    by_pol = {}
    for label, sel in (("ladder", lambda j: j is not None and j["policy"] == "ladder"),
                       ("fixed", lambda j: j is not None and j["policy"] != "ladder"),
                       ("none", lambda j: j is None)):
        v = [x for x, j in zip(a, j_rec) if sel(j)]
        by_pol[label] = {"n": len(v), "mean_a_B": float(np.mean(v)) if v else None}
    cov_j = [_cov(j) for j in j_rec]
    cov_f = [_cov(f) for f in f_rec]
    return {"budget": B,
            "a_B": {**summ, **describe(a), "n_positive": int(sum(x > 0 for x in a)), "n_negative": int(sum(x < 0 for x in a)),
                    "n_zero": int(sum(x == 0 for x in a)), "interval_side": side,
                    "interval_class": CLASS_NAME[side] if side else None,
                    "lower_end_above_minus_0.005": bool(summ["ci95_t"] is not None and summ["ci95_t"][0] > NO_LOSS_MARGIN)},
            "n_seeds_joint_undeployed": int(sum(j is None for j in j_rec)),
            "seeds_joint_undeployed": [s for s, j in zip(seeds, j_rec) if j is None],
            "n_seeds_fixed_only_undeployed": int(sum(f is None for f in f_rec)),
            "seeds_fixed_only_undeployed": [s for s, f in zip(seeds, f_rec) if f is None],
            "n_joint_deploys_ladder": int(sum(j is not None and j["policy"] == "ladder" for j in j_rec)),
            "joint_policy_counts": pol,
            "a_B_by_joint_deployed_policy": by_pol,
            "mean_test_cov_joint": float(np.mean(cov_j)), "mean_test_cov_fixed_only": float(np.mean(cov_f)),
            "test_shots_difference_joint_minus_fixed_only": {**S17.summ(shots), **({} if not shots else describe(shots)),
                                                             "n_both_deployed": len(shots)},
            "mean_test_shots_joint_deployed": (float(np.mean([j["test_cost"] for j in j_rec if j is not None]))
                                               if any(j is not None for j in j_rec) else None),
            "mean_test_shots_fixed_only_deployed": (float(np.mean([f["test_cost"] for f in f_rec if f is not None]))
                                                    if any(f is not None for f in f_rec) else None)}


def summarise(rows: list) -> dict:
    out = {"n_seeds": len(rows), "levels": {}}
    for lv, spec in LEVELS.items():
        cells = {str(B): budget_cell(rows, lv, B) for B in BUDGETS}
        means = [cells[str(B)]["a_B"]["mean"] for B in BUDGETS]
        out["levels"][lv] = {
            "label": spec["label"], "joint_level": A1.DELTA_FWER / spec["joint_divisor"],
            "fixed_only_level": A1.DELTA_FWER / spec["fixed_only_divisor"],
            "n_certified_joint_mean": float(np.mean([r["levels"][lv]["joint"]["n_certified"] for r in rows])),
            "n_certified_fixed_only_mean": float(np.mean([r["levels"][lv]["fixed_only"]["n_certified"] for r in rows])),
            "by_budget": cells, "a_B_mean_range_over_budgets": {"min": float(min(means)), "max": float(max(means))}}
    lv, B = PRIMARY
    c = out["levels"][lv]["by_budget"][str(B)]["a_B"]
    out["primary"] = {"level": lv, "budget": B, "mean": c["mean"], "ci95_t": c["ci95_t"], "n_positive": c["n_positive"],
                      "n_negative": c["n_negative"], "interval_side": c["interval_side"],
                      "interval_class": c["interval_class"], "reading_rule_branch": READING[c["interval_side"]],
                      "does_not_lose_allowed": c["lower_end_above_minus_0.005"],
                      "n_joint_deploys_ladder": out["levels"][lv]["by_budget"][str(B)]["n_joint_deploys_ladder"],
                      "n_seeds_joint_undeployed": out["levels"][lv]["by_budget"][str(B)]["n_seeds_joint_undeployed"],
                      "n_seeds_fixed_only_undeployed": out["levels"][lv]["by_budget"][str(B)]["n_seeds_fixed_only_undeployed"]}
    return out


# ------------------------------------------------------------------------------------- inputs
def load_stored(rd: Path, tag: str, seeds: list):
    paths = {"s8": rd / f"cc_s8_fs_levels_{tag}.json", "a1": rd / f"cc_a1_fixed_sequence_{tag}.json"}
    out = {}
    for k, pth in paths.items():
        if not pth.exists():
            raise SystemExit(f"REFUSED: stored input {pth} is missing")
        rows = {int(r["seed"]): r for r in json.loads(pth.read_text(encoding="utf-8"))["per_seed"]}
        if sorted(rows) != seeds:
            raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {pth.name} differ from the plan {seeds}")
        out[k] = rows
    return paths, out


def write_exclusive(path: Path, obj) -> None:
    text = json.dumps(obj, indent=1, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        raise SystemExit(f"REFUSED: output {path} already exists")


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S21: joint grid versus a fixed-only grid without the ladder chains")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="stored S8 / A1 results and results/instances")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=4, help="processes over the independent seeds")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression checks only (joint grid vs the stored S8 / A1); the fixed-only grid is not computed and "
                         "no output is written")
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
    out_path = od / f"cc_s21_fixed_only_grid_{tag}.json"
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    seeds = TAG_SEEDS[tag]
    dumps = S17.seed_files(rd / "instances", tag)
    if sorted(dumps) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {seeds}")
    paths, stored = load_stored(rd, tag, seeds)

    def log(msg):
        print(msg, flush=True)

    mem0 = free_memory_gb()
    log(f"S21 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} "
        f"threads/process={os.environ.get('OMP_NUM_THREADS')} | free memory {mem0} GB | "
        f"{'CHECKS ONLY' if a.checks_only else 'full run'}")
    t0 = time.time()
    tasks = [{"tag": tag, "h": KEY, "seed": s, "dump": str(dumps[s]), "fixed_only": not a.checks_only} for s in seeds]
    ph = S17.run_tasks(seed_task, tasks, a.workers, "seeds", log)
    rows = [ph[(KEY, s)] for s in seeds]
    regression = {}
    for lv, spec in LEVELS.items():
        regression[f"joint_grid_equals_stored_{lv}"] = check_joint_vs_stored(
            rows, stored[spec["stored_file"]], lv, paths[spec["stored_file"]].name)
        v = regression[f"joint_grid_equals_stored_{lv}"]
        log(f"  PASS joint_grid_equals_stored_{lv}: " + ", ".join(f"{k}={vv}" for k, vv in v.items()
                                                                  if k not in ("pass", "compared")))
    if a.checks_only:
        log(f"checks only: all regression checks pass ({time.time() - t0:.1f}s); no output written")
        return None
    n_cells = len(seeds) * len(LEVELS)
    regression["structural_checks"] = {
        "fixed_only_certified_set_contains_the_joint_fixed_chains_set": {
            "checked": "per seed and level: the fixed-only certified set (own level) contains the set certified by the 15 fixed "
                       "chains of the joint grid at the same family level; the joint fixed chains equal "
                       "A1.fixed_sequence_reject(p[:15], order[:15], joint level); no ladder chain certified in the fixed-only grid",
            "n_seed_levels": n_cells, "pass": True},
        "fixed_only_cal_cov_not_smaller_when_joint_deploys_fixed": {
            "checked": "per seed, level and budget at which the joint grid deploys a fixed policy: the fixed-only grid deploys "
                       "and its calibration coverage is not smaller; the fixed-only grid never deploys the ladder",
            "n_seed_level_budgets": n_cells * len(BUDGETS), "pass": True}}
    summary = summarise(rows)
    fz1 = S17.frozen_state()
    if not all(v_["match"] for v_ in fz1.values()):
        raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                         + ", ".join(k for k, v_ in fz1.items() if not v_["match"]))
    regression["frozen_files_sha256"] = {"before": fz0, "after": fz1,
                                         "all_equal_D21_before_and_after": bool(
                                             all(v_["match"] for v_ in fz0.values())
                                             and all(v_["match"] for v_ in fz1.values()))}
    mh = S17.module_hashes()
    mh["sha256"][Path(__file__).name] = S17.sha256_file(Path(__file__))
    out = {"config": {"tag": tag, "plan": PLAN, "audit": AUDIT, "seeds": seeds, "delta": A1.DELTA_FWER,
                      "budgets": BUDGETS, "primary": {"level": PRIMARY[0], "budget": PRIMARY[1]},
                      "grids": {"joint": "6 policies x 3 delta_shot = 18 chains, 360 configurations",
                                "fixed_only": "the 5 fixed policies x 3 delta_shot = 15 chains, 300 configurations; "
                                              "ladder chains 15..17 filled with 'not certified' in an 18 x 20 array"},
                      "levels": {lv: {"label": s["label"], "joint": f"delta/{s['joint_divisor']}",
                                      "fixed_only": f"delta/{s['fixed_only_divisor']}",
                                      "regression_source": s["stored_source"]} for lv, s in LEVELS.items()},
                      "streams": {"cal": "fresh default_rng(1000 + seed) per policy (A1.config_decisions)",
                                  "test": "fresh default_rng(2000 + seed) per deployed configuration (A1.select_and_deploy)"},
                      "conventions": {"order": "lambda descending (A1.primary_order), fixed sequence inside each chain",
                                      "deployment": "A1.select_and_deploy: per budget, max calibration coverage among "
                                                    "certified with calibration mean shots <= B",
                                      "undeployed_grid": "test coverage 0 for a grid with no deployable configuration at B "
                                                         "(S13 value (i) convention); counted per (tag, level, B)",
                                      "a_B": "test coverage(joint) - test coverage(fixed-only), same seed, all seeds",
                                      "shots_difference": "test mean shots(joint) - test mean shots(fixed-only), over the "
                                                          "seeds deployed by both grids",
                                      "interval": "two-sided 95% t interval over the seeds (cc_s6_early_deferral.t_interval)",
                                      "no_loss_margin": NO_LOSS_MARGIN, "interval_class": CLASS_NAME,
                                      "reading_rule": READING},
                      "workers": a.workers},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "command_line": [Path(sys.executable).name] + sys.argv,
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "free_memory_gb_at_start": mem0, "modules": mh,
                          "plan_file_sha256": {"file": PLAN_FILE.name, "sha256": S17.sha256_file(PLAN_FILE),
                                               "expected_final": PLAN_SHA256_FINAL,
                                               "match": bool(S17.sha256_file(PLAN_FILE) == PLAN_SHA256_FINAL)},
                          "stored_file_sha256": {p.name: S17.sha256_file(p) for p in paths.values()},
                          "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": regression, "summary": summary, "per_seed": rows}
    write_exclusive(out_path, out)
    for lv in LEVELS:
        for B in BUDGETS:
            c = summary["levels"][lv]["by_budget"][str(B)]
            ci = c["a_B"]["ci95_t"]
            log(f"  {lv:<13} B={B:>4} a_B mean {c['a_B']['mean']:+.4f} CI [{ci[0]:+.4f}, {ci[1]:+.4f}] "
                f"{c['a_B']['interval_class']} | +{c['a_B']['n_positive']} -{c['a_B']['n_negative']} | joint ladder "
                f"{c['n_joint_deploys_ladder']}/{len(seeds)} | undeployed joint {c['n_seeds_joint_undeployed']} "
                f"fixed-only {c['n_seeds_fixed_only_undeployed']}")
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
