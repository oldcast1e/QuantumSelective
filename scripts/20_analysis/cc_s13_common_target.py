# -*- coding: utf-8 -*-
"""S13 - two models certified at a COMMON risk target on the E1 joint grid (descriptive).

Plan: docs/03_protocols/06_audit_response_plan_v11.md section 3.4 (audit docs/05_review/15_fable_audit_plan_v11_v01.md,
required change F4). Pairs (first model, main model): (sb, sb_ts), (q12, q12_ts), (sb_ctl, sb_ts), (sb_ctl4, sb_ts).

A1's step functions are called one by one with alpha passed directly (A1.analyse_seed computes alpha inside):
`config_decisions` (calibration shots fresh default_rng(1000+seed) per policy), `binom_pvalues`, the
lambda-descending fixed-sequence test at delta/18 per chain (`primary_order`, `fixed_sequence_reject`) and Bonferroni
at delta/360 (`single_config_reject`), then `select_and_deploy` (test shots fresh default_rng(2000+seed)).

Targets per seed s: "first" = alpha of the first model (0.8 x its dev error), "main" = alpha of the main model.
Each model is certified at both targets with both procedures. The own-target cells (first model at "first", main
model at "main") must reproduce the stored results/cc_a1_fixed_sequence_<tag>.json (procedures primary and
bonferroni: alpha, n_certified and by_budget exactly) before anything else is reported; otherwise the run stops.

Paired coverage differences (main minus first model), per target ("first", "main", and "own" = each model at its
own target), procedure and budget:
  (i)  main value: all seeds, the coverage of a model that certified nothing or deployed nothing at that budget is 0
       (denominator 20);
  (ii) auxiliary: the seeds where both models deployed.
Mean and two-sided 95% t interval (cc_s6_early_deferral.t_interval). Deployed seeds per model, target, procedure and
budget are reported.

Usage:  python scripts/20_analysis/cc_s13_common_target.py --pair sb sb_ts [--label X] [--dry-run]
Refuses to overwrite its output. CPU only, numpy / scipy only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import datetime as _dt
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_a1_fixed_sequence as A1                       # noqa: E402
from cc_s6_early_deferral import t_interval             # noqa: E402
from cc_risk_control import DELTA_FWER, LAMBDA_GRID     # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v11.md section 3.4 (S13)"
PAIRS = [("sb", "sb_ts"), ("q12", "q12_ts"), ("sb_ctl", "sb_ts"), ("sb_ctl4", "sb_ts")]
SEEDS = list(range(20))
BUDGETS = list(A1.BUDGETS)
RULE_BUDGET = 256
PROCS = {"fs_d18": ("primary", A1.LEVEL_FS), "bonf_d360": ("bonferroni", A1.LEVEL_BONF)}
TARGETS = ("first", "main")
MODELS = ("first", "main")
PLAN_MODULES = ("cc_s6_early_deferral.py", "cc_e2_heterogeneity.py", "cc_risk_control.py", "cc_a2_real_task_gain.py",
                "cc_a1_fixed_sequence.py", "cc_e1_joint_grid.py", "cc_a4_baselines.py", "cc_a3_readout_noise.py")


def pair_name(first: str, main: str) -> str:
    return f"{first}_vs_{main}"


# ------------------------------------------------------------------------------------- certification
class ModelCal:
    """Calibration decisions of one model (independent of alpha), certified at any target alpha."""

    def __init__(self, d):
        self.d = d
        self.seed = int(d["seed"])
        self.yc = np.asarray(d["y_cal"]).astype(int)
        self.n_cal = len(self.yc)
        acc, err, cost = A1.config_decisions(np.asarray(d["p_exact_cal"]), self.yc, A1.SEED_CAL, self.seed)
        self.m = acc.sum(-1)
        self.k = err.sum(-1)
        self.cost = cost
        del acc, err
        self.own_alpha = A1.alpha_from_dev(d)

    def certify(self, alpha: float, proc: str) -> dict:
        p = A1.binom_pvalues(self.k, self.m, alpha)
        if proc == "fs_d18":
            cert = A1.fixed_sequence_reject(p, A1.primary_order(LAMBDA_GRID), PROCS[proc][1])
        else:
            cert = A1.single_config_reject(p, PROCS[proc][1])
        certified, by_budget = A1.select_and_deploy(cert, self.m, self.n_cal, self.cost,
                                                    np.asarray(self.d["p_exact_test"]), self.d["y_test"],
                                                    self.seed, alpha)
        return {"alpha": float(alpha), "n_certified": len(certified), "by_budget": by_budget}


def analyse_seed(d_first, d_main, regression_only: bool = False, stored: dict | None = None) -> dict:
    """Own-target cells first (model "first" at alpha "first", model "main" at alpha "main"); when `stored`
    ({"first": A1 row, "main": A1 row}) is given they are checked BEFORE any common-target cell is computed."""
    seed = int(d_first["seed"])
    if int(d_main["seed"]) != seed:
        raise SystemExit(f"seed mismatch {seed} vs {int(d_main['seed'])}")
    cal = {"first": ModelCal(d_first), "main": ModelCal(d_main)}
    alphas = {"first": cal["first"].own_alpha, "main": cal["main"].own_alpha}
    cells = {model: {model: {proc: cal[model].certify(alphas[model], proc) for proc in PROCS}} for model in MODELS}
    row = {"seed": seed, "alpha": alphas,
           "same_test_labels": bool(np.array_equal(np.asarray(d_first["y_test"]), np.asarray(d_main["y_test"]))),
           "cells": cells}
    if stored is not None:
        bad = regression_check(row, stored)
        if bad:
            raise SystemExit(f"REGRESSION FAILED seed {seed}: " + "; ".join(bad[:8]))
    if regression_only:
        return row
    for model in MODELS:
        other = "main" if model == "first" else "first"
        cells[model][other] = {proc: cal[model].certify(alphas[other], proc) for proc in PROCS}
        cells[model] = {t: cells[model][t] for t in TARGETS}
    return row


# ------------------------------------------------------------------------------------- regression
def compare_by_budget(ours: dict, stored: dict) -> list:
    bad = []
    for B in BUDGETS:
        a, b = ours.get(str(B)), stored.get(str(B))
        if (a is None) != (b is None):
            bad.append(f"B={B}: deployed {a is not None} vs stored {b is not None}")
            continue
        if a is None:
            continue
        if set(a) != set(b):
            bad.append(f"B={B}: keys differ")
            continue
        for key in b:
            if a[key] != b[key]:
                bad.append(f"B={B} {key}: {a[key]} vs stored {b[key]}")
    return bad


def regression_check(row: dict, stored: dict) -> list:
    """Own-target cells vs the stored A1 rows of both models. stored = {"first": row, "main": row}."""
    bad = []
    for model in MODELS:
        st = stored[model]
        if row["alpha"][model] != st["alpha"]:
            bad.append(f"{model}: alpha {row['alpha'][model]} vs stored {st['alpha']}")
        for proc, (sproc, _) in PROCS.items():
            ours = row["cells"][model][model][proc]
            if ours["n_certified"] != st["procedures"][sproc]["n_certified"]:
                bad.append(f"{model} {proc}: n_certified {ours['n_certified']} vs stored "
                           f"{st['procedures'][sproc]['n_certified']}")
            bad += [f"{model} {proc}: {x}" for x in compare_by_budget(ours["by_budget"], st["procedures"][sproc]["by_budget"])]
    return bad


# ------------------------------------------------------------------------------------- summary
def cell_of(row: dict, model: str, target: str) -> dict:
    """target 'own' maps each model to its own alpha."""
    t = model if target == "own" else target
    return row["cells"][model][t]


def cov_or_zero(rec: dict, B: int) -> float:
    x = rec["by_budget"].get(str(B))
    return float(x["test_cov"]) if x is not None else 0.0


def interval_side(ci):
    if ci is None:
        return None
    if ci[0] > 0:
        return "above"
    if ci[1] < 0:
        return "below"
    return "contains_0"


def paired(rows: list, target: str, proc: str, B: int) -> dict:
    """(i) all seeds with 0 for undeployed; (ii) seeds deployed by both. Difference = main - first."""
    d_all, d_both, seeds_both = [], [], []
    for r in rows:
        a = cell_of(r, "main", target)[proc]
        b = cell_of(r, "first", target)[proc]
        d_all.append(cov_or_zero(a, B) - cov_or_zero(b, B))
        if a["by_budget"].get(str(B)) is not None and b["by_budget"].get(str(B)) is not None:
            d_both.append(a["by_budget"][str(B)]["test_cov"] - b["by_budget"][str(B)]["test_cov"])
            seeds_both.append(r["seed"])
    ti = t_interval(d_all)
    main = {**ti, "n": len(d_all), "interval_side": interval_side(ti["ci95_t"])}
    if d_both:
        tb = t_interval(d_both)
        aux = {**tb, "n": len(d_both), "seeds": seeds_both, "interval_side": interval_side(tb["ci95_t"])}
    else:
        aux = {"mean": None, "sd": None, "ci95_t": None, "df": None, "n": 0, "seeds": [], "interval_side": None}
    return {"i_all_seeds_zero_if_undeployed": main, "ii_both_deployed": aux}


def model_table(rows: list, model: str, target: str, proc: str) -> dict:
    recs = [(r, cell_of(r, model, target)[proc]) for r in rows]
    out = {"certified_seeds": int(sum(x["n_certified"] > 0 for _, x in recs)), "by_budget": {}}
    for B in BUDGETS:
        sel = [(r, x["by_budget"][str(B)]) for r, x in recs if x["by_budget"].get(str(B)) is not None]
        risks = [s["test_risk"] for _, s in sel if s["test_risk"] is not None]
        out["by_budget"][str(B)] = {
            "deployed_seeds": len(sel),
            "mean_test_cov_deployed": float(np.mean([s["test_cov"] for _, s in sel])) if sel else None,
            "mean_test_cov_zero_if_undeployed": float(np.mean([cov_or_zero(x, B) for _, x in recs])),
            "mean_test_risk_deployed": float(np.mean(risks)) if risks else None,
            "test_risk_above_target": int(sum(1 for r, s in sel if s["test_risk"] is not None
                                              and s["test_risk"] > (r["alpha"][model if target == "own" else target]))),
            "a1_held_false": int(sum(not s["held"] for _, s in sel))}
    return out


def summarise(rows: list) -> dict:
    out = {"n_seeds": len(rows),
           "mean_alpha": {m: float(np.mean([r["alpha"][m] for r in rows])) for m in MODELS},
           "n_seeds_same_test_labels": int(sum(r["same_test_labels"] for r in rows)),
           "models": {}, "paired_main_minus_first": {}}
    for model in MODELS:
        out["models"][model] = {tgt: {proc: model_table(rows, model, tgt, proc) for proc in PROCS}
                                for tgt in TARGETS}
    for tgt in TARGETS + ("own",):
        out["paired_main_minus_first"][tgt] = {proc: {str(B): paired(rows, tgt, proc, B) for B in BUDGETS}
                                               for proc in PROCS}
    rule = {"cell": "fixed-sequence delta/18, B=256, value (i)"}
    for tgt in TARGETS + ("own",):
        c = out["paired_main_minus_first"][tgt]["fs_d18"][str(RULE_BUDGET)]["i_all_seeds_zero_if_undeployed"]
        rule[tgt] = {"mean": c["mean"], "ci95_t": c["ci95_t"], "interval_side": c["interval_side"],
                     "budgets_whose_interval_contains_0": [
                         B for B in BUDGETS
                         if out["paired_main_minus_first"][tgt]["fs_d18"][str(B)]["i_all_seeds_zero_if_undeployed"]
                         ["interval_side"] == "contains_0"]}
    rule["branch_text"] = {"above": "공통 목표에서도 높다", "contains_0": "공통 목표에서는 구별되지 않는다",
                           "below": "공통 목표에서는 낮다"}
    rule["two_common_targets_agree"] = bool(rule["first"]["interval_side"] == rule["main"]["interval_side"])
    out["wording_rule"] = rule
    return out


# ------------------------------------------------------------------------------------- driver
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


def build_parser():
    ap = argparse.ArgumentParser(description="S13: certification at a common risk target")
    ap.add_argument("--pair", nargs=2, required=True, metavar=("FIRST", "MAIN"),
                    help="one of: " + ", ".join(f"{a} {b}" for a, b in PAIRS))
    ap.add_argument("--label", default=None, help="writes cc_s13_common_target_<pair>_<label>.json")
    ap.add_argument("--results-dir", default=str(RESULTS), help="where dumps and the stored A1 files are read")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--dry-run", action="store_true",
                    help="own-target regression only; no output, no new quantity printed")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    first, main_tag = a.pair
    if (first, main_tag) not in PAIRS:
        raise SystemExit(f"REFUSED: pair ({first}, {main_tag}) is not one of the planned pairs {PAIRS}")
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    rd, od = Path(a.results_dir), Path(a.out_dir)
    pname = pair_name(first, main_tag)
    out_path = od / (f"cc_s13_common_target_{pname}" + (f"_{a.label}" if a.label else "") + ".json")
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    files, stored, a1_paths = {}, {}, {}
    for role, tag in (("first", first), ("main", main_tag)):
        files[role] = seed_files(rd / "instances", tag)
        if sorted(files[role]) != SEEDS:
            raise SystemExit(f"REFUSED: dump seeds of {tag} {sorted(files[role])} differ from the plan {SEEDS}")
        a1_paths[role] = rd / f"cc_a1_fixed_sequence_{tag}.json"
        if not a1_paths[role].exists():
            raise SystemExit(f"REFUSED: stored A1 result {a1_paths[role]} is missing")
        stored[role] = {int(r["seed"]): r for r in json.loads(a1_paths[role].read_text(encoding="utf-8"))["per_seed"]}
        if sorted(stored[role]) != SEEDS:
            raise SystemExit(f"REFUSED: stored A1 seeds of {tag} differ from the plan {SEEDS}")
    print(f"S13 [{first} vs {main_tag}] seeds 0..19 | "
          f"{'DRY RUN: own-target regression only' if a.dry_run else 'targets first/main, fs_d18 and bonf_d360'} | "
          f"threads={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    t0 = time.time()
    rows = []
    for s in SEEDS:
        dA, dT = np.load(files["first"][s]), np.load(files["main"][s])
        if int(dA["seed"]) != s or int(dT["seed"]) != s:
            raise SystemExit(f"seed field differs from file name at seed {s}")
        row = analyse_seed(dA, dT, regression_only=a.dry_run,
                           stored={"first": stored["first"][s], "main": stored["main"][s]})
        bad = regression_check(row, {"first": stored["first"][s], "main": stored["main"][s]})
        if bad:
            raise SystemExit(f"REGRESSION FAILED seed {s}: " + "; ".join(bad[:8]))
        rows.append(row)
        print(f"  seed {s:2d}: own-target cells equal {a1_paths['first'].name} and {a1_paths['main'].name} "
              f"(fs_d18, bonf_d360; exact) ({time.time() - t0:.0f}s)", flush=True)
    print(f"regression PASS: {len(rows)} seeds x 2 models x 2 procedures x {len(BUDGETS)} budgets exact", flush=True)
    if a.dry_run:
        print("dry run: no output written")
        return None
    summary = summarise(rows)
    out = {"config": {"pair": [first, main_tag], "pair_name": pname, "plan": PLAN, "seeds": SEEDS,
                      "models": {"first": first, "main": main_tag},
                      "targets": {"first": "per-seed alpha of the first model (0.8 x its dev error)",
                                  "main": "per-seed alpha of the main model (0.8 x its dev error)",
                                  "own": "each model at its own alpha (comparison of the stored A1 results)"},
                      "procedures": {"fs_d18": f"lambda-descending fixed sequence, delta/18 = {A1.LEVEL_FS}",
                                     "bonf_d360": f"Bonferroni, delta/360 = {A1.LEVEL_BONF}"},
                      "budgets": BUDGETS, "rule_budget": RULE_BUDGET, "delta": DELTA_FWER,
                      "difference": "main model minus first model, same seed",
                      "values": {"i": "all 20 seeds; coverage 0 for a model that certified nothing or deployed "
                                      "nothing at that budget (main value)",
                                 "ii": "seeds where both models deployed (auxiliary)"},
                      "interval": "two-sided 95% t interval (cc_s6_early_deferral.t_interval)",
                      "streams": {"cal": "fresh default_rng(1000+seed) per policy", "test": "fresh default_rng(2000+seed)"}},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "command_line": [Path(sys.executable).name] + sys.argv,
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "modules": module_hashes(),
                          "dumps_sha256": {f.name: sha256_file(f) for role in ("first", "main")
                                           for f in (files[role][s] for s in SEEDS)},
                          "stored_a1_sha256": {p.name: sha256_file(p) for p in a1_paths.values()},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": {"compared": "own-target cells (first model at its alpha, main model at its alpha), "
                                      "procedures primary (fs_d18) and bonferroni (bonf_d360): alpha, n_certified "
                                      "and by_budget, every seed and budget, exact",
                          "stored_files": [p.name for p in a1_paths.values()],
                          "result": "PASS (run aborts without output otherwise)"},
           "summary": summary, "per_seed": rows}
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    od.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(out_path)
    w = summary["wording_rule"]
    for tgt in TARGETS + ("own",):
        ci = w[tgt]["ci95_t"]
        print(f"  target {tgt:<5} fs_d18 B=256 (i): mean {w[tgt]['mean']:+.4f} CI [{ci[0]:+.4f}, {ci[1]:+.4f}] "
              f"-> {w[tgt]['interval_side']}; budgets containing 0: {w[tgt]['budgets_whose_interval_contains_0']}")
    print(f"wrote {out_path}")
    return out


if __name__ == "__main__":
    main()
