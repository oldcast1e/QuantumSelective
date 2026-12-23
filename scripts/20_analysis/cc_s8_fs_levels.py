# -*- coding: utf-8 -*-
"""S8 - fixed-sequence testing at reduced family-wise levels on the E1 joint grid (descriptive).

Plan: docs/03_protocols/06_audit_response_plan_v11.md section 3.1 (audit docs/05_review/15_fable_audit_plan_v11_v01.md,
required change F1). Everything is A1's code path (`cc_a1_fixed_sequence.py`, imported, not copied):
  joint grid 6 policies x 20 lambda x 3 delta_shot = 360 configurations in 18 chains,
  calibration shots fresh default_rng(1000+seed) per policy, test shots fresh default_rng(2000+seed),
  dev order shots default_rng(3000+seed), alpha = 0.8 x dev error (`alpha_from_dev`),
  selection per budget B in {64,...,1024}: max calibration coverage among certified with calibration cost <= B
  (`select_and_deploy`).

Procedures (level per chain for fixed-sequence, per configuration for Bonferroni; delta = 0.1):
  fs_d18      lambda-descending fixed sequence, delta/18   (regression: stored procedures.primary)
  bonf_d360   Bonferroni delta/360                          (regression: stored procedures.bonferroni; the
                                                             comparison baseline "Bonferroni(delta)")
  dev_d18     dev-ordered fixed sequence, delta/18          (regression: stored procedures.dev_order)
  fs_d54      lambda-descending fixed sequence, delta/54 = (delta/3)/18: the selection-covering certification
  fs_d36      lambda-descending fixed sequence, delta/36 = (delta/2)/18: table only, covers the choice between
              the two adoption-rule procedures but not the dev order
  bonf_d1080  Bonferroni delta/1080 = (delta/3)/360         (descriptive row)
  dev_d54     dev-ordered fixed sequence, delta/54          (descriptive row)

Before any new level is computed, the three regression procedures must reproduce the stored
results/cc_a1_fixed_sequence_<tag>.json per_seed[].procedures.<proc>.by_budget (and n_certified, alpha) exactly,
for every seed and budget; otherwise the run stops without output.

Per procedure and budget: certified seeds, deployed seeds, mean test coverage / risk / cost over the deployed
seeds, test-risk-above-alpha deployments (S3 C3 definition; A1's held=False count reported beside it), and the
paired coverage difference against bonf_d360 over the seeds deployed by both (S3 C2 definition, imported
`cc_s3_confirm_summary.c2_for_budget`). The wording-rule inputs (a), (b) of plan 3.1 are evaluated per tag.

Usage:  python scripts/20_analysis/cc_s8_fs_levels.py --tag q12_ts [--label X] [--dry-run]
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
from cc_s3_confirm_summary import c2_for_budget         # noqa: E402
from cc_risk_control import DELTA_FWER                  # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v11.md section 3.1 (S8)"
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
BUDGETS = list(A1.BUDGETS)
RULE_BUDGET = 256
N_CHAINS = A1.N_CHAINS                 # 18
L_JOINT = A1.L_JOINT                   # 360
BASELINE = "bonf_d360"
COVERING = "fs_d54"
# name -> (kind, order, divisor of delta, role)
PROCEDURES = {
    "fs_d18": ("fs", "primary", 18, "regression: stored procedures.primary (manuscript main table)"),
    "bonf_d360": ("bonf", None, 360, "regression: stored procedures.bonferroni; comparison baseline Bonferroni(delta)"),
    "dev_d18": ("fs", "dev", 18, "regression: stored procedures.dev_order"),
    "fs_d54": ("fs", "primary", 54, "selection-covering certification: family-wise delta/3 (union bound over the "
                                    "three recorded candidate procedures)"),
    "fs_d36": ("fs", "primary", 36, "table only: covers only the choice between the two adoption-rule procedures, "
                                    "not the dev order; not used in the wording rule, abstract, contributions or "
                                    "conclusion"),
    "bonf_d1080": ("bonf", None, 1080, "descriptive row: Bonferroni at family-wise delta/3"),
    "dev_d54": ("fs", "dev", 54, "descriptive row: dev-ordered fixed sequence at family-wise delta/3"),
}
REGRESSION = {"fs_d18": "primary", "bonf_d360": "bonferroni", "dev_d18": "dev_order"}
PLAN_MODULES = ("cc_s6_early_deferral.py", "cc_e2_heterogeneity.py", "cc_risk_control.py", "cc_a2_real_task_gain.py",
                "cc_a1_fixed_sequence.py", "cc_e1_joint_grid.py", "cc_a4_baselines.py", "cc_a3_readout_noise.py")


def level_of(name: str) -> float:
    return DELTA_FWER / PROCEDURES[name][2]


def certify(p, name, o_pri, o_dev):
    """Rejection mask [18, 20] of procedure `name` on the calibration p-values (A1's pure functions)."""
    kind, order, _, _ = PROCEDURES[name]
    if kind == "bonf":
        return A1.single_config_reject(p, level_of(name))
    return A1.fixed_sequence_reject(p, o_pri if order == "primary" else o_dev, level_of(name))


# ------------------------------------------------------------------------------------- per seed
def analyse_seed(d, procs=tuple(PROCEDURES), stored_row=None) -> dict:
    """A1 step functions called one by one (A1.analyse_seed takes no level). Returns a JSON-ready row.

    The regression procedures are computed first; when `stored_row` is given they are checked against it
    (SystemExit on any difference) BEFORE any other level is computed.
    """
    seed = int(d["seed"])
    yc = np.asarray(d["y_cal"]).astype(int)
    n_cal = len(yc)
    alpha = A1.alpha_from_dev(d)
    acc, err, cost = A1.config_decisions(np.asarray(d["p_exact_cal"]), yc, A1.SEED_CAL, seed)
    m = acc.sum(-1)
    k = err.sum(-1)
    p = A1.binom_pvalues(k, m, alpha)
    del acc, err
    o_pri, o_dev, _, _ = A1.compute_orders(d, seed, alpha)
    row = {"seed": seed, "alpha": alpha, "n_cal": n_cal, "procedures": {}}
    first = [n for n in procs if n in REGRESSION]
    rest = [n for n in procs if n not in REGRESSION]
    for name in first + rest:
        if name == (rest[0] if rest else None) and stored_row is not None:
            bad = regression_check(row, stored_row)
            if bad:
                raise SystemExit(f"REGRESSION FAILED seed {seed}: " + "; ".join(bad[:8]))
        cert = certify(p, name, o_pri, o_dev)
        certified, by_budget = A1.select_and_deploy(cert, m, n_cal, cost, np.asarray(d["p_exact_test"]),
                                                    d["y_test"], seed, alpha)
        rec = {"level": level_of(name), "n_certified": len(certified), "by_budget": by_budget}
        if PROCEDURES[name][0] == "fs":
            rec["chain_prefix_len"] = {A1.CHAIN_LABELS[c]: int(cert[c].sum()) for c in range(N_CHAINS)}
        row["procedures"][name] = rec
    return row


# ------------------------------------------------------------------------------------- regression
def compare_by_budget(ours: dict, stored: dict) -> list:
    """Exact comparison of two A1 by_budget dicts (None = nothing deployed)."""
    bad = []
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
            if a[key] != b[key]:
                bad.append(f"B={B} {key}: {a[key]} vs stored {b[key]}")
    return bad


def regression_check(row: dict, stored_row: dict) -> list:
    bad = []
    if row["alpha"] != stored_row["alpha"]:
        bad.append(f"alpha {row['alpha']} vs stored {stored_row['alpha']}")
    for name, sproc in REGRESSION.items():
        ours, st = row["procedures"][name], stored_row["procedures"][sproc]
        if ours["n_certified"] != st["n_certified"]:
            bad.append(f"{name}: n_certified {ours['n_certified']} vs stored {st['n_certified']}")
        bad += [f"{name}: {x}" for x in compare_by_budget(ours["by_budget"], st["by_budget"])]
    return bad


# ------------------------------------------------------------------------------------- summary
def _mean(v):
    return float(np.mean(v)) if len(v) else None


def summarise_procedure(rows: list, name: str) -> dict:
    recs = [(r, r["procedures"][name]) for r in rows]
    out = {"level": level_of(name), "role": PROCEDURES[name][3],
           "certified_seeds": int(sum(x["n_certified"] > 0 for _, x in recs)),
           "uncertified_seeds": [r["seed"] for r, x in recs if x["n_certified"] == 0],
           "mean_n_certified": float(np.mean([x["n_certified"] for _, x in recs])), "by_budget": {}}
    for B in BUDGETS:
        sel = [(r, x["by_budget"].get(str(B))) for r, x in recs if x["by_budget"].get(str(B))]
        cnt = {}
        for _, s in sel:
            cnt[s["policy"]] = cnt.get(s["policy"], 0) + 1
        over = [r["seed"] for r, s in sel if s["test_risk"] is not None and s["test_risk"] > r["alpha"]]
        out["by_budget"][str(B)] = {
            "deployed_seeds": len(sel), "undeployed_seeds": [r["seed"] for r, x in recs if not x["by_budget"].get(str(B))],
            "selection_counts": cnt,
            "mean_test_cov": _mean([s["test_cov"] for _, s in sel]),
            "mean_test_risk": _mean([s["test_risk"] for _, s in sel if s["test_risk"] is not None]),
            "mean_test_cost": _mean([s["test_cost"] for _, s in sel]),
            "test_risk_above_alpha": len(over), "seeds_test_risk_above_alpha": over,
            "a1_held_false": int(sum(not s["held"] for _, s in sel))}
    return out


def paired_vs_baseline(rows: list, name: str) -> dict:
    """S3 C2: per budget, over the seeds deployed by BOTH `name` and the baseline, d = cov(name) - cov(baseline)."""
    out = {}
    for B in BUDGETS:
        deltas, seeds = [], []
        for r in rows:
            a = r["procedures"][name]["by_budget"].get(str(B))
            b = r["procedures"][BASELINE]["by_budget"].get(str(B))
            if a is not None and b is not None:
                deltas.append(a["test_cov"] - b["test_cov"])
                seeds.append(r["seed"])
        c = c2_for_budget(deltas)
        c["seeds"] = seeds
        c["interval_side"] = interval_side(c)
        out[str(B)] = c
    return out


def interval_side(c: dict):
    """'above' (lower end > 0), 'below' (upper end < 0), 'contains_0', or None when no interval is computed."""
    if c.get("status") != "computed":
        return None
    if c["ci_low"] > 0:
        return "above"
    if c["ci_high"] < 0:
        return "below"
    return "contains_0"


def wording_rule(summary: dict, paired: dict) -> dict:
    """Plan 3.1 wording rule for one tag: conditions (a), (b) and the branch that applies."""
    cs, cb = summary[COVERING], summary[BASELINE]
    dep_s = cs["by_budget"][str(RULE_BUDGET)]["deployed_seeds"]
    dep_b = cb["by_budget"][str(RULE_BUDGET)]["deployed_seeds"]
    a_cert = cs["certified_seeds"] >= cb["certified_seeds"]
    a_dep = dep_s >= dep_b
    cond_a = bool(a_cert and a_dep)
    c = paired[COVERING][str(RULE_BUDGET)]
    computed = c["status"] == "computed"
    cond_b = bool(computed and c["mean"] > 0 and c["ci_low"] > 0)
    if cond_a and cond_b:
        branch = "1"
    elif cond_a and computed and c["ci_low"] <= 0 <= c["ci_high"]:
        branch = "2"
    elif (not cond_a) or (computed and c["ci_high"] < 0):
        branch = "3"
    else:
        branch = "undetermined: (a) holds and (b) has no interval (n < 3 or sd 0)"
    sign256 = (np.sign(c["mean"]) if (computed and c["mean"] is not None) else 0.0)
    opposite = []
    for B in BUDGETS:
        if B == RULE_BUDGET:
            continue
        side = paired[COVERING][str(B)]["interval_side"]
        if (side == "above" and sign256 < 0) or (side == "below" and sign256 > 0):
            opposite.append(B)
    return {"procedure": COVERING, "baseline": BASELINE, "budget": RULE_BUDGET,
            "a_certified_seeds": {"fs_d54": cs["certified_seeds"], "bonf_d360": cb["certified_seeds"],
                                  "holds": bool(a_cert)},
            "a_deployed_seeds_B256": {"fs_d54": dep_s, "bonf_d360": dep_b, "holds": bool(a_dep)},
            "a_holds": cond_a,
            "b_value": {k: c[k] for k in ("n", "mean", "sd", "ci_low", "ci_high", "status")},
            "b_holds": cond_b, "branch": branch,
            "other_budgets_opposite_sign_interval_excluding_0": opposite,
            "branch_text": {"1": "(a) and (b) hold", "2": "(a) holds, (b) interval contains 0",
                            "3": "(a) fails or (b) upper end < 0"}}


def summarise(rows: list) -> dict:
    summary = {name: summarise_procedure(rows, name) for name in PROCEDURES}
    paired = {name: paired_vs_baseline(rows, name) for name in PROCEDURES if name != BASELINE}
    return {"n_seeds": len(rows), "procedures": summary, "paired_vs_bonf_d360": paired,
            "wording_rule": wording_rule(summary, paired)}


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
    ap = argparse.ArgumentParser(description="S8: fixed-sequence testing at reduced family-wise levels")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--label", default=None, help="writes cc_s8_fs_levels_<tag>_<label>.json (re-run after an output)")
    ap.add_argument("--results-dir", default=str(RESULTS), help="where dumps and the stored A1 file are read")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--dry-run", action="store_true",
                    help="regression checks only (stored A1 procedures); no output, no new quantity printed")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    rd, od = Path(a.results_dir), Path(a.out_dir)
    out_path = od / (f"cc_s8_fs_levels_{a.tag}" + (f"_{a.label}" if a.label else "") + ".json")
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    seeds = TAG_SEEDS[a.tag]
    files = seed_files(rd / "instances", a.tag)
    if sorted(files) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(files)} differ from the plan {seeds}")
    a1_path = rd / f"cc_a1_fixed_sequence_{a.tag}.json"
    if not a1_path.exists():
        raise SystemExit(f"REFUSED: stored A1 result {a1_path} is missing")
    stored = {int(r["seed"]): r for r in json.loads(a1_path.read_text(encoding="utf-8"))["per_seed"]}
    if sorted(stored) != seeds:
        raise SystemExit(f"REFUSED: stored A1 seeds {sorted(stored)} differ from the plan {seeds}")
    procs = tuple(REGRESSION) if a.dry_run else tuple(PROCEDURES)
    print(f"S8 [{a.tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | "
          f"{'DRY RUN: regression procedures only' if a.dry_run else 'procedures ' + ', '.join(procs)} | "
          f"threads={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    t0 = time.time()
    rows = []
    for s in seeds:
        d = np.load(files[s])
        if int(d["seed"]) != s:
            raise SystemExit(f"seed field {int(d['seed'])} differs from file name {files[s].name}")
        row = analyse_seed(d, procs, stored_row=stored[s])
        bad = regression_check(row, stored[s])
        if bad:
            raise SystemExit(f"REGRESSION FAILED seed {s} vs {a1_path.name}: " + "; ".join(bad[:8]))
        rows.append(row)
        print(f"  seed {s:2d}: regression fs_d18 / bonf_d360 / dev_d18 vs {a1_path.name}: exact match "
              f"({time.time() - t0:.0f}s)", flush=True)
    print(f"regression PASS: {len(rows)} seeds x {len(REGRESSION)} procedures x {len(BUDGETS)} budgets exact", flush=True)
    if a.dry_run:
        print("dry run: no output written")
        return None
    summary = summarise(rows)
    out = {"config": {"tag": a.tag, "plan": PLAN, "seeds": seeds, "delta": DELTA_FWER, "L_joint": L_JOINT,
                      "n_chains": N_CHAINS, "budgets": BUDGETS, "rule_budget": RULE_BUDGET,
                      "procedures": {n: {"kind": v[0], "order": v[1], "level": level_of(n),
                                         "level_expr": f"delta/{v[2]}", "role": v[3]} for n, v in PROCEDURES.items()},
                      "baseline": BASELINE, "covering_procedure": COVERING,
                      "streams": {"cal": "fresh default_rng(1000+seed) per policy", "test": "fresh default_rng(2000+seed)",
                                  "dev_order": "fresh default_rng(3000+seed) per policy (A1.compute_orders)"},
                      "selection": "A1.select_and_deploy: per budget, max calibration coverage among certified with "
                                   "calibration cost <= B",
                      "paired_definition": "S3 C2 (cc_s3_confirm_summary.c2_for_budget): seeds deployed by both, "
                                           "d = cov(procedure) - cov(bonf_d360), two-sided 95% t interval (n-1 df); "
                                           "n < 3 or sd 0 -> not computed",
                      "exceedance_definition": "test_risk_above_alpha: deployed, test risk defined and > alpha "
                                               "(S3 C3); a1_held_false: A1's held flag (also False when the deployed "
                                               "configuration accepts no test input)"},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "command_line": [Path(sys.executable).name] + sys.argv,
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "modules": module_hashes(),
                          "dumps_sha256": {files[s].name: sha256_file(files[s]) for s in seeds},
                          "stored_a1_sha256": {a1_path.name: sha256_file(a1_path)},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": {"stored_file": a1_path.name,
                          "procedures": {k: f"procedures.{v}" for k, v in REGRESSION.items()},
                          "compared": "alpha, n_certified and by_budget (every key) for every seed and budget, exact",
                          "result": "PASS (run aborts without output otherwise)"},
           "summary": summary, "per_seed": rows}
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    od.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(out_path)
    print_summary(summary)
    print(f"wrote {out_path}")
    return out


def print_summary(summary: dict):
    for name in PROCEDURES:
        s = summary["procedures"][name]
        print(f"[{name:<10}] level {s['level']:.3e} certified seeds {s['certified_seeds']}")
        for B in BUDGETS:
            b = s["by_budget"][str(B)]
            pv = summary["paired_vs_bonf_d360"].get(name, {}).get(str(B))
            pv_txt = ""
            if pv is not None:
                pv_txt = (f" | d vs bonf n={pv['n']} mean {pv['mean']:+.4f} CI [{pv['ci_low']:+.4f}, {pv['ci_high']:+.4f}]"
                          if pv["status"] == "computed" else f" | d vs bonf n={pv['n']} {pv['status']}")
            cov = f"{b['mean_test_cov']:.4f}" if b["mean_test_cov"] is not None else "-"
            print(f"    B={B:>4} deployed {b['deployed_seeds']:>2} cov {cov} over-alpha {b['test_risk_above_alpha']}"
                  f" (held False {b['a1_held_false']}){pv_txt}")
    w = summary["wording_rule"]
    print(f"wording rule: (a) {w['a_holds']} (b) {w['b_holds']} -> branch {w['branch']}; opposite-sign budgets "
          f"{w['other_budgets_opposite_sign_interval_excluding_0']}")


if __name__ == "__main__":
    main()
