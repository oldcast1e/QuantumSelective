# -*- coding: utf-8 -*-
"""S14 - class-wise coverage and error rate of the deployed main-procedure configurations (descriptive).

Plan: docs/03_protocols/06_audit_response_plan_v11.md section 3.5 (audit docs/05_review/15_fable_audit_plan_v11_v01.md,
required change F5). Main seeds 0..19 of the main classifiers (q12_ts, sb_ts); main procedure = A1 `primary`
(lambda-descending fixed sequence at delta/18 per chain on the joint grid); budgets B = 256 and B = 1024.

Per seed and budget the deployed configuration (policy, lambda, delta_shot) is read from the stored
results/cc_a1_fixed_sequence_<tag>.json per_seed[].procedures.primary.by_budget[B]. The test decisions are recomputed
with A1's code path (`fixed_sim` / `fixed_decide` or `ladder_sim` / `ladder_decide` imported by A1 from E1, test shots
fresh default_rng(2000+seed)); the overall test coverage, test risk and test cost must equal the stored values
exactly, otherwise the run stops without output.

Class-wise values on the TRUE test labels y in {0, 1}: coverage_c = accepted share of the inputs with y = c, and
error_c = share of wrong predicted labels among the accepted inputs with y = c (undefined when none is accepted).
Class 1 (positive) is the minority class of both tasks; its share is reported per seed. Seed means are over the
deployed seeds (error rates over the deployed seeds where that class has at least one accepted input; counts given).
The certification is on the overall selective risk; these are not class-wise guarantees.

Usage:  python scripts/20_analysis/cc_s14_classwise.py --tag q12_ts [--label X] [--dry-run]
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
import math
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

PLAN = "docs/03_protocols/06_audit_response_plan_v11.md section 3.5 (S14)"
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20))}
DATASET = {"q12_ts": "Credit Card", "sb_ts": "Spambase"}
BUDGETS = [256, 1024]
RULE_BUDGET = 256
MINORITY = 1
PLAN_MODULES = ("cc_s6_early_deferral.py", "cc_e2_heterogeneity.py", "cc_risk_control.py", "cc_a2_real_task_gain.py",
                "cc_a1_fixed_sequence.py", "cc_e1_joint_grid.py", "cc_a4_baselines.py", "cc_a3_readout_noise.py")


def test_decisions(p_test, policy: str, lam: float, dsh: float, seed: int):
    """A1.select_and_deploy's test step for one configuration (fresh default_rng(2000+seed))."""
    rt = np.random.default_rng(A1.SEED_TEST + seed)
    if policy == "ladder":
        acc, pred, sh = A1.ladder_decide(A1.ladder_sim(p_test, rt), lam, dsh)
        return acc, pred, float(sh.mean())
    M = int(policy[1:])
    kt = A1.fixed_sim(p_test, M, rt)
    acc, pred = A1.fixed_decide(kt, M, lam, dsh)
    return acc, pred, float(M)


def overall(acc, pred, y):
    cov = float(acc.mean())
    risk = float((pred[acc] != y[acc]).mean()) if acc.any() else float("nan")
    return cov, (None if math.isnan(risk) else risk)


def classwise(acc, pred, y) -> dict:
    """Coverage and error rate among the accepted inputs, per true class."""
    out = {}
    for c in (0, 1):
        mask = y == c
        n = int(mask.sum())
        na = int((acc & mask).sum())
        ne = int(((pred != y) & acc & mask).sum())
        out[str(c)] = {"n": n, "n_accepted": na, "n_errors_accepted": ne,
                       "coverage": (na / n) if n else None,
                       "error_rate_accepted": (ne / na) if na else None}
    return out


def analyse_seed(d, stored_row: dict, regression_only: bool = False) -> dict:
    seed = int(d["seed"])
    yt = np.asarray(d["y_test"]).astype(int)
    pt = np.asarray(d["p_exact_test"])
    row = {"seed": seed, "alpha": stored_row["alpha"], "n_test": int(len(yt)),
           "positive_share_test": float((yt == 1).mean()), "by_budget": {}}
    bad = []
    for B in BUDGETS:
        st = stored_row["procedures"]["primary"]["by_budget"].get(str(B))
        if st is None:
            row["by_budget"][str(B)] = None
            continue
        acc, pred, cost = test_decisions(pt, st["policy"], st["lambda"], st["dshot"], seed)
        cov, risk = overall(acc, pred, yt)
        for key, ours in (("test_cov", cov), ("test_risk", risk), ("test_cost", cost)):
            if ours != st[key]:
                bad.append(f"B={B} {key}: {ours} vs stored {st[key]}")
        if bad:
            raise SystemExit(f"REGRESSION FAILED seed {seed}: " + "; ".join(bad))
        rec = {"policy": st["policy"], "lambda": st["lambda"], "dshot": st["dshot"],
               "test_cov": cov, "test_risk": risk, "test_cost": cost}
        if not regression_only:
            rec["class"] = classwise(acc, pred, yt)
        row["by_budget"][str(B)] = rec
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed}: " + "; ".join(bad))
    return row


def _mean(v):
    return float(np.mean(v)) if len(v) else None


def summarise(rows: list) -> dict:
    out = {"n_seeds": len(rows),
           "positive_share_test": {"mean": _mean([r["positive_share_test"] for r in rows]),
                                   "min": float(min(r["positive_share_test"] for r in rows)),
                                   "max": float(max(r["positive_share_test"] for r in rows))},
           "by_budget": {}}
    for B in BUDGETS:
        dep = [r["by_budget"][str(B)] for r in rows if r["by_budget"][str(B)] is not None]
        b = {"deployed_seeds": len(dep),
             "undeployed_seeds": [r["seed"] for r in rows if r["by_budget"][str(B)] is None],
             "overall_coverage_mean": _mean([x["test_cov"] for x in dep]),
             "overall_risk_mean": _mean([x["test_risk"] for x in dep if x["test_risk"] is not None]),
             "n_seeds_overall_risk_defined": int(sum(x["test_risk"] is not None for x in dep)),
             "class": {}}
        for c in ("0", "1"):
            covs = [x["class"][c]["coverage"] for x in dep if x["class"][c]["coverage"] is not None]
            errs = [x["class"][c]["error_rate_accepted"] for x in dep if x["class"][c]["error_rate_accepted"] is not None]
            b["class"][c] = {"coverage_mean": _mean(covs), "n_seeds_coverage": len(covs),
                             "error_rate_accepted_mean": _mean(errs), "n_seeds_error_rate_defined": len(errs),
                             "pooled_accepted": int(sum(x["class"][c]["n_accepted"] for x in dep)),
                             "pooled_errors_accepted": int(sum(x["class"][c]["n_errors_accepted"] for x in dep))}
        out["by_budget"][str(B)] = b
    r = out["by_budget"][str(RULE_BUDGET)]
    out["wording_rule_numbers_B256"] = {
        "minority_class": MINORITY,
        "minority_coverage_mean": r["class"][str(MINORITY)]["coverage_mean"],
        "minority_error_rate_accepted_mean": r["class"][str(MINORITY)]["error_rate_accepted_mean"],
        "overall_coverage_mean": r["overall_coverage_mean"], "overall_risk_mean": r["overall_risk_mean"],
        "deployed_seeds": r["deployed_seeds"],
        "note": "seed means; certification is on the overall selective risk, not a class-wise guarantee"}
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
    ap = argparse.ArgumentParser(description="S14: class-wise coverage and error rate (descriptive)")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--label", default=None, help="writes cc_s14_classwise_<tag>_<label>.json")
    ap.add_argument("--results-dir", default=str(RESULTS), help="where dumps and the stored A1 file are read")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--dry-run", action="store_true",
                    help="overall coverage / risk / cost regression only; no output, no class-wise value printed")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    rd, od = Path(a.results_dir), Path(a.out_dir)
    out_path = od / (f"cc_s14_classwise_{a.tag}" + (f"_{a.label}" if a.label else "") + ".json")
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
    print(f"S14 [{a.tag}] seeds {seeds[0]}..{seeds[-1]} | budgets {BUDGETS} | "
          f"{'DRY RUN: overall regression only' if a.dry_run else 'class-wise values'} | "
          f"threads={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    t0 = time.time()
    rows = []
    for s in seeds:
        d = np.load(files[s])
        if int(d["seed"]) != s:
            raise SystemExit(f"seed field {int(d['seed'])} differs from file name {files[s].name}")
        rows.append(analyse_seed(d, stored[s], regression_only=a.dry_run))
        print(f"  seed {s:2d}: overall test coverage, risk and cost equal {a1_path.name} (exact) "
              f"({time.time() - t0:.0f}s)", flush=True)
    print(f"regression PASS: {len(rows)} seeds x {len(BUDGETS)} budgets", flush=True)
    if a.dry_run:
        print("dry run: no output written")
        return None
    summary = summarise(rows)
    out = {"config": {"tag": a.tag, "dataset": DATASET[a.tag], "plan": PLAN, "seeds": seeds,
                      "procedure": "A1 primary: lambda-descending fixed sequence, delta/18 per chain, joint grid",
                      "budgets": BUDGETS, "rule_budget": RULE_BUDGET, "minority_class": MINORITY,
                      "deployed_configuration_source": f"{a1_path.name} per_seed[].procedures.primary.by_budget",
                      "test_stream": "fresh default_rng(2000+seed)",
                      "definitions": {"coverage_c": "accepted share among test inputs with true label c",
                                      "error_rate_accepted_c": "wrong predicted labels among accepted test inputs "
                                                               "with true label c (undefined if none accepted)",
                                      "seed_means": "over deployed seeds; error-rate means over the deployed seeds "
                                                    "where that class has >= 1 accepted input"},
                      "note": "certification is on the overall selective risk; class-wise values carry no guarantee"},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "command_line": [Path(sys.executable).name] + sys.argv,
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "modules": module_hashes(),
                          "dumps_sha256": {files[s].name: sha256_file(files[s]) for s in seeds},
                          "stored_a1_sha256": {a1_path.name: sha256_file(a1_path)},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": {"compared": "overall test_cov, test_risk and test_cost of the recomputed test decisions vs "
                                      "the stored primary by_budget at B = 256 and 1024, exact",
                          "result": "PASS (run aborts without output otherwise)"},
           "summary": summary, "per_seed": rows}
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    od.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(out_path)
    w = summary["wording_rule_numbers_B256"]
    print(f"  B=256: minority coverage {w['minority_coverage_mean']}, minority error {w['minority_error_rate_accepted_mean']}, "
          f"overall coverage {w['overall_coverage_mean']}, overall risk {w['overall_risk_mean']}")
    print(f"wrote {out_path}")
    return out


if __name__ == "__main__":
    main()
