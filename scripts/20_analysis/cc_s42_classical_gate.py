# -*- coding: utf-8 -*-
"""S42 - certified deferral gate on the classical baselines (logistic regression, RBF SVM), stored probabilities only.

Plan:  docs/03_protocols/07_classical_gate_plan_v01.md (its SHA-256 is checked at the start of a real run; the run is
       refused when it differs, or when no audit document is given with --audit-doc)

Question (plan section 1). If the deferral gate of the paper is applied to a classical classifier trained on the same
features, splits and seeds as the VQC, at the VQC's per-seed risk target, what does the same learn-then-test
certification deploy? The classical score is computed once and exactly, so there are no shots (cost 0) and the
shot-faithfulness guarantee does not apply; only the selective-risk certificate is involved.

Inputs (read only; nothing is trained, no torch / pennylane import):
  results/instances/cc_<tag>_seed<s>.npz   p_logreg_cal/test, p_svm_cal/test (n x 2 class probabilities written by the
                                           training runners from cc_core.classical_baselines(split, seed,
                                           class_weight=False): LogisticRegression(max_iter=4000).predict_proba and
                                           SVC(probability=True).predict_proba, i.e. Platt scaling inside scikit-learn),
                                           y_cal/test, and p_exact_dev / y_dev for the VQC's target
  results/cc_a1_fixed_sequence_<tag>.json  per_seed[].alpha, the stored VQC target (gate G0)
  results/cc_<tag>.json                    stored classical test accuracy of the training run (gate G2)
  results/cc_compare_cw_ts.json            stored classical gate of the base deployment, q12_ts and sb_ts (gate G1)

Definitions (plan section 3), all taken from existing code:
  score     Delta = top-1 minus top-2 class probability (cc_compare_cw.margin; |2 p_1 - 1| for two classes)
  label     argmax of the class probabilities (as the training runner and cc_compare_cw)
  target    alpha = 0.8 x development full-coverage error of the VQC of the same seed (A1.alpha_from_dev)
  grids     joint20 = cc_risk_control.LAMBDA_GRID (20 thresholds in [0.02, 0.60], the joint grid of the paper);
            comparison28 = cc_e2_heterogeneity.LAMBDA_GRID (28 thresholds in [0.02, 0.95], the comparison grid)
  rules     gt: accept iff Delta > lambda (the acceptance rule of the paper; primary);
            ge: accept iff Delta >= lambda (the rule of the stored analysis cc_compare_cw; replication)
  p-value   A1.binom_pvalues(k, m, alpha) on the calibration split (P = F_Bin(k; m, alpha), 1 when m = 0)
  procedures on the single chain of thresholds (one model has one chain, no interval budget):
            fs_d1  fixed sequence, lambda descending, level delta      (A1.fixed_sequence_reject, A1.primary_order)
            fs_d3  fixed sequence, lambda descending, level delta / 3
            bonf   Bonferroni, level delta / H, H = number of thresholds (A1.single_config_reject)
  deployment  the certified threshold with the highest calibration coverage; ties go to the smaller threshold

Gates (plan section 6); any failure stops the run and no output is written:
  G3  inputs: keys, shapes, finite values, rows summing to one, seeds 0..19, pinned SHA-256 of the stored inputs
  G0  alpha recomputed from the dump equals the stored A1 value of the same seed
  G2  classical test accuracy from the dump equals the stored training record
  G1  replication (q12_ts, sb_ts): grid joint20, rule ge, Bonferroni delta/20 reproduces every per-seed lr_cov and
      svm_cov of results/cc_compare_cw_ts.json, and the means and certified counts printed in
      docs/02_evidence/24_main_analyses_rerun_ts_v01.md section 4.2. MAGIC has no stored classical gate (not applicable).

Usage:
  real run   python -B cc_s42_classical_gate.py --tags q12_ts sb_ts mg_ts --out-dir <results dir> --audit-doc <audit.md>
  smoke run  python -B cc_s42_classical_gate.py --smoke --out-dir <scratch dir>     (never inside the results folder;
             gates and schema are printed, the new numbers are written to the scratch file only and not printed)
  hashes     python -B cc_s42_classical_gate.py --print-input-hashes
Output: <out-dir>/cc_s42_classical_gate_<tag>.json (exclusive create; an existing file is never overwritten).
CPU only, numpy / scipy, one BLAS thread.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS_DEFAULT = Path(os.environ.get("QS_RESULTS_DIR") or (ROOT / "results"))
sys.path.insert(0, str(HERE))
import cc_risk_control as RC  # noqa: E402  (LAMBDA_GRID, DELTA_FWER)
import cc_a1_fixed_sequence as A1  # noqa: E402  (binom_pvalues, fixed_sequence_reject, single_config_reject, ...)
import cc_e2_heterogeneity as E2  # noqa: E402  (LAMBDA_GRID of the comparison grid)
import cc_compare_cw as CW  # noqa: E402  (margin: the score of the stored classical gate)

ANALYSIS = "S42"
PLAN_REL = "docs/03_protocols/07_classical_gate_plan_v01.md"
PLAN_SHA256 = "159636a2eb39d4a54215339d842c78f5f16125f9c008529fbc5f638e013d458a"
SCRIPT_REL = "scripts/20_analysis/cc_s42_classical_gate.py"

TAGS = {"q12_ts": "Credit Card", "sb_ts": "Spambase", "mg_ts": "MAGIC"}
SEEDS = list(range(20))
MODELS = ("logreg", "svm")                                  # dump keys p_<model>_cal / p_<model>_test
RECORD_NAME = {"logreg": "logreg", "svm": "svm_rbf"}        # names in results/cc_<tag>.json
STORED_COL = {"logreg": "lr_cov", "svm": "svm_cov"}         # columns of results/cc_compare_cw_ts.json
DELTA = float(RC.DELTA_FWER)                                # 0.1
GRIDS = {"joint20": np.asarray(RC.LAMBDA_GRID, dtype=float),
         "comparison28": np.asarray(E2.LAMBDA_GRID, dtype=float)}
PROCS = ("fs_d1", "fs_d3", "bonf")
RULES = ("gt", "ge")
PRIMARY = {"grid": "joint20", "rule": "gt", "proc": "fs_d1"}
REPLICATION = {"grid": "joint20", "rule": "ge", "proc": "bonf"}
REPLICATION_FILE = "cc_compare_cw_ts.json"
TOL = 1e-12
ROW_SUM_TOL = 1e-9
REQUIRED_KEYS = ("seed", "y_cal", "y_test", "y_dev", "p_exact_dev",
                 "p_logreg_cal", "p_logreg_test", "p_svm_cal", "p_svm_test")

# Values printed in docs/02_evidence/24_main_analyses_rerun_ts_v01.md section 4.2 (new models, "after" columns):
# mean test coverage over the certified seeds, number of certified seeds, mean with uncertified seeds counted as 0.
DOC24 = {"q12_ts": {"logreg": {"mean_certified": 0.7951, "n_certified": 19, "mean_zero_filled": 0.7553},
                    "svm": {"mean_certified": 0.8490, "n_certified": 8, "mean_zero_filled": 0.3396}},
         "sb_ts": {"logreg": {"mean_certified": 0.8890, "n_certified": 20, "mean_zero_filled": None},
                   "svm": {"mean_certified": 0.9633, "n_certified": 20, "mean_zero_filled": None}}}
DOC24_HALF_UNIT = 0.5e-4

# Pinned SHA-256 of the stored inputs (plan section 2). "dumps" is the digest of the lines "<file name>:<sha256>" of the
# 20 dumps of a tag, sorted by file name and joined by "\n".
INPUT_SHA256 = {
    "q12_ts": {"dumps": "9f960d2601cefa2171e7f37bbc59da3f5da190813557a3e22948055bd584d132",
               "cc_a1_fixed_sequence_q12_ts.json": "955566e88ecf10482ff7137ad933800639db7710b0f1ed297f34bfb67990fc90",
               "cc_q12_ts.json": "b153052d8e8808627804fd34e59fd0e2062186c8f01b6c5c8620e431dd573892"},
    "sb_ts": {"dumps": "e0961299763b9343057f94060746ba850b2a5a7ac49ff9f03ce0836236a32c97",
              "cc_a1_fixed_sequence_sb_ts.json": "71d5990b282badd4900b1bcf12d34d6236476151aaa8785a3f585a4fba398a8f",
              "cc_sb_ts.json": "59f2d558041193e6767815b46af3d3cf78698b68b0d38806953d9d3f3d563d82"},
    "mg_ts": {"dumps": "08828d2a25089cb590606f4a98939ccb4c01990ae3e51e986cab35a9baa15e1f",
              "cc_a1_fixed_sequence_mg_ts.json": "e00416a80fac98674cea893b43315447afc0fab50c5a94ff5a41af1b5af6f040",
              "cc_mg_ts.json": "9a72e37c2342f22614ec52a09c77ab1eabd00557bfaaac7e4fd05b1fe0b58c15"},
    "cc_compare_cw_ts.json": "820206957db5d8aefa8f8f59a78f12ef5b512eed2e3dae63620bcf4e7d37dad7",
}

assert DELTA == 0.1
assert len(GRIDS["joint20"]) == 20 and len(GRIDS["comparison28"]) == 28
assert abs(GRIDS["joint20"][0] - 0.02) < TOL and abs(GRIDS["joint20"][-1] - 0.60) < TOL
assert abs(GRIDS["comparison28"][0] - 0.02) < TOL and abs(GRIDS["comparison28"][-1] - 0.95) < TOL
assert all(np.all(np.diff(g) > 0) for g in GRIDS.values())            # ascending, so "first maximum" = smaller lambda
assert A1.ALPHA_SCALE == 0.8


# ------------------------------------------------------------------------------------------------- small helpers
def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump_files(results_dir: Path, tag: str) -> dict:
    pat = re.compile(rf"^cc_{re.escape(tag)}_seed(\d+)\.npz$")
    out = {}
    for f in (results_dir / "instances").glob(f"cc_{tag}_seed*.npz"):
        mm = pat.match(f.name)
        if mm:
            out[int(mm.group(1))] = f
    return out


def dumps_digest(files: dict) -> dict:
    lines = [f"{files[s].name}:{sha256_file(files[s])}" for s in sorted(files)]
    lines.sort()
    return {"digest": hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(), "files": lines}


def input_hashes(results_dir: Path, tag: str) -> dict:
    return {"dumps": dumps_digest(dump_files(results_dir, tag))["digest"],
            f"cc_a1_fixed_sequence_{tag}.json": sha256_file(results_dir / f"cc_a1_fixed_sequence_{tag}.json"),
            f"cc_{tag}.json": sha256_file(results_dir / f"cc_{tag}.json")}


def t_summary(x) -> dict:
    """Mean, sd (ddof = 1) and 95% t interval, as cc_s6_early_deferral.t_interval."""
    x = np.asarray(list(x), dtype=float)
    n = int(len(x))
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95_t": None, "df": None}
    m = float(x.mean())
    if n < 2:
        return {"n": n, "mean": m, "sd": None, "ci95_t": None, "df": n - 1}
    sd = float(x.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "ci95_t": [m - h, m + h], "df": n - 1}


def write_exclusive(path: Path, obj) -> None:
    text = json.dumps(obj, indent=1, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        raise SystemExit(f"REFUSED: output {path} already exists (results are never overwritten)")


def module_hashes() -> dict:
    out = {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve().parent == HERE:
            out[Path(f).name] = sha256_file(f)
    out[Path(__file__).name] = sha256_file(__file__)
    return dict(sorted(out.items()))


def training_rows(record: dict) -> dict:
    """Per-seed rows of the merged training record results/cc_<tag>.json, keyed by seed."""
    for v in record.values():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "classical" in v[0] and "seed" in v[0]:
            return {int(r["seed"]): r for r in v}
    raise SystemExit("REFUSED: no per-seed list with a 'classical' block in the training record")


# ------------------------------------------------------------------------------------------------- the gate
def levels(n_thresholds: int) -> dict:
    return {"fs_d1": DELTA, "fs_d3": DELTA / 3.0, "bonf": DELTA / n_thresholds}


def certify(p_row, grid, proc: str):
    """Certified thresholds of one chain. Reuses the pure testing functions of A1."""
    p = np.asarray(p_row, dtype=float)[None, :]
    lv = levels(len(grid))[proc]
    if proc == "bonf":
        return A1.single_config_reject(p, lv)[0], lv
    order = A1.primary_order(grid, n_chains=1)                  # lambda descending
    return A1.fixed_sequence_reject(p, order, lv)[0], lv


def accept(margin, lam: float, rule: str):
    return margin > lam if rule == "gt" else margin >= lam


def gate_one(mc, ec, mt, et, alpha: float, grid, rule: str) -> dict:
    """One model, one grid, one acceptance rule: calibration counts, p-values, the three procedures, test deployment."""
    acc_c = np.stack([accept(mc, float(lam), rule) for lam in grid])            # [H, n_cal]
    m = acc_c.sum(1).astype(np.int64)
    k = (acc_c & ec[None, :]).sum(1).astype(np.int64)
    p = A1.binom_pvalues(k, m, alpha)
    out = {"cal_m": [int(v) for v in m], "cal_k": [int(v) for v in k], "cal_p": [float(v) for v in p],
           "procedures": {}}
    top = int(np.argmax(grid))
    for proc in PROCS:
        cert, lv = certify(p, grid, proc)
        idx = [int(h) for h in np.flatnonzero(cert)]
        rec = {"level": float(lv), "n_certified": len(idx), "certified": bool(idx),
               "certified_lambdas": [float(grid[h]) for h in idx]}
        if proc != "bonf":
            rec["top_m"] = int(m[top])
            rec["top_p"] = float(p[top])
            rec["blocked_at_top"] = bool(not cert[top])
        if idx:
            best = max(idx, key=lambda h: int(m[h]))             # idx ascending: first maximum = smaller lambda
            lam = float(grid[best])
            a_t = accept(mt, lam, rule)
            n_acc = int(a_t.sum())
            n_err = int(et[a_t].sum())
            risk = (n_err / n_acc) if n_acc else None
            rec["deploy"] = {"lambda": lam, "lambda_index": int(best),
                             "cal_cov": float(m[best] / len(mc)),
                             "cal_risk": (float(k[best] / m[best]) if m[best] else None),
                             "cal_p": float(p[best]),
                             "test_cov": float(n_acc / len(mt)), "test_risk": risk,
                             "test_n_accepted": n_acc, "test_n_errors": n_err,
                             "risk_minus_alpha": (None if risk is None else float(risk - alpha)),
                             "above_target": bool(risk is not None and risk > alpha)}
        else:
            rec["deploy"] = None
        out["procedures"][proc] = rec
    return out


def analyse_seed(d, seed: int, stored_alpha: float) -> dict:
    yc = np.asarray(d["y_cal"]).astype(int)
    yt = np.asarray(d["y_test"]).astype(int)
    alpha = A1.alpha_from_dev(d)
    row = {"seed": int(seed), "alpha": float(alpha), "alpha_stored_a1": float(stored_alpha),
           "n_cal": int(len(yc)), "n_test": int(len(yt)), "models": {}}
    for model in MODELS:
        pc = np.asarray(d[f"p_{model}_cal"], dtype=float)
        pt = np.asarray(d[f"p_{model}_test"], dtype=float)
        mc, mt = CW.margin(pc), CW.margin(pt)
        ec, et = (pc.argmax(1) != yc), (pt.argmax(1) != yt)
        rec = {"test_acc": float(1.0 - et.mean()), "cal_acc": float(1.0 - ec.mean()),
               "test_error": float(et.mean()), "cal_error": float(ec.mean()), "grids": {}}
        for gname, grid in GRIDS.items():
            by_rule = {rule: gate_one(mc, ec, mt, et, alpha, grid, rule) for rule in RULES}
            ties_c = int(np.isin(mc, grid).sum())
            ties_t = int(np.isin(mt, grid).sum())
            agree = all(np.array_equal(accept(mc, float(lam), "gt"), accept(mc, float(lam), "ge"))
                        and np.array_equal(accept(mt, float(lam), "gt"), accept(mt, float(lam), "ge"))
                        for lam in grid)
            by_rule["ties"] = {"n_cal_scores_equal_to_a_threshold": ties_c,
                               "n_test_scores_equal_to_a_threshold": ties_t,
                               "rules_gt_ge_accept_the_same_inputs": bool(agree)}
            rec["grids"][gname] = by_rule
        row["models"][model] = rec
    return row


# ------------------------------------------------------------------------------------------------- checks
def check_inputs(d, seed: int, fname: str) -> list:
    bad = []
    for key in REQUIRED_KEYS:
        if key not in d.files:
            bad.append(f"{fname}: key {key} missing")
    if bad:
        return bad
    if int(d["seed"]) != seed:
        bad.append(f"{fname}: stored seed {int(d['seed'])} differs from the file name")
    for split in ("cal", "test"):
        y = np.asarray(d[f"y_{split}"])
        if not set(np.unique(y).tolist()) <= {0, 1}:
            bad.append(f"{fname}: y_{split} has labels outside {{0, 1}}")
        for model in MODELS:
            p = np.asarray(d[f"p_{model}_{split}"], dtype=float)
            if p.ndim != 2 or p.shape != (len(y), 2):
                bad.append(f"{fname}: p_{model}_{split} shape {p.shape} against {len(y)} labels")
                continue
            if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
                bad.append(f"{fname}: p_{model}_{split} has values outside [0, 1]")
            if np.max(np.abs(p.sum(1) - 1.0)) > ROW_SUM_TOL:
                bad.append(f"{fname}: p_{model}_{split} rows do not sum to one")
    pd_, yd = np.asarray(d["p_exact_dev"]), np.asarray(d["y_dev"])
    if pd_.ndim != 2 or pd_.shape != (len(yd), 2):
        bad.append(f"{fname}: p_exact_dev shape {pd_.shape} against {len(yd)} labels")
    return bad


def replication_gate(tag: str, rows: list, results_dir: Path) -> dict:
    """G1: joint20, rule ge, Bonferroni delta/20 against results/cc_compare_cw_ts.json and the values of document 24."""
    if tag not in DOC24:
        return {"applicable": False, "pass": True,
                "reason": f"{REPLICATION_FILE} holds no classical gate for {tag}"}
    path = results_dir / REPLICATION_FILE
    stored = {int(r["seed"]): r for r in json.loads(path.read_text(encoding="utf-8"))[tag]["theorem1"]}
    g, rule, proc = REPLICATION["grid"], REPLICATION["rule"], REPLICATION["proc"]
    bad, models = [], {}
    if sha256_file(path) != INPUT_SHA256[REPLICATION_FILE]:
        bad.append(f"SHA-256 of {REPLICATION_FILE} differs from the pinned value")
    if sorted(stored) != [r["seed"] for r in rows]:
        bad.append("seed sets differ")
    for model in MODELS:
        mine, theirs = [], []
        for r in rows:
            s = stored.get(r["seed"])
            if s is None:
                continue
            if abs(float(s["alpha"]) - r["alpha"]) > TOL:
                bad.append(f"seed {r['seed']}: alpha {r['alpha']!r} against stored {s['alpha']!r}")
            dep = r["models"][model]["grids"][g][rule]["procedures"][proc]["deploy"]
            a = float("nan") if dep is None else float(dep["test_cov"])
            b = float(s[STORED_COL[model]])
            mine.append(a)
            theirs.append(b)
            if (a != a) != (b != b) or (a == a and abs(a - b) > TOL):
                bad.append(f"seed {r['seed']} {model}: test coverage {a!r} against stored {b!r}")
        mine, theirs = np.asarray(mine, dtype=float), np.asarray(theirs, dtype=float)
        n_cert = int(np.isfinite(mine).sum())
        mean_c = float(np.nanmean(mine)) if n_cert else None
        mean_z = float(np.where(np.isfinite(mine), mine, 0.0).mean())
        doc = DOC24[tag][model]
        if n_cert != doc["n_certified"]:
            bad.append(f"{model}: {n_cert} certified seeds against {doc['n_certified']} in document 24")
        if mean_c is None or abs(mean_c - doc["mean_certified"]) > DOC24_HALF_UNIT + TOL:
            bad.append(f"{model}: mean over certified seeds {mean_c!r} against {doc['mean_certified']} in document 24")
        if doc["mean_zero_filled"] is not None and abs(mean_z - doc["mean_zero_filled"]) > DOC24_HALF_UNIT + TOL:
            bad.append(f"{model}: zero-filled mean {mean_z!r} against {doc['mean_zero_filled']} in document 24")
        models[model] = {"n_certified": n_cert, "mean_certified": mean_c, "mean_zero_filled": mean_z,
                         "stored_n_certified": int(np.isfinite(theirs).sum()),
                         "stored_mean_certified": float(np.nanmean(theirs)),
                         "document24": doc,
                         "max_abs_diff_per_seed": float(np.nanmax(np.abs(mine - theirs))) if n_cert else None}
    return {"applicable": True, "pass": not bad, "stored": REPLICATION_FILE,
            "stored_sha256": sha256_file(path), "conditions": dict(REPLICATION, level="delta/20", target="VQC alpha"),
            "models": models, "mismatches": bad}


def summarise(rows: list) -> dict:
    out = {}
    for model in MODELS:
        out[model] = {"test_acc": t_summary(r["models"][model]["test_acc"] for r in rows), "grids": {}}
        for gname in GRIDS:
            out[model]["grids"][gname] = {}
            for rule in RULES:
                cell = {}
                for proc in PROCS:
                    recs = [(r, r["models"][model]["grids"][gname][rule]["procedures"][proc]) for r in rows]
                    cert = [x["deploy"] for _, x in recs if x["deploy"] is not None]
                    risks = [dp["test_risk"] for dp in cert if dp["test_risk"] is not None]
                    lams = [dp["lambda"] for dp in cert]
                    n_acc = sum(dp["test_n_accepted"] for dp in cert)
                    n_err = sum(dp["test_n_errors"] for dp in cert)
                    c = {"level": recs[0][1]["level"], "n_seeds": len(recs), "n_certified": len(cert),
                         "certified_seeds": [r["seed"] for r, x in recs if x["deploy"] is not None],
                         "n_above_target": int(sum(dp["above_target"] for dp in cert)),
                         "seeds_above_target": [r["seed"] for r, x in recs
                                                if x["deploy"] is not None and x["deploy"]["above_target"]],
                         "max_risk_minus_alpha": (max(dp["risk_minus_alpha"] for dp in cert
                                                      if dp["risk_minus_alpha"] is not None) if risks else None),
                         "test_cov_certified": t_summary(dp["test_cov"] for dp in cert),
                         "test_cov_zero_filled": t_summary((x["deploy"]["test_cov"] if x["deploy"] is not None else 0.0)
                                                           for _, x in recs),
                         "test_risk_certified": t_summary(risks),
                         "pooled_test_risk": (n_err / n_acc if n_acc else None),
                         "cal_cov_certified": t_summary(dp["cal_cov"] for dp in cert),
                         "lambda_certified": ({"mean": float(np.mean(lams)), "median": float(np.median(lams)),
                                               "min": float(np.min(lams)), "max": float(np.max(lams))}
                                              if lams else None)}
                    if proc != "bonf":
                        c["n_blocked_at_top"] = int(sum(x["blocked_at_top"] for _, x in recs))
                    cell[proc] = c
                out[model]["grids"][gname][rule] = cell
            ties = [r["models"][model]["grids"][gname]["ties"] for r in rows]
            out[model]["grids"][gname]["ties"] = {
                "n_cal_scores_equal_to_a_threshold": int(sum(t["n_cal_scores_equal_to_a_threshold"] for t in ties)),
                "n_test_scores_equal_to_a_threshold": int(sum(t["n_test_scores_equal_to_a_threshold"] for t in ties)),
                "seeds_where_gt_and_ge_differ": [r["seed"] for r, t in zip(rows, ties)
                                                 if not t["rules_gt_ge_accept_the_same_inputs"]]}
    out["alpha"] = t_summary(r["alpha"] for r in rows)
    return out


def schema_report(obj: dict) -> dict:
    """Completeness of one output object (used by the smoke run; no result value is reported)."""
    bad = []
    for key in ("config", "provenance", "gates", "summary", "per_seed"):
        if key not in obj:
            bad.append(f"top-level key {key} missing")
    rows = obj.get("per_seed", [])
    if [r.get("seed") for r in rows] != SEEDS:
        bad.append("per_seed does not list seeds 0..19 in order")
    n_cells = 0
    for r in rows:
        for model in MODELS:
            for gname, grid in GRIDS.items():
                gg = r["models"][model]["grids"][gname]
                if "ties" not in gg:
                    bad.append(f"seed {r['seed']} {model} {gname}: ties missing")
                for rule in RULES:
                    cell = gg[rule]
                    if not (len(cell["cal_m"]) == len(cell["cal_k"]) == len(cell["cal_p"]) == len(grid)):
                        bad.append(f"seed {r['seed']} {model} {gname} {rule}: calibration arrays of the wrong length")
                    for proc in PROCS:
                        rec = cell["procedures"].get(proc)
                        if rec is None or "deploy" not in rec or rec["certified"] != (rec["deploy"] is not None):
                            bad.append(f"seed {r['seed']} {model} {gname} {rule} {proc}: record incomplete")
                        n_cells += 1
    for model in MODELS:
        for gname in GRIDS:
            for rule in RULES:
                for proc in PROCS:
                    c = obj["summary"][model]["grids"][gname][rule][proc]
                    for key in ("n_seeds", "n_certified", "n_above_target", "test_cov_certified",
                                "test_cov_zero_filled", "test_risk_certified", "lambda_certified"):
                        if key not in c:
                            bad.append(f"summary {model} {gname} {rule} {proc}: {key} missing")
                    if c["n_seeds"] != len(SEEDS):
                        bad.append(f"summary {model} {gname} {rule} {proc}: n_seeds {c['n_seeds']}")
    return {"complete": not bad, "n_per_seed_cells": n_cells,
            "expected_per_seed_cells": len(SEEDS) * len(MODELS) * len(GRIDS) * len(RULES) * len(PROCS),
            "problems": bad}


# ------------------------------------------------------------------------------------------------- driver
def run_tag(tag: str, results_dir: Path, smoke: bool) -> dict:
    files = dump_files(results_dir, tag)
    g3 = []
    if sorted(files) != SEEDS:
        g3.append(f"dump seeds {sorted(files)} differ from 0..19")
    hashes = input_hashes(results_dir, tag)
    pinned = INPUT_SHA256.get(tag)
    pin_ok = bool(pinned is not None and pinned == hashes)
    if not pin_ok:
        g3.append("SHA-256 of the stored inputs differs from the pinned values (INPUT_SHA256)")
    a1 = json.loads((results_dir / f"cc_a1_fixed_sequence_{tag}.json").read_text(encoding="utf-8"))
    a1_alpha = {int(r["seed"]): float(r["alpha"]) for r in a1["per_seed"]}
    train = training_rows(json.loads((results_dir / f"cc_{tag}.json").read_text(encoding="utf-8")))

    rows, g0, g2 = [], [], []
    for seed in SEEDS:
        if seed not in files:
            continue
        d = np.load(files[seed])
        bad = check_inputs(d, seed, files[seed].name)
        if bad:
            g3.extend(bad)
            continue
        if seed not in a1_alpha:
            g0.append(f"seed {seed}: no stored alpha in cc_a1_fixed_sequence_{tag}.json")
            continue
        row = analyse_seed(d, seed, a1_alpha[seed])
        if abs(row["alpha"] - a1_alpha[seed]) > TOL:
            g0.append(f"seed {seed}: alpha {row['alpha']!r} against stored {a1_alpha[seed]!r}")
        for model in MODELS:
            st = train.get(seed, {}).get("classical", {}).get(RECORD_NAME[model], {}).get("test_acc")
            if st is None or abs(float(st) - row["models"][model]["test_acc"]) > TOL:
                g2.append(f"seed {seed} {model}: test accuracy {row['models'][model]['test_acc']!r} "
                          f"against the training record {st!r}")
        rows.append(row)

    gates = {"G3_inputs": {"pass": not g3, "pinned_sha256_match": pin_ok, "sha256": hashes, "problems": g3},
             "G0_alpha": {"pass": not g0 and len(rows) == len(SEEDS),
                          "source": f"cc_a1_fixed_sequence_{tag}.json per_seed[].alpha", "mismatches": g0},
             "G2_accuracy": {"pass": not g2 and len(rows) == len(SEEDS),
                             "source": f"cc_{tag}.json classical.<model>.test_acc", "mismatches": g2}}
    gates["G1_replication"] = (replication_gate(tag, rows, results_dir) if len(rows) == len(SEEDS)
                               else {"applicable": tag in DOC24, "pass": False, "mismatches": ["seeds missing"]})
    gates["all_pass"] = bool(all(gates[k]["pass"] for k in ("G3_inputs", "G0_alpha", "G2_accuracy", "G1_replication")))

    plan_sha = sha256_file(ROOT / PLAN_REL) if (ROOT / PLAN_REL).exists() else None
    obj = {
        "config": {
            "analysis": ANALYSIS, "tag": tag, "task": TAGS[tag], "seeds": SEEDS, "models": list(MODELS),
            "smoke": bool(smoke), "delta": DELTA, "alpha_rule": "0.8 x development full-coverage error of the VQC "
            "of the same seed (A1.alpha_from_dev); equal to the stored A1 value (gate G0)",
            "score": "top-1 minus top-2 class probability (cc_compare_cw.margin)", "label": "argmax",
            "grids": {g: [float(x) for x in grid] for g, grid in GRIDS.items()},
            "rules": {"gt": "accept iff score > lambda (primary)", "ge": "accept iff score >= lambda (replication)"},
            "procedures": {"fs_d1": "fixed sequence, lambda descending, level delta",
                           "fs_d3": "fixed sequence, lambda descending, level delta/3",
                           "bonf": "Bonferroni, level delta / number of thresholds"},
            "levels": {g: levels(len(grid)) for g, grid in GRIDS.items()},
            "deployment": "certified threshold with the highest calibration coverage; ties to the smaller threshold",
            "primary": PRIMARY, "replication": REPLICATION,
            "shots": "none: the classical score is exact, cost 0, shot faithfulness not applicable",
            "own_target": {"available": False,
                           "reason": "the dumps hold no development-split probabilities of the classical models"},
            "vqc_reference": "not recomputed here; see the plan, section 8, for the stored tables"},
        "provenance": {"script": SCRIPT_REL, "plan": PLAN_REL, "plan_sha256": plan_sha,
                       "plan_sha256_expected": PLAN_SHA256, "plan_match": bool(plan_sha == PLAN_SHA256),
                       "created": _dt.datetime.now().isoformat(timespec="seconds"),
                       "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                       "modules_sha256": module_hashes(),
                       "dump_files": dumps_digest(files)["files"]},
        "gates": gates,
        "summary": summarise(rows) if len(rows) == len(SEEDS) else None,
        "per_seed": rows}
    return obj


def print_gates(tag: str, gates: dict) -> None:
    print(f"[{tag}] G3 inputs: {'PASS' if gates['G3_inputs']['pass'] else 'FAIL'}   "
          f"G0 alpha: {'PASS' if gates['G0_alpha']['pass'] else 'FAIL'}   "
          f"G2 accuracy: {'PASS' if gates['G2_accuracy']['pass'] else 'FAIL'}   "
          f"G1 replication: "
          f"{('PASS' if gates['G1_replication']['pass'] else 'FAIL') if gates['G1_replication'].get('applicable') else 'not applicable'}")
    for key in ("G3_inputs", "G0_alpha", "G2_accuracy", "G1_replication"):
        for msg in (gates[key].get("problems") or gates[key].get("mismatches") or [])[:10]:
            print(f"      {key}: {msg}")
    g1 = gates["G1_replication"]
    if g1.get("applicable") and "models" in g1:
        for model, v in g1["models"].items():
            doc = v["document24"]
            mc = "None" if v["mean_certified"] is None else f"{v['mean_certified']:.4f}"
            print(f"      replication {model}: reproduced {mc} ({v['n_certified']}/20), zero-filled "
                  f"{v['mean_zero_filled']:.4f} | stored file {v['stored_mean_certified']:.4f} "
                  f"({v['stored_n_certified']}/20) | document 24 {doc['mean_certified']:.4f} ({doc['n_certified']}/20)"
                  f"{'' if doc['mean_zero_filled'] is None else ', zero-filled %.4f' % doc['mean_zero_filled']}"
                  f" | max per-seed difference {v['max_abs_diff_per_seed']}")


def print_summary(tag: str, summary: dict) -> None:
    for model in MODELS:
        for gname in GRIDS:
            for proc in PROCS:
                c = summary[model]["grids"][gname]["gt"][proc]
                cc, cz, rk = c["test_cov_certified"], c["test_cov_zero_filled"], c["test_risk_certified"]
                f = lambda v: "   n/a" if v is None else f"{v:.4f}"   # noqa: E731
                print(f"  [{tag}] {model:<6} {gname:<12} {proc:<5} certified {c['n_certified']:>2}/20  above target "
                      f"{c['n_above_target']:>2}  coverage {f(cc['mean'])} (zero-filled {f(cz['mean'])})  "
                      f"risk {f(rk['mean'])}")


def main():
    ap = argparse.ArgumentParser(description="S42: certified deferral gate on the stored classical baselines")
    ap.add_argument("--tags", nargs="+", default=list(TAGS), choices=sorted(TAGS))
    ap.add_argument("--results-dir", default=str(RESULTS_DEFAULT), help="stored results and results/instances")
    ap.add_argument("--out-dir", default=None, help="where cc_s42_classical_gate_<tag>.json is written")
    ap.add_argument("--smoke", action="store_true",
                    help="gates and schema only; output goes to --out-dir, which must not be the results folder")
    ap.add_argument("--audit-doc", default=None, help="audit document of the plan (required for a real run)")
    ap.add_argument("--print-input-hashes", action="store_true", help="print the SHA-256 of the stored inputs and stop")
    a = ap.parse_args()
    rd = Path(a.results_dir).resolve()

    if a.print_input_hashes:
        print(json.dumps({tag: input_hashes(rd, tag) for tag in a.tags}, indent=1))
        return

    if a.out_dir is None:
        raise SystemExit("REFUSED: --out-dir is required")
    od = Path(a.out_dir).resolve()
    audit = None
    if a.smoke:
        if od == rd or rd in od.parents or od == (ROOT / "results").resolve() or (ROOT / "results").resolve() in od.parents:
            raise SystemExit("REFUSED: a smoke run never writes inside the results folder")
    else:
        if not (ROOT / PLAN_REL).exists() or sha256_file(ROOT / PLAN_REL) != PLAN_SHA256:
            raise SystemExit(f"REFUSED: {PLAN_REL} is missing or its SHA-256 differs from the value in this script")
        if a.audit_doc is None or not Path(a.audit_doc).exists():
            raise SystemExit("REFUSED: a real run needs --audit-doc <audit document of the plan>")
        ap_ = Path(a.audit_doc).resolve()
        audit = {"path": str(ap_.relative_to(ROOT)).replace("\\", "/") if ROOT in ap_.parents else ap_.name,
                 "sha256": sha256_file(ap_)}
    suffix = "_smoke" if a.smoke else ""
    targets = {tag: od / f"cc_s42_classical_gate_{tag}{suffix}.json" for tag in a.tags}
    for p in targets.values():
        if p.exists():
            raise SystemExit(f"REFUSED: output {p} already exists (results are never overwritten)")

    objs, ok = {}, True
    for tag in a.tags:
        obj = run_tag(tag, rd, a.smoke)
        obj["provenance"]["audit_doc"] = audit
        print_gates(tag, obj["gates"])
        ok = ok and obj["gates"]["all_pass"]
        objs[tag] = obj
    if not ok:
        raise SystemExit("STOPPED: a gate failed; no output was written")
    for tag, obj in objs.items():
        rep = schema_report(obj)
        print(f"[{tag}] schema complete: {rep['complete']} "
              f"({rep['n_per_seed_cells']}/{rep['expected_per_seed_cells']} per-seed cells)")
        for msg in rep["problems"][:10]:
            print(f"      schema: {msg}")
        if not rep["complete"]:
            raise SystemExit("STOPPED: the output schema is incomplete; no output was written")
    for tag, obj in objs.items():
        write_exclusive(targets[tag], obj)
        print(f"wrote {targets[tag]}")
        if a.smoke:
            print(f"[{tag}] smoke run: the new numbers are in the scratch file only and are not printed")
        else:
            print_summary(tag, obj["summary"])


if __name__ == "__main__":
    main()
