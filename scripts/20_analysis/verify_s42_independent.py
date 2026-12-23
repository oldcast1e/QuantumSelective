# -*- coding: utf-8 -*-
"""Independent verification of the S42 outputs (certified deferral gate on the classical baselines).

Reads results/cc_s42_classical_gate_<tag>.json and recomputes every per-seed cell and every summary value from the stored
dumps results/instances/cc_<tag>_seed<n>.npz with numpy and scipy only. It does NOT import cc_s42_classical_gate.py or any
other project module. Read only: nothing under the results folder is written; the report goes to --out (exclusive create,
refused when --out lies inside the results folder).

Recomputed from the dumps (definitions of the plan 07_classical_gate_plan_v01.md, section 3 and 4, rewritten here):
  alpha        0.8 x error rate of argmax(p_exact_dev) on y_dev
  score        top-1 minus top-2 class probability
  label        argmax of the class probabilities
  grids        joint20 = round(linspace(0.02, 0.60, 20), 4), comparison28 = round(linspace(0.02, 0.95, 28), 4)
  rules        gt: score > lambda, ge: score >= lambda
  p-value      F_Bin(k; m, alpha) on the calibration split, 1 when m = 0
  procedures   fs_d1 / fs_d3: fixed sequence, lambda descending, stop at the first p > level, level delta / delta/3;
               bonf: every p <= delta / H (H = number of thresholds); delta = 0.1
  deployment   certified threshold with the largest calibration acceptance count, ties to the smaller threshold
Compared with the output: certification, deployed threshold, calibration coverage and risk, test coverage and risk, the
above-target flag, all recorded calibration counts, the per-seed accuracies, the ties record, every summary cell (counts,
means, standard deviations, 95% t intervals), the gates (G0 to G3 recomputed), the provenance hashes and the config.
Values the checker cannot recompute (free-text descriptions, creation time, library versions) are counted as unverified.

Usage:  python -B verify_s42_independent.py --out <json outside the results folder> [--results-dir <dir>] [--tags ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy import stats
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS_DEFAULT = Path(os.environ.get("QS_RESULTS_DIR") or (ROOT / "results"))

TAGS = ("q12_ts", "sb_ts", "mg_ts")
SEEDS = list(range(20))
MODELS = ("logreg", "svm")
RECORD_NAME = {"logreg": "logreg", "svm": "svm_rbf"}
GRIDS = {"joint20": np.round(np.linspace(0.02, 0.60, 20), 4), "comparison28": np.round(np.linspace(0.02, 0.95, 28), 4)}
RULES = ("gt", "ge")
PROCS = ("fs_d1", "fs_d3", "bonf")
DELTA = 0.1
TOL = 1e-12
PLAN_REL = "docs/03_protocols/07_classical_gate_plan_v01.md"
COMPARE_FILE = "cc_compare_cw_ts.json"
STORED_COL = {"logreg": "lr_cov", "svm": "svm_cov"}

# values stated by the coordinator for the primary rule (gt), grid joint20, order fs_d1 / fs_d3 / bonf
EXPECTED = {
    "q12_ts": {"logreg": {"fs_d1": (0.8245, 20, None), "fs_d3": (0.8080, 20, None), "bonf": (0.7951, 19, 0.7553)},
               "svm": {"fs_d1": (0.8610, 14, 0.6027), "fs_d3": (0.8493, 14, 0.5945), "bonf": (0.8490, 8, 0.3396)}},
    "sb_ts": {"logreg": {"fs_d1": (0.9306, 20, None), "fs_d3": (0.9166, 20, None), "bonf": (0.8890, 20, None)},
              "svm": {"fs_d1": (0.9820, 20, None), "fs_d3": (0.9754, 20, None), "bonf": (0.9632, 20, None)}},
    "mg_ts": {"logreg": {"fs_d1": (0.8221, 20, None), "fs_d3": (0.8115, 20, None), "bonf": (0.7923, 20, None)},
              "svm": {"fs_d1": (0.9814, 20, None), "fs_d3": (0.9752, 20, None), "bonf": (0.9665, 20, None)}}}
EXPECTED_ABOVE = {("q12_ts", "svm", "fs_d1"): 1, ("sb_ts", "logreg", "fs_d1"): 1, ("sb_ts", "logreg", "fs_d3"): 1,
                  ("sb_ts", "svm", "fs_d1"): 1, ("sb_ts", "svm", "fs_d3"): 1, ("mg_ts", "logreg", "fs_d1"): 2,
                  ("mg_ts", "svm", "fs_d1"): 1}
HALF_UNIT = 0.5e-4


# ------------------------------------------------------------------------------------------------------ small helpers
def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def level_of(proc: str, h: int) -> float:
    return {"fs_d1": DELTA, "fs_d3": DELTA / 3.0, "bonf": DELTA / h}[proc]


def margin(p):
    s = np.sort(np.asarray(p, dtype=float), axis=1)
    return s[:, -1] - s[:, -2]


def accepted(m, lam, rule):
    return (m > lam) if rule == "gt" else (m >= lam)


def t_summary(x):
    x = np.asarray(list(x), dtype=float)
    n = int(len(x))
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95_t": None, "df": None}
    mean = float(x.mean())
    if n < 2:
        return {"n": n, "mean": mean, "sd": None, "ci95_t": None, "df": n - 1}
    sd = float(x.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "ci95_t": [mean - h, mean + h], "df": n - 1}


def same(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b) and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return int(a) == int(b)
    return abs(float(a) - float(b)) <= tol


class Tally:
    def __init__(self):
        self.match = defaultdict(int)
        self.mismatch = defaultdict(int)
        self.unverified = defaultdict(int)
        self.unverified_items = defaultdict(list)
        self.mismatches = []

    def cmp(self, cat, label, got, want, tol=TOL) -> bool:
        ok = same(got, want, tol)
        (self.match if ok else self.mismatch)[cat] += 1
        if not ok:
            self.mismatches.append({"category": cat, "item": label, "output": got, "recomputed": want})
        return ok

    def skip(self, cat, label):
        self.unverified[cat] += 1
        self.unverified_items[cat].append(label)

    def totals(self):
        cats = sorted(set(self.match) | set(self.mismatch) | set(self.unverified))
        return {c: {"match": self.match[c], "mismatch": self.mismatch[c], "unverified": self.unverified[c]} for c in cats}


# ------------------------------------------------------------------------------------------------------ recomputation
def recompute_cell(mc, ec, mt, et, alpha, grid, rule, proc):
    """One chain: counts, p-values, certified set, deployment. Pure numpy/scipy."""
    H = len(grid)
    m = np.zeros(H, dtype=np.int64)
    k = np.zeros(H, dtype=np.int64)
    p = np.ones(H)
    for h, lam in enumerate(grid):
        a = accepted(mc, float(lam), rule)
        m[h] = int(a.sum())
        k[h] = int((a & ec).sum())
        if m[h] > 0:
            p[h] = float(binom.cdf(int(k[h]), int(m[h]), alpha))
    level = level_of(proc, H)
    cert = np.zeros(H, dtype=bool)
    if proc == "bonf":
        cert = p <= level
    else:
        for h in range(H - 1, -1, -1):
            if p[h] <= level:
                cert[h] = True
            else:
                break
    idx = [int(h) for h in np.flatnonzero(cert)]
    out = {"m": m, "k": k, "p": p, "level": level, "cert_idx": idx, "blocked_at_top": bool(not cert[H - 1]), "deploy": None}
    if idx:
        best = idx[0]
        for h in idx:
            if m[h] > m[best]:
                best = h                                   # strict improvement only: first maximum = smaller lambda
        lam = float(grid[best])
        a_t = accepted(mt, lam, rule)
        n_acc = int(a_t.sum())
        n_err = int(et[a_t].sum())
        risk = (n_err / n_acc) if n_acc else None
        out["deploy"] = {"lambda": lam, "lambda_index": best, "cal_cov": float(m[best] / len(mc)),
                         "cal_risk": (float(k[best] / m[best]) if m[best] else None), "cal_p": float(p[best]),
                         "test_cov": float(n_acc / len(mt)), "test_risk": risk, "test_n_accepted": n_acc,
                         "test_n_errors": n_err, "risk_minus_alpha": (None if risk is None else float(risk - alpha)),
                         "above_target": bool(risk is not None and risk > alpha)}
    return out


def load_seed(results_dir: Path, tag: str, seed: int):
    d = np.load(results_dir / "instances" / f"cc_{tag}_seed{seed}.npz")
    return {key: np.asarray(d[key]) for key in d.files}


def dumps_digest(results_dir: Path, tag: str):
    pat = re.compile(rf"^cc_{re.escape(tag)}_seed(\d+)\.npz$")
    files = sorted(f for f in (results_dir / "instances").iterdir() if pat.match(f.name))
    lines = sorted(f"{f.name}:{sha256_file(f)}" for f in files)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(), lines


def training_rows(record: dict) -> dict:
    for v in record.values():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "classical" in v[0] and "seed" in v[0]:
            return {int(r["seed"]): r for r in v}
    raise SystemExit("no per-seed list with a 'classical' block in the training record")


# ------------------------------------------------------------------------------------------------------ verification
def verify_tag(tag: str, results_dir: Path, tl: Tally, read_files: dict):
    out_path = results_dir / f"cc_s42_classical_gate_{tag}.json"
    obj = json.loads(out_path.read_text(encoding="utf-8"))
    read_files[str(out_path.relative_to(results_dir.parent)).replace("\\", "/")] = sha256_file(out_path)
    a1_path = results_dir / f"cc_a1_fixed_sequence_{tag}.json"
    tr_path = results_dir / f"cc_{tag}.json"
    a1 = json.loads(a1_path.read_text(encoding="utf-8"))
    train = training_rows(json.loads(tr_path.read_text(encoding="utf-8")))
    a1_alpha = {int(r["seed"]): float(r["alpha"]) for r in a1["per_seed"]}
    for pth in (a1_path, tr_path):
        read_files[str(pth.relative_to(results_dir.parent)).replace("\\", "/")] = sha256_file(pth)

    rows = {int(r["seed"]): r for r in obj["per_seed"]}
    tl.cmp("seed_list", f"{tag} per_seed seeds", sorted(rows), SEEDS)

    mine = {}                                              # (model, grid, rule, proc) -> list over seeds of recompute_cell
    own = {}                                               # per-seed facts
    cell_ok = {"gt": [0, 0], "ge": [0, 0]}                 # [ok, bad] deployments per rule
    for seed in SEEDS:
        d = load_seed(results_dir, tag, seed)
        yc, yt = d["y_cal"].astype(int), d["y_test"].astype(int)
        yd = d["y_dev"].astype(int)
        alpha = 0.8 * float((d["p_exact_dev"].argmax(1) != yd).mean())
        vqc_dev_err = float((d["p_exact_dev"].argmax(1) != yd).mean())
        r = rows[seed]
        tl.cmp("seed_level", f"{tag} s{seed} alpha", r["alpha"], alpha)
        tl.cmp("gates", f"{tag} s{seed} alpha vs stored A1", alpha, a1_alpha[seed])
        tl.cmp("seed_level", f"{tag} s{seed} alpha_stored_a1", r["alpha_stored_a1"], a1_alpha[seed])
        tl.cmp("seed_level", f"{tag} s{seed} n_cal", r["n_cal"], len(yc))
        tl.cmp("seed_level", f"{tag} s{seed} n_test", r["n_test"], len(yt))
        facts = {"alpha": alpha, "vqc_dev_err": vqc_dev_err,
                 "vqc_test_err": float((d["p_exact_test"].argmax(1) != yt).mean()) if "p_exact_test" in d else None}
        for model in MODELS:
            pc, pt = d[f"p_{model}_cal"].astype(float), d[f"p_{model}_test"].astype(float)
            mc, mt = margin(pc), margin(pt)
            ec, et = (pc.argmax(1) != yc), (pt.argmax(1) != yt)
            rm = r["models"][model]
            tl.cmp("seed_level", f"{tag} s{seed} {model} test_acc", rm["test_acc"], float(1.0 - et.mean()))
            tl.cmp("seed_level", f"{tag} s{seed} {model} cal_acc", rm["cal_acc"], float(1.0 - ec.mean()))
            tl.cmp("seed_level", f"{tag} s{seed} {model} test_error", rm["test_error"], float(et.mean()))
            tl.cmp("seed_level", f"{tag} s{seed} {model} cal_error", rm["cal_error"], float(ec.mean()))
            st = train.get(seed, {}).get("classical", {}).get(RECORD_NAME[model], {}).get("test_acc")
            tl.cmp("gates", f"{tag} s{seed} {model} test_acc vs training record", float(1.0 - et.mean()), st)
            facts[model] = {"test_err": float(et.mean()), "cal_err": float(ec.mean())}
            for gname, grid in GRIDS.items():
                g = rm["grids"][gname]
                ties_c, ties_t = int(np.isin(mc, grid).sum()), int(np.isin(mt, grid).sum())
                same_sets = all(np.array_equal(mc > lam, mc >= lam) and np.array_equal(mt > lam, mt >= lam) for lam in grid)
                tl.cmp("ties", f"{tag} s{seed} {model} {gname} ties", g["ties"],
                       {"n_cal_scores_equal_to_a_threshold": ties_c, "n_test_scores_equal_to_a_threshold": ties_t,
                        "rules_gt_ge_accept_the_same_inputs": same_sets})
                facts[model].setdefault("ties", {})[gname] = (ties_c, ties_t, same_sets)
                for rule in RULES:
                    for proc in PROCS:
                        c = recompute_cell(mc, ec, mt, et, alpha, grid, rule, proc)
                        mine.setdefault((model, gname, rule, proc), {})[seed] = c
                        rec = g[rule]["procedures"][proc]
                        ok = True
                        ok &= tl.cmp("recorded_calibration", f"{tag} s{seed} {model} {gname} {rule} cal_m", g[rule]["cal_m"], [int(v) for v in c["m"]])
                        ok &= tl.cmp("recorded_calibration", f"{tag} s{seed} {model} {gname} {rule} cal_k", g[rule]["cal_k"], [int(v) for v in c["k"]])
                        ok &= tl.cmp("recorded_calibration", f"{tag} s{seed} {model} {gname} {rule} cal_p", g[rule]["cal_p"], [float(v) for v in c["p"]])
                        ok &= tl.cmp("deploy", f"{tag} s{seed} {model} {gname} {rule} {proc} level", rec["level"], c["level"])
                        ok &= tl.cmp("deploy", f"{tag} s{seed} {model} {gname} {rule} {proc} certified", rec["certified"], bool(c["cert_idx"]))
                        ok &= tl.cmp("deploy", f"{tag} s{seed} {model} {gname} {rule} {proc} n_certified", rec["n_certified"], len(c["cert_idx"]))
                        ok &= tl.cmp("deploy", f"{tag} s{seed} {model} {gname} {rule} {proc} certified_lambdas", rec["certified_lambdas"],
                                     [float(grid[h]) for h in c["cert_idx"]])
                        if proc != "bonf":
                            ok &= tl.cmp("deploy", f"{tag} s{seed} {model} {gname} {rule} {proc} blocked_at_top", rec["blocked_at_top"], c["blocked_at_top"])
                            ok &= tl.cmp("deploy", f"{tag} s{seed} {model} {gname} {rule} {proc} top_m", rec["top_m"], int(c["m"][-1]))
                            ok &= tl.cmp("deploy", f"{tag} s{seed} {model} {gname} {rule} {proc} top_p", rec["top_p"], float(c["p"][-1]))
                        if c["deploy"] is None:
                            ok &= tl.cmp("deploy", f"{tag} s{seed} {model} {gname} {rule} {proc} deploy is null", rec["deploy"], None)
                        else:
                            for key, want in c["deploy"].items():
                                ok &= tl.cmp("deploy", f"{tag} s{seed} {model} {gname} {rule} {proc} deploy.{key}",
                                             (rec["deploy"] or {}).get(key, "MISSING"), want)
                        cell_ok[rule][0 if ok else 1] += 1
        own[seed] = facts

    # ---------------------------------------------------------------------------- summary cells
    S = obj["summary"]
    for model in MODELS:
        accs = [1.0 - own[s][model]["test_err"] for s in SEEDS]
        tl.cmp("summary", f"{tag} {model} test_acc t_summary", S[model]["test_acc"], t_summary(accs))
        for gname, grid in GRIDS.items():
            ties = [own[s][model]["ties"][gname] for s in SEEDS]
            tl.cmp("summary", f"{tag} {model} {gname} ties summary", S[model]["grids"][gname]["ties"],
                   {"n_cal_scores_equal_to_a_threshold": int(sum(t[0] for t in ties)),
                    "n_test_scores_equal_to_a_threshold": int(sum(t[1] for t in ties)),
                    "seeds_where_gt_and_ge_differ": [s for s, t in zip(SEEDS, ties) if not t[2]]})
            for rule in RULES:
                for proc in PROCS:
                    cs = [mine[(model, gname, rule, proc)][s] for s in SEEDS]
                    cert = [c["deploy"] for c in cs if c["deploy"] is not None]
                    risks = [dp["test_risk"] for dp in cert if dp["test_risk"] is not None]
                    lams = [dp["lambda"] for dp in cert]
                    n_acc = sum(dp["test_n_accepted"] for dp in cert)
                    n_err = sum(dp["test_n_errors"] for dp in cert)
                    want = {"level": level_of(proc, len(grid)), "n_seeds": 20, "n_certified": len(cert),
                            "certified_seeds": [s for s, c in zip(SEEDS, cs) if c["deploy"] is not None],
                            "n_above_target": int(sum(dp["above_target"] for dp in cert)),
                            "seeds_above_target": [s for s, c in zip(SEEDS, cs) if c["deploy"] is not None and c["deploy"]["above_target"]],
                            "max_risk_minus_alpha": (max(dp["risk_minus_alpha"] for dp in cert if dp["risk_minus_alpha"] is not None) if risks else None),
                            "test_cov_certified": t_summary(dp["test_cov"] for dp in cert),
                            "test_cov_zero_filled": t_summary((c["deploy"]["test_cov"] if c["deploy"] is not None else 0.0) for c in cs),
                            "test_risk_certified": t_summary(risks),
                            "pooled_test_risk": (n_err / n_acc if n_acc else None),
                            "cal_cov_certified": t_summary(dp["cal_cov"] for dp in cert),
                            "lambda_certified": ({"mean": float(np.mean(lams)), "median": float(np.median(lams)),
                                                  "min": float(np.min(lams)), "max": float(np.max(lams))} if lams else None)}
                    if proc != "bonf":
                        want["n_blocked_at_top"] = int(sum(c["blocked_at_top"] for c in cs))
                    got = S[model]["grids"][gname][rule][proc]
                    for key in want:
                        tl.cmp("summary", f"{tag} {model} {gname} {rule} {proc} {key}", got.get(key, "MISSING"), want[key])
                    if set(got) != set(want):
                        tl.cmp("summary", f"{tag} {model} {gname} {rule} {proc} key set", sorted(got), sorted(want))
    tl.cmp("summary", f"{tag} alpha t_summary", S["alpha"], t_summary(own[s]["alpha"] for s in SEEDS))

    # ---------------------------------------------------------------------------- gates and provenance
    G = obj["gates"]
    dig, lines = dumps_digest(results_dir, tag)
    tl.cmp("gates", f"{tag} G3 dumps digest", G["G3_inputs"]["sha256"]["dumps"], dig)
    tl.cmp("gates", f"{tag} G3 a1 hash", G["G3_inputs"]["sha256"][f"cc_a1_fixed_sequence_{tag}.json"], sha256_file(a1_path))
    tl.cmp("gates", f"{tag} G3 training record hash", G["G3_inputs"]["sha256"][f"cc_{tag}.json"], sha256_file(tr_path))
    for key in ("G3_inputs", "G0_alpha", "G2_accuracy"):
        tl.cmp("gates", f"{tag} {key} pass flag", G[key]["pass"], True)
    tl.cmp("gates", f"{tag} all_pass", G["all_pass"], True)
    tl.cmp("gates", f"{tag} G3 pinned match", G["G3_inputs"]["pinned_sha256_match"], True)
    if tag in ("q12_ts", "sb_ts"):
        cpath = results_dir / COMPARE_FILE
        stored = {int(r["seed"]): r for r in json.loads(cpath.read_text(encoding="utf-8"))[tag]["theorem1"]}
        read_files[str(cpath.relative_to(results_dir.parent)).replace("\\", "/")] = sha256_file(cpath)
        g1 = G["G1_replication"]
        tl.cmp("gates", f"{tag} G1 pass flag", g1["pass"], True)
        tl.cmp("gates", f"{tag} G1 stored hash", g1["stored_sha256"], sha256_file(cpath))
        for model in MODELS:
            vals = []
            for s in SEEDS:
                dp = mine[(model, "joint20", "ge", "bonf")][s]["deploy"]
                a = float("nan") if dp is None else dp["test_cov"]
                b = float(stored[s][STORED_COL[model]])
                tl.cmp("gates", f"{tag} G1 {model} s{s} test_cov vs stored", (a != a, None if a != a else a), (b != b, None if b != b else b))
                tl.cmp("gates", f"{tag} G1 {model} s{s} alpha vs stored", own[s]["alpha"], float(stored[s]["alpha"]))
                vals.append(a)
            vals = np.asarray(vals)
            tl.cmp("gates", f"{tag} G1 {model} n_certified recorded", g1["models"][model]["n_certified"], int(np.isfinite(vals).sum()))
    else:
        tl.cmp("gates", f"{tag} G1 not applicable", G["G1_replication"].get("applicable"), False)

    P = obj["provenance"]
    plan_hash = sha256_file(ROOT / PLAN_REL)
    tl.cmp("provenance", f"{tag} plan_sha256", P["plan_sha256"], plan_hash)
    tl.cmp("provenance", f"{tag} plan_sha256 expected", P["plan_sha256_expected"], plan_hash)
    tl.cmp("provenance", f"{tag} plan_match", P["plan_match"], True)
    tl.cmp("provenance", f"{tag} dump_files list", P["dump_files"], lines)
    ad = P.get("audit_doc") or {}
    ad_path = ROOT / ad.get("path", "MISSING")
    tl.cmp("provenance", f"{tag} audit_doc sha256", ad.get("sha256"), sha256_file(ad_path) if ad_path.exists() else None)
    mods = P["modules_sha256"]
    for name, h in mods.items():
        f = HERE / name
        tl.cmp("provenance", f"{tag} module hash {name}", h, sha256_file(f) if f.exists() else None)
    for key in ("created", "python", "numpy", "scipy"):
        tl.skip("provenance", f"{tag} provenance.{key}")
    tl.cmp("provenance", f"{tag} script/plan paths", [P["script"], P["plan"]],
           ["scripts/20_analysis/cc_s42_classical_gate.py", PLAN_REL])

    C = obj["config"]
    tl.cmp("config", f"{tag} analysis/tag/seeds/models/smoke", [C["analysis"], C["tag"], C["seeds"], C["models"], C["smoke"]],
           ["S42", tag, SEEDS, list(MODELS), False])
    tl.cmp("config", f"{tag} delta", C["delta"], DELTA)
    tl.cmp("config", f"{tag} grids", C["grids"], {g: [float(x) for x in grid] for g, grid in GRIDS.items()})
    tl.cmp("config", f"{tag} levels", C["levels"], {g: {p: level_of(p, len(grid)) for p in PROCS} for g, grid in GRIDS.items()})
    tl.cmp("config", f"{tag} primary", C["primary"], {"grid": "joint20", "rule": "gt", "proc": "fs_d1"})
    tl.cmp("config", f"{tag} replication", C["replication"], {"grid": "joint20", "rule": "ge", "proc": "bonf"})
    tl.cmp("config", f"{tag} label", C["label"], "argmax")
    tl.cmp("config", f"{tag} rules/procedures key sets", [sorted(C["rules"]), sorted(C["procedures"])], [sorted(RULES), sorted(PROCS)])
    tl.cmp("config", f"{tag} own_target available", C["own_target"]["available"], False)
    for key in ("alpha_rule", "score", "deployment", "shots", "vqc_reference"):
        tl.skip("config", f"{tag} config.{key} (free text)")
    for key in ("rules", "procedures"):
        tl.skip("config", f"{tag} config.{key} (free text values)")
    tl.skip("config", f"{tag} config.own_target.reason (free text)")
    return obj, mine, own, cell_ok


def fmt(v, nd=4):
    return "n/a" if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description="Independent verification of the S42 outputs (read only)")
    ap.add_argument("--out", required=True, help="verification report JSON (outside the results folder; exclusive create)")
    ap.add_argument("--results-dir", default=str(RESULTS_DEFAULT))
    ap.add_argument("--tags", nargs="+", default=list(TAGS), choices=list(TAGS))
    a = ap.parse_args()
    rd = Path(a.results_dir).resolve()
    out = Path(a.out).resolve()
    if out == rd or rd in out.parents or (ROOT / "results").resolve() in out.parents:
        raise SystemExit("REFUSED: the report must not be written inside the results folder")
    if out.exists():
        raise SystemExit(f"REFUSED: {out} already exists")

    tl = Tally()
    read_files = {}
    objs, mines, owns, cells = {}, {}, {}, {}
    for tag in a.tags:
        objs[tag], mines[tag], owns[tag], cells[tag] = verify_tag(tag, rd, tl, read_files)
        dig, _ = dumps_digest(rd, tag)
        read_files[f"results/instances/cc_{tag}_seed0..19.npz (digest of 'name:sha256' lines)"] = dig

    # -------------------------------------------------------------------------- coordinator's stated values
    stated = []
    for tag in a.tags:
        for model in MODELS:
            for proc in PROCS:
                cov, n, zf = EXPECTED[tag][model][proc]
                cs = [mines[tag][(model, "joint20", "gt", proc)][s] for s in SEEDS]
                cert = [c["deploy"]["test_cov"] for c in cs if c["deploy"] is not None]
                mean = float(np.mean(cert)) if cert else None
                zmean = float(np.mean([c["deploy"]["test_cov"] if c["deploy"] is not None else 0.0 for c in cs]))
                ok_cov = mean is not None and abs(mean - cov) <= HALF_UNIT + TOL
                ok_n = len(cert) == n
                ok_z = True if zf is None else abs(zmean - zf) <= HALF_UNIT + TOL
                stated.append({"tag": tag, "model": model, "proc": proc, "stated_mean": cov, "stated_n": n, "stated_zero_filled": zf,
                               "recomputed_mean": mean, "recomputed_n": len(cert), "recomputed_zero_filled": zmean,
                               "mean_ok": ok_cov, "n_ok": ok_n, "zero_filled_ok": ok_z,
                               "mean_boundary": mean is not None and abs(abs(mean - cov) - HALF_UNIT) <= 1e-9})
    above_rows = []
    for tag in a.tags:
        for model in MODELS:
            for proc in PROCS:
                cs = [mines[tag][(model, "joint20", "gt", proc)][s] for s in SEEDS]
                n_above = sum(1 for c in cs if c["deploy"] is not None and c["deploy"]["above_target"])
                want = EXPECTED_ABOVE.get((tag, model, proc), 0)
                above_rows.append({"tag": tag, "model": model, "proc": proc, "stated": want, "recomputed": n_above,
                                   "output": objs[tag]["summary"][model]["grids"]["joint20"]["gt"][proc]["n_above_target"],
                                   "ok": n_above == want})

    # -------------------------------------------------------------------------- table for the audit condition
    table = []
    for tag in a.tags:
        alphas = [owns[tag][s]["alpha"] for s in SEEDS]
        vq_dev = [owns[tag][s]["vqc_dev_err"] for s in SEEDS]
        vq_te = [owns[tag][s]["vqc_test_err"] for s in SEEDS]
        table.append({"tag": tag, "model": "vqc", "alpha_mean": float(np.mean(alphas)),
                      "test_err_mean": float(np.mean(vq_te)), "cal_err_mean": None, "dev_err_mean": float(np.mean(vq_dev)),
                      "alpha_over_test_err": float(np.mean(alphas)) / float(np.mean(vq_te)),
                      "alpha_over_test_err_per_seed_mean": float(np.mean([al / e for al, e in zip(alphas, vq_te)])),
                      "n_seeds_alpha_ge_cal_err": None, "n_seeds_alpha_ge_test_err": int(sum(al >= e for al, e in zip(alphas, vq_te)))})
        for model in MODELS:
            te = [owns[tag][s][model]["test_err"] for s in SEEDS]
            ce = [owns[tag][s][model]["cal_err"] for s in SEEDS]
            table.append({"tag": tag, "model": model, "alpha_mean": float(np.mean(alphas)),
                          "test_err_mean": float(np.mean(te)), "cal_err_mean": float(np.mean(ce)), "dev_err_mean": None,
                          "alpha_over_test_err": float(np.mean(alphas)) / float(np.mean(te)),
                          "alpha_over_test_err_per_seed_mean": float(np.mean([al / e for al, e in zip(alphas, te)])),
                          "n_seeds_alpha_ge_cal_err": int(sum(al >= e for al, e in zip(alphas, ce))),
                          "n_seeds_alpha_ge_test_err": int(sum(al >= e for al, e in zip(alphas, te)))})
    ties_tab = []
    for tag in a.tags:
        for model in MODELS:
            for gname in GRIDS:
                t = [owns[tag][s][model]["ties"][gname] for s in SEEDS]
                ties_tab.append({"tag": tag, "model": model, "grid": gname, "cal": int(sum(x[0] for x in t)),
                                 "test": int(sum(x[1] for x in t)), "seeds_gt_ge_differ": [s for s, x in zip(SEEDS, t) if not x[2]]})

    totals = tl.totals()
    n_match, n_mis, n_unv = sum(v["match"] for v in totals.values()), sum(v["mismatch"] for v in totals.values()), sum(v["unverified"] for v in totals.values())
    cell_totals = {tag: {r: {"match": c[0], "mismatch": c[1]} for r, c in cells[tag].items()} for tag in a.tags}
    report = {"verifier": "scripts/20_analysis/verify_s42_independent.py", "verifier_sha256": sha256_file(__file__),
              "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
              "tags": list(a.tags), "totals_by_category": totals, "n_match": n_match, "n_mismatch": n_mis, "n_unverified": n_unv,
              "deployment_cells": cell_totals, "mismatches": tl.mismatches[:200],
              "unverified_items": {k: v for k, v in tl.unverified_items.items()},
              "stated_values": stated, "stated_above_target": above_rows, "alpha_error_table": table, "ties": ties_tab,
              "read_files_sha256": read_files}
    with open(out, "x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=1, allow_nan=False))

    # ---------------------------------------------------------------------------------------------- console report
    print(f"verifier sha256 {report['verifier_sha256']}")
    for c, v in totals.items():
        print(f"  {c:<22} match {v['match']:>6}  mismatch {v['mismatch']:>3}  unverified {v['unverified']:>3}")
    print(f"TOTAL match {n_match}  mismatch {n_mis}  unverified {n_unv}")
    for tag in a.tags:
        for rule in RULES:
            print(f"deployment cells {tag} {rule}: ok {cells[tag][rule][0]} / bad {cells[tag][rule][1]}")
    print("mismatch examples:", tl.mismatches[:5])
    print("--- stated values (gt, joint20)")
    for r in stated:
        print(f"  {r['tag']} {r['model']:<6} {r['proc']:<5} stated {r['stated_mean']:.4f} ({r['stated_n']}) "
              f"zero {fmt(r['stated_zero_filled'])} | recomputed {fmt(r['recomputed_mean'], 6)} ({r['recomputed_n']}) "
              f"zero {fmt(r['recomputed_zero_filled'], 6)} | mean_ok {r['mean_ok']} n_ok {r['n_ok']} zero_ok {r['zero_filled_ok']}"
              f"{' BOUNDARY' if r['mean_boundary'] else ''}")
    print("--- above target (joint20, gt)")
    for r in above_rows:
        if r["stated"] or r["recomputed"] or r["output"]:
            print(f"  {r['tag']} {r['model']:<6} {r['proc']:<5} stated {r['stated']} recomputed {r['recomputed']} output {r['output']} ok {r['ok']}")
    print("  all joint20 gt above-target cells match the stated list:", all(r["ok"] for r in above_rows))
    print("--- alpha / error table")
    for r in table:
        print(f"  {r['tag']} {r['model']:<6} alpha {r['alpha_mean']:.4f} test_err {r['test_err_mean']:.4f} "
              f"cal_err {fmt(r['cal_err_mean'])} dev_err {fmt(r['dev_err_mean'])} a/te {r['alpha_over_test_err']:.3f} "
              f"(per-seed mean {r['alpha_over_test_err_per_seed_mean']:.3f}) seeds alpha>=cal_err {r['n_seeds_alpha_ge_cal_err']} "
              f"alpha>=test_err {r['n_seeds_alpha_ge_test_err']}")
    print("--- ties")
    for r in ties_tab:
        print(f"  {r['tag']} {r['model']:<6} {r['grid']:<12} cal {r['cal']} test {r['test']} gt/ge differ in seeds {r['seeds_gt_ge_differ']}")
    print(f"report written to {out}")


if __name__ == "__main__":
    main()
