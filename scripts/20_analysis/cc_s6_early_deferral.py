# -*- coding: utf-8 -*-
"""S6 - constant-level early deferral C against the manuscript ladder E (and the one-sided reference O).

Plan: docs/03_protocols/06_audit_response_plan_v10.md section 3 (approved after the round-2 audit
docs/05_review/10_fable_audit_plan_v10.md; the six binding readings of its section 3.1 are applied).

Policies (same acceptance rule; the shot trajectory of a split is drawn once and shared):
  E  manuscript ladder: `cc_e2_heterogeneity.ladder_decide`, called unmodified. Stages 64..1024 (cumulative),
     CP interval at level 1 - delta_shot/5; accept if the lower margin > lambda, defer and stop if the upper
     margin of the SAME interval < lambda; unresolved after the last stage -> defer (1024 shots).
  O  one-sided reference (descriptive only, not the manuscript policy): no early deferral; inputs that are
     not accepted always use 1024 shots.
  C  constant-level early deferral (the only new policy): acceptance as E; at stages s < 5 an input that is not
     accepted is deferred and stopped if the upper margin of the CP interval at level 1 - ETA_DEF is < lambda.
     ETA_DEF = 0.2, not divided by the number of stages, independent of delta_shot. Strict inequality.

Per policy family: LTT over 28 lambda (E2.LAMBDA_GRID) x 3 delta_shot = 84 configurations via the unmodified
`cc_e2_heterogeneity.certify` (Bonferroni delta/84, alpha = 0.8 x dev error, largest calibration acceptance,
ties to the smallest delta_shot, then the smallest lambda). Trajectories: calibration
`E2.ladder_sim(p_cal, default_rng(1000+seed))`, test `E2.ladder_sim(p_test, default_rng(2000+seed))`.
Fixed-budget records: `cc_a2_real_task_gain.analyze_seed(d)["fixed"]` as they are.

Per seed the E record is checked to be EXACTLY equal to `analyze_seed(d)["ladder"]` (same process), and for
the main tags also within 1e-12 of the stored results/cc_a2_real_task_gain_<tag>.json; the run aborts
otherwise. Q1, Q2, Q3 of plan 3.3 are summarised; for the main tags they are exploratory and no criterion is
evaluated. Confirmation tags (names ending in _cf) are refused without --confirm. The output contains no
wall-clock time so that two runs on the same input are byte-identical; it is written to a temporary file and
renamed, and an existing output is never overwritten.

Usage: python scripts/20_analysis/cc_s6_early_deferral.py --tag sb_ts
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import glob
import hashlib
import json
import math
import platform
import re
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_a2_real_task_gain as A2                       # noqa: E402
import cc_e2_heterogeneity as E2                        # noqa: E402
from cc_risk_control import cp_bounds, margin_interval, STAGES, MMAX  # noqa: E402

ETA_DEF = 0.2
POLICIES = ("E", "O", "C")
TAG_SEEDS = {"sb_ts": list(range(20)), "q12_ts": list(range(20)),
             "sb_ts_cf": list(range(20, 40)), "q12_ts_cf": list(range(20, 30))}
DATASET = {"sb_ts": "sb", "sb_ts_cf": "sb", "q12_ts": "cc", "q12_ts_cf": "cc"}
# plan 3.3 Q1 criteria (applied to the confirmation tags only)
Q1_MEAN_R_MIN = 0.10
Q1_R_SEED_MIN = 0.05
Q1_MEAN_C_MIN = -0.002
Q1_C_SEED_BAD = -0.005
Q1_COUNT_R = {"sb": 16, "cc": 8}       # r_s >= 0.05 in at least this many seeds (of 20 / 10)
Q1_COUNT_C = {"sb": 2, "cc": 1}        # c_s < -0.005 in at most this many seeds
LADDER_KEYS = ("certified", "lambda", "dshot", "cal_accepted", "test_cov", "test_shots", "test_risk",
               "test_risk_held")
STORED_TOL = 1e-12
MODULES = ("cc_s6_early_deferral.py", "cc_e2_heterogeneity.py", "cc_risk_control.py", "cc_a2_real_task_gain.py")


# ------------------------------------------------------------------------------------- decision rules
def decide_E(traj, lam, dsh):
    """The manuscript ladder, unmodified."""
    return E2.ladder_decide(traj, lam, dsh)


def decide_O(traj, lam, dsh):
    """One-sided reference: E's acceptance rule without early deferral."""
    n = len(traj[0])
    acc = np.zeros(n, bool)
    pred = np.zeros(n, np.int8)
    shots = np.full(n, float(MMAX))
    done = np.zeros(n, bool)
    eta = dsh / len(STAGES)
    for M, k in zip(STAGES, traj):
        lo, hi = cp_bounds(k, M, eta)
        und, _ = margin_interval(lo, hi)
        a = (~done) & (und > lam)
        if a.any():
            acc[a] = True
            pred[a] = (k[a] / M >= 0.5).astype(np.int8)
            shots[a] = M
            done[a] = True
    return acc, pred, shots


def decide_C(traj, lam, dsh, eta_def=ETA_DEF):
    """Constant-level early deferral: acceptance as E; deferral at stages s < 5 with the level-(1 - eta_def)
    interval's upper margin < lambda (strict)."""
    n = len(traj[0])
    acc = np.zeros(n, bool)
    pred = np.zeros(n, np.int8)
    shots = np.full(n, float(MMAX))
    done = np.zeros(n, bool)
    eta = dsh / len(STAGES)
    last = len(STAGES) - 1
    for s, (M, k) in enumerate(zip(STAGES, traj)):
        lo, hi = cp_bounds(k, M, eta)
        und, _ = margin_interval(lo, hi)
        a = (~done) & (und > lam)
        if a.any():
            acc[a] = True
            pred[a] = (k[a] / M >= 0.5).astype(np.int8)
            shots[a] = M
            done[a] = True
        if s < last:
            lo2, hi2 = cp_bounds(k, M, eta_def)
            _, ove2 = margin_interval(lo2, hi2)
            d = (~done) & (ove2 < lam)
            if d.any():
                shots[d] = M
                done[d] = True
    return acc, pred, shots


RULES = {"E": decide_E, "O": decide_O, "C": decide_C}


# ------------------------------------------------------------------------------------- per seed
def deploy_record(acc, pred, shots, yt, alpha) -> dict:
    """Test record of one deployed configuration (same formulas as analyze_seed) plus the shot split."""
    risk = float((pred[acc] != yt[acc]).mean()) if acc.any() else 0.0
    tot = float(shots.sum())
    stage_acc = {str(M): int(((shots == M) & acc).sum()) for M in STAGES}
    stage_def = {str(M): int(((shots == M) & ~acc).sum()) for M in STAGES}
    return {"test_cov": float(acc.mean()), "test_shots": float(shots.mean()), "test_risk": risk,
            "test_risk_held": bool(risk <= alpha),
            "mean_shots_accepted": float(shots[acc].mean()) if acc.any() else None,
            "mean_shots_not_accepted": float(shots[~acc].mean()) if (~acc).any() else None,
            "share_shots_not_accepted": float(shots[~acc].sum()) / tot if tot > 0 else None,
            "n_accepted": int(acc.sum()),
            "n_early_deferral": int(((~acc) & (shots < MMAX)).sum()),
            "n_not_accepted_at_last_stage": int(((~acc) & (shots == MMAX)).sum()),
            "stop_stage_accepted": stage_acc, "stop_stage_not_accepted": stage_def}


def analyse_seed(d) -> dict:
    seed = int(d["seed"])
    pc, pt = d["p_exact_cal"], d["p_exact_test"]
    yc, yt = d["y_cal"].astype(int), d["y_test"].astype(int)
    a2 = A2.analyze_seed(d)
    alpha = float(a2["alpha"])                 # alpha = 0.8 x dev error, as computed by analyze_seed
    trc = E2.ladder_sim(pc, np.random.default_rng(1000 + seed))
    trt = E2.ladder_sim(pt, np.random.default_rng(2000 + seed))
    fam = {}
    for P in POLICIES:
        rule = RULES[P]
        b = E2.certify(lambda lam, dsh, rule=rule: rule(trc, lam, dsh)[:2], yc, alpha)
        rec = {"certified": b is not None}
        if b is not None:
            ac, pr, sh = rule(trt, b[1], b[2])
            rec.update({"lambda": float(b[1]), "dshot": float(b[2]), "cal_accepted": int(b[0])})
            rec.update(deploy_record(ac, pr, sh, yt, alpha))
        fam[P] = rec
    # contract (i), in process: E equals analyze_seed(d)["ladder"] exactly
    mine = {k: fam["E"][k] for k in LADDER_KEYS if k in fam["E"]}
    if mine != a2["ladder"]:
        raise SystemExit(f"seed {seed}: E record differs from analyze_seed(d)['ladder']: {mine} vs {a2['ladder']}")
    E, C = fam["E"], fam["C"]
    # Q1
    both = E["certified"] and C["certified"]
    r = 1.0 - C["test_shots"] / E["test_shots"] if both else 0.0
    cov_e = E["test_cov"] if E["certified"] else 0.0
    cov_c = C["test_cov"] if C["certified"] else 0.0
    q1 = {"r": float(r), "c": float(cov_c - cov_e), "both_certified": bool(both),
          "case": ("both" if both else "E_only_uncertified" if C["certified"] else
                   "C_only_uncertified" if E["certified"] else "neither"),
          "config_diverges": bool(both and (E["lambda"], E["dshot"]) != (C["lambda"], C["dshot"]))}
    # same-configuration comparisons at E's deployed configuration (readings 2 and 6)
    same = None
    if E["certified"]:
        ae, _, se = decide_E(trt, E["lambda"], E["dshot"])
        ac_, _, sc = decide_C(trt, E["lambda"], E["dshot"])
        ao, _, so = decide_O(trt, E["lambda"], E["dshot"])
        same = {"C_shot_reduction": float(1.0 - sc.mean() / se.mean()),
                "C_cov_diff": float(ac_.mean() - ae.mean()),
                "O_over_E_shot_ratio": float(so.mean() / se.mean()),
                "O_minus_E_cov_diff": float(ao.mean() - ae.mean()),
                "share_not_accepted": {"E": float(se[~ae].sum() / se.sum()), "O": float(so[~ao].sum() / so.sum()),
                                       "C": float(sc[~ac_].sum() / sc.sum())}}
    # Q3 family level (reading 6): O and E each at their own deployed configuration
    O = fam["O"]
    fam_oe = None
    if E["certified"] and O["certified"]:
        fam_oe = {"O_over_E_shot_ratio": float(O["test_shots"] / E["test_shots"]),
                  "O_minus_E_cov_diff": float(O["test_cov"] - E["test_cov"]),
                  "config_diverges": bool((E["lambda"], E["dshot"]) != (O["lambda"], O["dshot"]))}
    # Q2: g' with the two comparator sets (reading 3)
    fixed = a2["fixed"]
    cert = {int(M): v["test_cov"] for M, v in fixed.items() if v["certified"]}
    if C["certified"]:
        set_a = sorted(M for M in cert if M <= C["test_shots"])
        set_b = sorted(M for M in cert if M <= E["test_shots"]) if E["certified"] else sorted(cert)
        g_a = C["test_cov"] - max([cert[M] for M in set_a], default=0.0)
        g_b = C["test_cov"] - max([cert[M] for M in set_b], default=0.0)
    else:
        set_a = set_b = sorted(cert)
        g_a = g_b = -max(cert.values(), default=0.0)
    q2 = {"g_prime_a": float(g_a), "g_prime_b": float(g_b), "set_a": set_a, "set_b": set_b,
          "sets_differ": bool(set_a != set_b), "g_E": float(a2["g"])}
    return {"seed": seed, "alpha": alpha, "policies": fam, "q1": q1, "same_config": same,
            "family_O_vs_E": fam_oe, "q2": q2, "fixed": fixed}


# ------------------------------------------------------------------------------------- summary
def t_interval(x):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return {"mean": m, "sd": None, "ci95_t": None, "df": n - 1}
    sd = float(x.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return {"mean": m, "sd": sd, "ci95_t": [m - h, m + h], "df": n - 1}


def describe(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "min": float(x.min()), "max": float(x.max())}


def summarise(rows: list[dict], tag: str) -> dict:
    out = {"n_seeds": len(rows), "policies": {}}
    for P in POLICIES:
        recs = [r["policies"][P] for r in rows if r["policies"][P]["certified"]]
        out["policies"][P] = {
            "n_certified": len(recs),
            "mean_test_cov_certified": float(np.mean([x["test_cov"] for x in recs])) if recs else None,
            "mean_test_shots_certified": float(np.mean([x["test_shots"] for x in recs])) if recs else None,
            "mean_share_shots_not_accepted": float(np.mean([x["share_shots_not_accepted"] for x in recs])) if recs else None,
            "deployments_risk_over_alpha": int(sum(1 for x in recs if not x["test_risk_held"])),
            "seeds_risk_over_alpha": [r["seed"] for r in rows if r["policies"][P]["certified"]
                                      and not r["policies"][P]["test_risk_held"]]}
    r = [x["q1"]["r"] for x in rows]
    c = [x["q1"]["c"] for x in rows]
    cases = {}
    for x in rows:
        cases[x["q1"]["case"]] = cases.get(x["q1"]["case"], 0) + 1
    q1 = {"r": {**t_interval(r), **describe(r)}, "c": {**t_interval(c), **describe(c)},
          "n_r_ge_0.05": int(sum(v >= Q1_R_SEED_MIN for v in r)),
          "n_c_lt_-0.005": int(sum(v < Q1_C_SEED_BAD for v in c)),
          "certification_cases": cases,
          "n_config_diverges": int(sum(x["q1"]["config_diverges"] for x in rows))}
    same = [x["same_config"] for x in rows if x["same_config"] is not None]
    if same:
        q1["same_config_at_E_deployment"] = {
            "n_seeds": len(same),
            "C_shot_reduction": {**t_interval([s["C_shot_reduction"] for s in same]),
                                 **describe([s["C_shot_reduction"] for s in same])},
            "C_cov_diff": {**t_interval([s["C_cov_diff"] for s in same]), **describe([s["C_cov_diff"] for s in same])},
            "note": "mechanism comparison at E's deployed configuration on the same test trajectory; shot reduction "
                    ">= 0 and coverage difference <= 0 hold by construction; not a deployable configuration of C"}
    if tag.endswith("_cf"):
        ds = DATASET[tag]
        crit = {"a_mean_r_ge_0.10": bool(q1["r"]["mean"] >= Q1_MEAN_R_MIN),
                "b_count_r_ge_0.05": bool(q1["n_r_ge_0.05"] >= Q1_COUNT_R[ds]),
                "c_mean_c_ge_-0.002": bool(q1["c"]["mean"] >= Q1_MEAN_C_MIN),
                "d_count_c_lt_-0.005": bool(q1["n_c_lt_-0.005"] <= Q1_COUNT_C[ds])}
        crit["all_four"] = bool(all(crit.values()))
        q1["criteria"] = crit
    else:
        q1["criteria"] = "not evaluated: main seeds are exploratory (test split already opened)"
    out["q1"] = q1
    ga = [x["q2"]["g_prime_a"] for x in rows]
    gb = [x["q2"]["g_prime_b"] for x in rows]
    ge = [x["q2"]["g_E"] for x in rows]
    out["q2"] = {"g_prime_a": {**t_interval(ga), "n_positive": int(sum(v > 0 for v in ga))},
                 "g_prime_b": {**t_interval(gb), "n_positive": int(sum(v > 0 for v in gb))},
                 "g_E": {**t_interval(ge), "n_positive": int(sum(v > 0 for v in ge))},
                 "n_sets_differ": int(sum(x["q2"]["sets_differ"] for x in rows)),
                 "disclosure": "P1 was applied six times and never met. The values are descriptive statistics of the "
                               "same index and not a judgement."}
    if same:
        out["q3_O_vs_E_same_config"] = {
            "O_over_E_shot_ratio": {**t_interval([s["O_over_E_shot_ratio"] for s in same]),
                                    **describe([s["O_over_E_shot_ratio"] for s in same])},
            "O_minus_E_cov_diff": {**t_interval([s["O_minus_E_cov_diff"] for s in same]),
                                   **describe([s["O_minus_E_cov_diff"] for s in same])},
            "mean_share_not_accepted": {P: float(np.mean([s["share_not_accepted"][P] for s in same]))
                                        for P in POLICIES}}
    foe = [x["family_O_vs_E"] for x in rows if x["family_O_vs_E"] is not None]
    if foe:
        out["q3_O_vs_E_family"] = {
            "n_seeds_both_certified": len(foe),
            "n_config_diverges": int(sum(v["config_diverges"] for v in foe)),
            "O_over_E_shot_ratio": {**t_interval([v["O_over_E_shot_ratio"] for v in foe]),
                                    **describe([v["O_over_E_shot_ratio"] for v in foe])},
            "O_minus_E_cov_diff": {**t_interval([v["O_minus_E_cov_diff"] for v in foe]),
                                   **describe([v["O_minus_E_cov_diff"] for v in foe])}}
    return out


# ------------------------------------------------------------------------------------- driver
def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def seed_files(instances: Path, tag: str):
    fs = glob.glob(str(instances / f"cc_{tag}_seed*.npz"))
    pat = re.compile(rf"^cc_{re.escape(tag)}_seed(\d+)\.npz$")
    out = {}
    for f in fs:
        m = pat.match(Path(f).name)
        if m:
            out[int(m.group(1))] = Path(f)
    return out


def check_stored_a2(rows, stored_path: Path):
    """Contract (i) for the main tags: E equals the stored A2 ladder records within 1e-12."""
    st = {int(r["seed"]): r["ladder"] for r in json.loads(stored_path.read_text(encoding="utf-8"))["per_seed"]}
    worst = 0.0
    for r in rows:
        a, b = r["policies"]["E"], st[r["seed"]]
        if a["certified"] != b["certified"]:
            raise SystemExit(f"seed {r['seed']}: certified flag differs from {stored_path.name}")
        for k in LADDER_KEYS:
            if k not in b:
                continue
            if isinstance(b[k], bool) or k == "cal_accepted":
                if a[k] != b[k]:
                    raise SystemExit(f"seed {r['seed']}: {k} differs from {stored_path.name}")
            else:
                worst = max(worst, abs(float(a[k]) - float(b[k])))
    if worst > STORED_TOL:
        raise SystemExit(f"E differs from {stored_path.name} by {worst:.3e} > {STORED_TOL}")
    return worst


def build_parser():
    ap = argparse.ArgumentParser(description="S6: constant-level early deferral C vs the manuscript ladder E")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--confirm", action="store_true", help="required for confirmation tags (names ending in _cf)")
    ap.add_argument("--label", default=None, help="re-run before the freeze: writes cc_s6_early_deferral_<tag>_<label>.json")
    ap.add_argument("--results-dir", default=str(RESULTS), help="where dumps and the stored A2 file are read")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.tag.endswith("_cf") and not a.confirm:
        raise SystemExit(f"REFUSED: {a.tag} is a confirmation tag; pass --confirm (plan v10 section 3.4)")
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    rd, od = Path(a.results_dir), Path(a.out_dir)
    name = f"cc_s6_early_deferral_{a.tag}" + (f"_{a.label}" if a.label else "") + ".json"
    out_path = od / name
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    files = seed_files(rd / "instances", a.tag)
    if sorted(files) != TAG_SEEDS[a.tag]:
        raise SystemExit(f"REFUSED: dump seeds {sorted(files)} differ from the plan {TAG_SEEDS[a.tag]}")
    print(f"S6 [{a.tag}] seeds {TAG_SEEDS[a.tag][0]}..{TAG_SEEDS[a.tag][-1]} eta_def={ETA_DEF} "
          f"threads={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    rows = []
    for s in TAG_SEEDS[a.tag]:
        d = np.load(files[s])
        if int(d["seed"]) != s:
            raise SystemExit(f"seed field {int(d['seed'])} differs from file name {files[s].name}")
        row = analyse_seed(d)
        rows.append(row)
        f = row["policies"]
        txt = " | ".join(f"{P} " + (f"cov {f[P]['test_cov']:.4f} shots {f[P]['test_shots']:.1f}" if f[P]["certified"]
                                    else "not certified") for P in POLICIES)
        print(f"  seed {s:2d} {txt} | r {row['q1']['r']:+.4f} c {row['q1']['c']:+.4f}", flush=True)
    stored_check = None
    if not a.tag.endswith("_cf"):
        stored = rd / f"cc_a2_real_task_gain_{a.tag}.json"
        stored_check = {"file": stored.name, "max_abs_diff": check_stored_a2(rows, stored)}
    out = {"config": {"tag": a.tag, "plan": "docs/03_protocols/06_audit_response_plan_v10.md section 3 (S6)",
                      "role": ("confirmation (judged once per dataset)" if a.tag.endswith("_cf") else
                               "exploratory (test split already opened); not a judgement"),
                      "seeds": TAG_SEEDS[a.tag], "eta_def": ETA_DEF, "policies": list(POLICIES),
                      "lambda_grid": [float(x) for x in E2.LAMBDA_GRID], "dshot_grid": [float(x) for x in E2.DSHOT_GRID],
                      "L_family": E2.L_FAMILY, "alpha_scale": A2.ALPHA_SCALE,
                      "streams": {"cal": "E2.ladder_sim(p_cal, default_rng(1000+seed)), shared by E, O, C",
                                  "test": "E2.ladder_sim(p_test, default_rng(2000+seed)), shared by E, O, C",
                                  "fixed": "analyze_seed(d)['fixed'] (its own fresh generators per budget)"},
                      "tie_rule": "largest calibration acceptance; ties to the smallest delta_shot, then the smallest "
                                  "lambda (E2.certify loop order, strict inequality)",
                      "stop_reasons": {"n_accepted": "accepted at some stage",
                                       "n_early_deferral": "not accepted, stopped before the last stage (< 1024 shots)",
                                       "n_not_accepted_at_last_stage": "not accepted and used 1024 shots (unresolved, "
                                                                       "or for E deferred by its rule at the last "
                                                                       "stage: same shots and outcome)"},
                      "q1_criteria_for_confirmation_tags": {"mean_r_min": Q1_MEAN_R_MIN, "seed_r_min": Q1_R_SEED_MIN,
                                                            "count_r": Q1_COUNT_R, "mean_c_min": Q1_MEAN_C_MIN,
                                                            "seed_c_bad": Q1_C_SEED_BAD, "count_c_max": Q1_COUNT_C}},
           "provenance": {"script_and_modules_sha256": {m: sha256_file(HERE / m) for m in MODULES},
                          "dumps_sha256": {files[s].name: sha256_file(files[s]) for s in TAG_SEEDS[a.tag]},
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
           "checks": {"E_equals_analyze_seed_ladder_in_process": "exact, every seed (run aborts otherwise)",
                      "E_vs_stored_A2": stored_check},
           "summary": summarise(rows, a.tag), "per_seed": rows}
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(out_path)
    print(f"wrote {out_path}")
    return out


if __name__ == "__main__":
    main()
