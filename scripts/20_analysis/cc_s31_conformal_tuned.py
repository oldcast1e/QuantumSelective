# -*- coding: utf-8 -*-
"""S31 - the conformal reject option (A4's B3) with its level tuned to the target by the label-free singleton-error estimate.

Plan:  docs/03_protocols/06_audit_response_plan_v15.md section 3 (final; its SHA-256 is checked at every run and the run is
       refused when it differs)
Audit: docs/05_review/31_fable_audit_plan_v15.md (required changes R7 to R10, R14; implementer traps 22 to 29)

Source: Szabadvary et al., arXiv:2506.21802v1 (local text thesis/raw/Classification with reject option Distribution-free error
  guarantees via conformal prediction.md; page numbers are the printed "Page k of 18"). Singleton error probability
  sigma = (eps - P(E)) / P(S), eq. (16), p. 6; label-free estimate sigma_hat(eps) = (n eps - e) / s with n the number of predicted
  objects and e, s their empty and singleton sets, eq. (17), p. 6, and the conclusions, p. 11, where it is computed on the objects
  to be predicted (the test batch; also p. 17). Eqs. (54), (55), p. 17, are the training-conditional variant (eq. (48)) and are
  not used. The paper gives no algorithm for tuning the level to a target; it recommends the smaller level when two levels give
  the same number of singletons (pp. 7 and 11). The selection rule below is therefore this paper's rule built on the source's
  estimate. The bibliography key szabadvary2025reject points to the journal version; equation numbers are to be checked against it
  before they are written in the manuscript.

Definitions:
  prediction sets: A4's B3 unchanged (`cc_a4_baselines.b3_conformal`: QCP score, conformal quantile of the calibration scores,
    counts after M shots), with A4's records: one shared test trajectory A4.test_stream(p_test, seed) (default_rng(2000 + seed),
    ladder increments) and one calibration trajectory A4.make_stream(p_cal, 1000, seed); the counts at M are its first M shots.
  level grid: eps = k / 1000, k = 1, ..., 400 (built from the integer k; A4's six levels 0.05, ..., 0.30 are on it).
  estimate: e_hat(eps) = (n eps - e(eps)) / s(eps); n = number of inputs used for the estimate, e and s = their empty and
    singleton sets; s = 0 -> eps is not a candidate (an infinite quantile Q makes every set hold both labels, so s = 0).
  V1 (representative): estimate on the calibration inputs with the calibration record (A4.b3_conformal(k_cal, y_cal, k_cal, M,
    eps)). The quantile is set with the labels of the same inputs, which differs from the source's use.
  V2 (reported with V1): estimate on the test inputs without labels with the test record (the source's use); the level selection
    uses the test inputs.
  selection (V1 and V2): among the candidates with e_hat(eps) <= alpha, the eps with the largest singleton fraction of the
    estimation inputs; ties -> the smaller eps (source p. 7). No candidate -> no answer (test coverage 0).
  evaluation: test answer rate (coverage), error rate of the answers (selective risk), and whether the risk exceeds the seed's
    alpha; M in {64, 128, 256, 512, 1024}, the representative M = 256.
  comparison: the fixed budget pi_M certified on the comparison grid (stored S11 `fixed9[str(M)]`; its shots are one fresh
    draw of M shots, so it shares the record with V1 / V2 only at M = 64, and at other M the two are different draws of the same
    distribution). pi_M's risk exceeds the target where `test_risk_held` is false. Same-seed coverage difference V1 - pi_M (and
    V2 - pi_M), pi_M uncertified -> 0, with a two-sided 95% t interval.

Regression (any difference stops the run without output):
  tags with an A4 result (q12_ts, sb_ts): for the six A4 levels x five M, the test coverage, selective risk, Q, frac_empty,
    frac_singleton and the test-batch estimate equal the stored results/cc_a4_baselines_<tag>.json values (sigma_hat_marginal for
    the estimate) within 1e-12.
  all tags: A4's record at M = 64 is E2.fixed_sim's M = 64 draw, so the stored S11 `fixed9["64"]` (lambda, delta_shot) applied
    with E2.fixed_decide to the M = 64 counts of A4's calibration and test records reproduces the stored calibration acceptance,
    test coverage, test risk and held flag (an uncertified fixed9["64"] must stay uncertified under E2.certify on A4's record).
    The other three tags are marked "no A4 regression reference (record checked by the M = 64 comparison)".

Usage:  python scripts/20_analysis/cc_s31_conformal_tuned.py --tag q12_ts [--workers 2] [--checks-only] [--label X]
Tag registration lives in TAG_SEEDS and DATASET so that a thin runner (run_s29_s31.py) adds the third dataset before main().
Outputs are created exclusively and never overwritten. CPU only (numpy / scipy), one BLAS thread per process.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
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
import cc_a4_baselines as A4  # noqa: E402  (b3_conformal, test_stream, make_stream, _f)
import cc_e2_heterogeneity as E2  # noqa: E402  (frozen; fixed_decide, certify)
import cc_s6_early_deferral as S6  # noqa: E402  (frozen; describe)
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, seed_files, sha256_file, run_tasks, summ)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (write_exclusive, interval_side)

PLAN = "docs/03_protocols/06_audit_response_plan_v15.md section 3 (S31)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v15.md"
PLAN_SHA256 = "e7df56e7a9242bbbd05deffc5569f7db2efdfa3bb765d5dcf399729e401cc4b3"
AUDIT_REL = "docs/05_review/31_fable_audit_plan_v15.md"
AUDIT_SHA256 = "20c6987873befc5015f0a252201b3d663ccc7e697a199344a707b90bd4d95da1"
SOURCE = {"text": "thesis/raw/Classification with reject option Distribution-free error guarantees via conformal prediction.md",
          "version": "arXiv:2506.21802v1 (26 Jun 2025); page numbers are the printed 'Page k of 18'",
          "bib_key": "szabadvary2025reject (journal version; equation numbers to be checked against it before use in the "
                     "manuscript)",
          "confirmed": {"eq16_sigma": "sigma = (eps - P(E)) / P(S), eq. (16), printed p. 6 (Proposition 2)",
                        "eq17_estimate": "(n eps - e) / s, eq. (17), printed p. 6; conclusions, printed p. 11: computed on many "
                                         "predicted objects without their labels",
                        "test_batch": "printed p. 17 (appendix B.2): 'Say we have a test set of size n'",
                        "eq54_55": "training-conditional variant with eps~ of eq. (48), printed p. 17; not used",
                        "tie_rule": "same number of singletons -> the smaller level, printed p. 7 (section 6.1) and p. 11"}}

# ---- tag registration (a thin runner may add entries; nothing else needs to change) -----------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb"}
MAIN_TAGS = ("q12_ts", "sb_ts")
A4_TAGS = ("q12_ts", "sb_ts")

# ---- fixed definitions (plan section 3) -------------------------------------------------------------------------------
K_GRID = list(range(1, 401))                           # eps = k / 1000
EPS_DEN = 1000
A4_K = (50, 100, 150, 200, 250, 300)                   # A4's six levels 0.05 .. 0.30
MS = (64, 128, 256, 512, 1024)
M_REP = 256
VARIANTS = ("V1", "V2")
TOL = 1e-12
KEY = "-"
assert tuple(k / EPS_DEN for k in A4_K) == tuple(A4.B3_EPS) and MS == tuple(A4.B3_MS)


# ------------------------------------------------------------------------------------- pure helpers
def eps_of(k: int) -> float:
    return k / EPS_DEN


def estimate(n: int, eps: float, e: int, s: int):
    """e_hat = (n eps - e) / s (source eq. (17)); None when s = 0 (not a candidate)."""
    return (n * eps - e) / s if s else None


def select_level(ks, singles, estimates, alpha: float):
    """Index into ks of the selected level: among e_hat <= alpha (s > 0), the largest singleton count; ties -> the smaller eps.
    Returns (index or None, number of candidates). ks must be ascending."""
    assert all(ks[i] < ks[i + 1] for i in range(len(ks) - 1))
    cand = [i for i, (s, e) in enumerate(zip(singles, estimates)) if s > 0 and e is not None and e <= alpha]
    if not cand:
        return None, 0
    best = max(singles[i] for i in cand)
    return min(i for i in cand if singles[i] == best), len(cand)


def level_scan(k_cal, y_cal, k_test, y_test, M: int, ks=K_GRID) -> dict:
    """Per level: estimation counts of V1 (calibration inputs) and V2 (test inputs), and the test outcome of the level's sets."""
    y_cal = np.asarray(y_cal).astype(int)
    y_test = np.asarray(y_test).astype(int)
    n_cal, n_test = len(y_cal), len(y_test)
    out = {k_: [] for k_ in ("s1", "e1", "est1", "s2", "e2", "est2", "n_acc", "n_err", "Q")}
    for k in ks:
        eps = eps_of(k)
        r1 = A4.b3_conformal(k_cal, y_cal, k_cal, M, eps)
        r2 = A4.b3_conformal(k_cal, y_cal, k_test, M, eps)
        e1, s1 = int((r1["size"] == 0).sum()), int(r1["accept"].sum())
        e2, s2 = int((r2["size"] == 0).sum()), int(r2["accept"].sum())
        acc = r2["accept"]
        out["s1"].append(s1)
        out["e1"].append(e1)
        out["est1"].append(estimate(n_cal, eps, e1, s1))
        out["s2"].append(s2)
        out["e2"].append(e2)
        out["est2"].append(estimate(n_test, eps, e2, s2))
        out["n_acc"].append(int(acc.sum()))
        out["n_err"].append(int((r2["pred"][acc] != y_test[acc]).sum()))
        out["Q"].append(r2["Q"])
    out.update({"ks": list(ks), "n_cal": n_cal, "n_test": n_test})
    return out


def variant_record(scan: dict, variant: str, alpha: float) -> dict:
    s_key, e_key, est_key, n_est = (("s1", "e1", "est1", scan["n_cal"]) if variant == "V1"
                                    else ("s2", "e2", "est2", scan["n_test"]))
    i, n_cand = select_level(scan["ks"], scan[s_key], scan[est_key], alpha)
    if i is None:
        return {"selected": False, "n_candidates": 0, "selected_k": None, "selected_eps": None, "test_cov": 0.0,
                "test_n_accepted": 0, "test_n_errors": 0, "test_risk": None, "answered": False,
                "risk_above_alpha": False}
    n_acc, n_err = scan["n_acc"][i], scan["n_err"][i]
    risk = (n_err / n_acc) if n_acc else None
    return {"selected": True, "n_candidates": n_cand, "selected_k": scan["ks"][i], "selected_eps": eps_of(scan["ks"][i]),
            "estimation_n": n_est, "estimation_singletons": scan[s_key][i], "estimation_empty": scan[e_key][i],
            "estimation_singleton_frac": scan[s_key][i] / n_est, "estimate_sigma_hat": scan[est_key][i],
            "Q": A4._f(scan["Q"][i]), "test_cov": n_acc / scan["n_test"], "test_n_accepted": n_acc, "test_n_errors": n_err,
            "test_risk": risk, "answered": bool(n_acc > 0), "risk_above_alpha": bool(risk is not None and risk > alpha)}


def paired_summary(values) -> dict:
    x = [float(v) for v in values]
    if not x:
        return {"n": 0, "mean": None, "sd": None, "ci95_t": None, "status": "no seeds"}
    s = S17.summ(x)
    out = {"n": s["n"], "mean": s["mean"], "sd": s["sd"], "ci95_t": s["ci95_t"], "status": "computed",
           "n_positive": int(sum(v > 0 for v in x)), "n_negative": int(sum(v < 0 for v in x))}
    if s["n"] < 2:
        out.update({"ci95_t": None, "status": "n < 2: no interval"})
    elif s["sd"] == 0:
        out.update({"ci95_t": None, "status": ("all seeds: difference 0" if all(v == 0 for v in x)
                                                else f"all seeds: the same difference {x[0]!r}")})
    out["interval_side"] = S21.interval_side(out["ci95_t"]) if out["ci95_t"] is not None else None
    return out


# ------------------------------------------------------------------------------------- per seed
def _close(a, b, path, bad, tol=TOL):
    if a is None or b is None:
        if not (a is None and b is None):
            bad.append(f"{path}: {a!r} vs stored {b!r}")
        return 0.0
    dif = abs(float(a) - float(b))
    if dif > tol:
        bad.append(f"{path}: {a!r} vs stored {b!r}")
    return dif


def m64_check(cal_stream, test_stream, yc, yt, f64: dict, alpha: float, bad: list) -> dict:
    """A4's M = 64 counts are E2.fixed_sim's draw: the stored fixed9["64"] record must be reproduced on them."""
    kc, kt = cal_stream.at(64), test_stream.at(64)
    if not f64["certified"]:
        b = E2.certify(lambda lam, dsh: E2.fixed_decide(kc, 64, lam, dsh), yc, alpha)
        if b is not None:
            bad.append("M=64: stored fixed9['64'] uncertified but E2.certify certifies on A4's record")
        return {"certified": False, "checked": "uncertified on A4's record (E2.certify)"}
    ac_c, _p = E2.fixed_decide(kc, 64, f64["lambda"], f64["dshot"])
    ac_t, pr_t = E2.fixed_decide(kt, 64, f64["lambda"], f64["dshot"])
    cov = float(ac_t.mean()) if ac_t.any() else 0.0
    risk = float((pr_t[ac_t] != yt[ac_t]).mean()) if ac_t.any() else 0.0
    if int(ac_c.sum()) != int(f64["cal_accepted"]):
        bad.append(f"M=64: calibration acceptance {int(ac_c.sum())} vs stored {f64['cal_accepted']}")
    mx = max(_close(cov, f64["test_cov"], "M=64 test_cov", bad), _close(risk, f64["test_risk"], "M=64 test_risk", bad))
    if bool(risk <= alpha) != bool(f64["test_risk_held"]):
        bad.append("M=64: held flag differs")
    return {"certified": True, "checked": "calibration acceptance, test coverage, test risk, held flag", "max_abs_diff": mx}


def a4_check(scan: dict, M: int, stored_methods: dict, bad: list) -> tuple:
    n_cells, mx = 0, 0.0
    for k in A4_K:
        name = f"B3-conformal (M={M}, eps={eps_of(k)})"
        st = stored_methods[name]
        i = scan["ks"].index(k)
        n = scan["n_test"]
        n_acc, n_err = scan["n_acc"][i], scan["n_err"][i]
        ours = {"coverage": n_acc / n, "selective_risk": (n_err / n_acc) if n_acc else None, "Q": A4._f(scan["Q"][i]),
                "frac_empty": scan["e2"][i] / n, "frac_singleton": scan["s2"][i] / n,
                "sigma_hat_marginal": A4._f(scan["est2"][i]) if scan["s2"][i] else None}
        for key, v in ours.items():
            mx = max(mx, _close(v, st[key], f"A4 M={M} eps={eps_of(k)} {key}", bad))
        n_cells += 1
    return n_cells, mx


def seed_task(t: dict) -> dict:
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    p_test = np.asarray(d["p_exact_test"], float)
    yt = np.asarray(d["y_test"]).astype(int)
    yc = np.asarray(d["y_cal"]).astype(int)
    alpha = A1.alpha_from_dev(d)
    bad = []
    _close(alpha, t["stored_s11"]["alpha"], "alpha vs stored S11", bad)
    stream = A4.test_stream(p_test, seed)
    cal_stream = A4.make_stream(d["p_exact_cal"], A4.SEED_CAL, seed)
    m64 = m64_check(cal_stream, stream, yc, yt, t["stored_s11"]["fixed9"]["64"], alpha, bad)
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): " + " | ".join(bad[:6]))
    rows, a4_cells, a4_mx = {}, 0, 0.0
    for M in MS:
        if t["checks_only"] and t["stored_a4"] is None:
            break                                       # nothing to regress beyond the M = 64 record check
        scan = level_scan(cal_stream.at(M), yc, stream.at(M), yt, M)
        if t["stored_a4"] is not None:
            c_, m_ = a4_check(scan, M, t["stored_a4"], bad)
            a4_cells += c_
            a4_mx = max(a4_mx, m_)
            if bad:
                raise SystemExit(f"REGRESSION FAILED seed {seed} vs stored A4 (no output written): " + " | ".join(bad[:6]))
        if t["checks_only"]:
            continue
        pi = t["stored_s11"]["fixed9"][str(M)]
        pi_rec = {"certified": bool(pi["certified"])}
        if pi["certified"]:
            pi_rec.update({k: pi[k] for k in ("lambda", "dshot", "cal_accepted", "test_cov", "test_risk", "test_risk_held")})
        pi_cov = float(pi["test_cov"]) if pi["certified"] else 0.0
        rec = {"pi_M": pi_rec, "n_levels_with_singletons_V1": int(sum(s > 0 for s in scan["s1"])),
               "n_levels_with_singletons_V2": int(sum(s > 0 for s in scan["s2"]))}
        for V in VARIANTS:
            rec[V] = variant_record(scan, V, alpha)
            rec[f"{V}_minus_pi_M_test_cov"] = rec[V]["test_cov"] - pi_cov
        rows[str(M)] = rec
    return {"seed": seed, "alpha": alpha, "n_cal": int(len(yc)), "n_test": int(len(yt)), "m64_record_check": m64,
            "a4_regression": ({"n_cells": a4_cells, "max_abs_diff": a4_mx} if t["stored_a4"] is not None else None),
            "by_M": rows}


# ------------------------------------------------------------------------------------- summary
def summarise(rows: list) -> dict:
    out = {}
    for M in MS:
        blk = {}
        recs = [r["by_M"][str(M)] for r in rows]
        for V in VARIANTS:
            v = [x[V] for x in recs]
            ans = [x for x in v if x["answered"]]
            sel = [x for x in v if x["selected"]]
            blk[V] = {"n_seeds": len(v), "mean_test_cov_all_seeds_unselected_as_0": float(np.mean([x["test_cov"] for x in v])),
                      "n_answered": len(ans), "mean_test_risk_answered": (float(np.mean([x["test_risk"] for x in ans]))
                                                                          if ans else None),
                      "n_risk_above_alpha_answered": int(sum(x["risk_above_alpha"] for x in ans)),
                      "n_no_selected_level": int(sum(not x["selected"] for x in v)),
                      "n_selected_no_test_answer": int(sum(x["selected"] and not x["answered"] for x in v)),
                      "selected_eps": ({**S6.describe([x["selected_eps"] for x in sel]), "n": len(sel)} if sel else None),
                      "test_cov_minus_pi_M_same_seed": paired_summary([x[f"{V}_minus_pi_M_test_cov"] for x in recs])}
        pi = [x["pi_M"] for x in recs]
        cert = [x for x in pi if x["certified"]]
        blk["pi_M"] = {"n_certified": len(cert), "n_test_risk_held_false": int(sum(not x["test_risk_held"] for x in cert)),
                       "mean_test_cov_all_seeds_uncertified_as_0": float(np.mean([x["test_cov"] if x["certified"] else 0.0
                                                                                  for x in pi])),
                       "mean_test_risk_certified": float(np.mean([x["test_risk"] for x in cert])) if cert else None}
        out[str(M)] = blk
    return out


SENTENCE_TEMPLATE = ("On the main seeds of credit card and Spambase, the conformal reject option tuned to the target with the "
                     "label-free estimate of~\\cite{{szabadvary2025reject}}, computed on the calibration inputs, answers {x} and "
                     "{y} of the inputs at $M{{=}}256$, and its test risk is above the target in {a} and {b} of $20$ seeds "
                     "({c} and {d} for the fixed budget of $256$ shots certified on the comparison grid).")


def sentence_values(outs: dict, digits: int = 3) -> dict:
    """x, y, a, b, c, d of plan section 5 (S31): V1, main seeds, M = 256, Credit Card then Spambase."""
    missing = [t for t in MAIN_TAGS if t not in outs]
    if missing:
        raise ValueError(f"main tags missing: {missing}")
    vals = {}
    for t in MAIN_TAGS:
        b = outs[t]["summary"][str(M_REP)]
        vals[t] = {"x": b["V1"]["mean_test_cov_all_seeds_unselected_as_0"], "a": b["V1"]["n_risk_above_alpha_answered"],
                   "n_answered": b["V1"]["n_answered"], "n_no_selected_level": b["V1"]["n_no_selected_level"],
                   "c": b["pi_M"]["n_test_risk_held_false"], "n_seeds": b["V1"]["n_seeds"]}
    q, s = vals["q12_ts"], vals["sb_ts"]
    fmt = f"{{:.{digits}f}}"
    text = SENTENCE_TEMPLATE.format(x=fmt.format(q["x"]), y=fmt.format(s["x"]), a=q["a"], b=s["a"], c=q["c"], d=s["c"])
    return {"per_tag": vals, "sentence": text, "seeds_without_selected_level": {t: vals[t]["n_no_selected_level"]
                                                                                for t in MAIN_TAGS},
            "twenty_seeds_each": bool(q["n_seeds"] == 20 and s["n_seeds"] == 20)}


# ------------------------------------------------------------------------------------- driver
def free_memory_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().available / 2 ** 30, 2)
    except Exception:
        return None


def thread_env() -> dict:
    return {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def _stored_rows(path: Path, seeds: list):
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = {int(r["seed"]): r for r in blob["per_seed"]}
    if sorted(rows) != list(seeds):
        raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {path.name} differ from the plan {list(seeds)}")
    return blob, rows


def check_plan() -> str:
    got = S17.sha256_file(ROOT / PLAN_REL)
    if got != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {got} differs from the embedded {PLAN_SHA256}")
    return got


def build_parser():
    ap = argparse.ArgumentParser(description="S31: conformal reject tuned to the target with the label-free estimate")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S11 and A4 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (at most 4)")
    ap.add_argument("--min-free-gb", type=float, default=1.0, help="refuse to start with less free memory than this")
    ap.add_argument("--label", default=None, help="writes cc_s31_conformal_tuned_<tag>_<label>.json (a repeated run)")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression checks only; nothing new is printed and nothing is written")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    out_path = od / (f"cc_s31_conformal_tuned_{tag}" + (f"_{a.label}" if a.label else "") + ".json")
    if out_path.exists() and not a.checks_only:
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    plan_sha = check_plan()
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    script_sha = S17.sha256_file(Path(__file__))
    seeds = list(TAG_SEEDS[tag])
    dumps = S17.seed_files(rd / "instances", tag)
    if sorted(dumps) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {seeds}")
    paths = {"s11": rd / f"cc_s11_fine_fixed_{tag}.json"}
    stored = {"s11": _stored_rows(paths["s11"], seeds)}
    a4_rows = None
    if tag in A4_TAGS:
        paths["a4"] = rd / f"cc_a4_baselines_{tag}.json"
        stored["a4"] = _stored_rows(paths["a4"], seeds)
        a4_rows = stored["a4"][1]
    mem0 = free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")

    def log(msg):
        print(msg, flush=True)

    t0 = time.time()
    t_start = _dt.datetime.now().isoformat(timespec="seconds")
    log(f"S31 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads={thread_env()} | free memory "
        f"{mem0} GB | plan SHA-256 matches | A4 reference {'yes' if a4_rows else 'no'} | "
        f"{'CHECKS ONLY' if a.checks_only else 'full run'} | start {t_start}")
    tasks = []
    for s in seeds:
        a4m = None
        if a4_rows is not None:
            a4m = {f"B3-conformal (M={M}, eps={eps_of(k)})": a4_rows[s]["methods"][f"B3-conformal (M={M}, eps={eps_of(k)})"]
                   for M in MS for k in A4_K}
        tasks.append({"h": KEY, "seed": s, "dump": str(dumps[s]), "checks_only": a.checks_only,
                      "stored_s11": {k: stored["s11"][1][s][k] for k in ("alpha", "fixed9")}, "stored_a4": a4m})
    res = S17.run_tasks(seed_task, tasks, a.workers, "seeds", log)
    rows = [res[(KEY, s)] for s in seeds]
    # ---- every regression check has passed (a failed check raised before this line)
    regression = {
        "m64_record_equals_stored_S11_fixed9_64": {
            "compared": "stored fixed9['64'] (lambda, delta_shot) with E2.fixed_decide on the M = 64 counts of A4's calibration "
                        "and test records: calibration acceptance, test coverage, test risk, held flag (uncertified: E2.certify "
                        "on A4's record certifies nothing)", "n_seeds": len(rows),
            "n_certified_checked": int(sum(r["m64_record_check"]["certified"] for r in rows)), "tolerance": TOL, "pass": True}}
    if a4_rows is not None:
        regression["a4_six_levels_five_M_equal_stored_A4"] = {
            "compared": "coverage, selective_risk, Q, frac_empty, frac_singleton and the test-batch estimate vs "
                        "sigma_hat_marginal of cc_a4_baselines_<tag>.json", "n_cells": int(sum(r["a4_regression"]["n_cells"]
                                                                                             for r in rows)),
            "max_abs_diff": max(r["a4_regression"]["max_abs_diff"] for r in rows), "tolerance": TOL, "pass": True}
    else:
        regression["a4_six_levels_five_M_equal_stored_A4"] = {
            "status": "no A4 regression reference (record checked by the M = 64 comparison)"}
    log("  PASS " + "; ".join(f"{k}: " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk not in ("compared", "pass"))
                              for k, v in regression.items()))
    if a.checks_only:
        log(f"checks only: all checks pass ({time.time() - t0:.1f}s); nothing new printed, nothing written")
        return {"regression": regression}
    summary = summarise(rows)
    fz1 = S17.frozen_state()
    if not all(v_["match"] for v_ in fz1.values()):
        raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                         + ", ".join(k for k, v_ in fz1.items() if not v_["match"]))
    if S17.sha256_file(Path(__file__)) != script_sha or S17.sha256_file(ROOT / PLAN_REL) != PLAN_SHA256:
        raise SystemExit("ABORT (no output written): the script or the plan changed during the run")
    regression["frozen_files_sha256"] = {"before": fz0, "after": fz1, "all_equal_D21_before_and_after": True}
    mh = S17.module_hashes()
    mh["sha256"][Path(__file__).name] = script_sha
    src = ROOT.parents[1] / SOURCE["text"]
    config = {
        "tag": tag, "dataset": DATASET.get(tag), "plan": PLAN, "audit": AUDIT_REL, "seeds": seeds, "source": SOURCE,
        "role": ("confirmation seeds: descriptive values (already opened test split; no verdict is re-judged)"
                 if tag.endswith("_cf") else ("main tag" if tag in MAIN_TAGS else
                                              "third dataset: descriptive values, not a judged item (D44 verdict unchanged)")),
        "level_grid": "eps = k / 1000, k = 1..400 (from the integer k)", "Ms": list(MS), "M_representative": M_REP,
        "estimate": "e_hat(eps) = (n eps - e) / s over the estimation inputs (n = their number, not n + 1); s = 0 -> not a "
                    "candidate; eqs. (54), (55) not used",
        "V1": "representative: estimate on the calibration inputs with the calibration record "
              "(A4.b3_conformal(k_cal, y_cal, k_cal, M, eps)); the quantile is set with the labels of the same inputs, which "
              "differs from the source's use",
        "V2": "estimate on the test inputs without labels and the test record (the source's use); the level selection uses the "
              "test inputs",
        "selection": "among e_hat <= alpha, the largest singleton fraction of the estimation inputs; ties -> the smaller eps; no "
                     "candidate -> no answer (coverage 0)",
        "evaluation": "test answer rate, error rate of the answers, risk above the seed's alpha; mean risk and the count above "
                      "alpha over the seeds with at least one answer; mean coverage over all seeds (no selected level -> 0)",
        "predictor": "A4's B3: QCP histogram score with w_m = 1, non-randomized split conformal; singletons answered",
        "records": "A4's shared test trajectory (default_rng(2000 + seed), ladder increments) and calibration trajectory "
                   "(default_rng(1000 + seed)); counts after the first M shots",
        "comparison": "pi_M = the fixed budget certified on the comparison grid (stored S11 fixed9[str(M)], 28 lambda x 3 "
                      "delta_shot, Bonferroni delta/84). Its shots are one fresh draw of M shots; V1 / V2 read the first M shots "
                      "of A4's shared record, so the records coincide only at M = 64 and are different draws of the same "
                      "distribution at the other M. pi_M's risk above the target = test_risk_held false. Same-seed coverage "
                      "difference V - pi_M, pi_M uncertified -> 0, two-sided 95% t interval (sd 0 -> no interval)",
        "estimate_reading": "e_hat is an estimate; it is not used as a bound or a guarantee",
        "alpha_scale": A1.ALPHA_SCALE}
    out = {"config": config,
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}", "script_sha256": script_sha,
                          "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
                          "command_line": [Path(sys.executable).name] + (list(argv) if argv is not None else sys.argv[1:]),
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "thread_env": thread_env(), "workers": a.workers,
                          "free_memory_gb_at_start": mem0,
                          "plan_sha256": plan_sha, "plan_sha256_embedded": PLAN_SHA256,
                          "audit_sha256": S17.sha256_file(ROOT / AUDIT_REL) if (ROOT / AUDIT_REL).exists() else None,
                          "audit_sha256_embedded": AUDIT_SHA256,
                          "source_text_sha256": S17.sha256_file(src) if src.exists() else None, "modules": mh,
                          "stored_file_sha256": {p.name: S17.sha256_file(p) for p in paths.values()},
                          "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": regression, "summary": summary, "per_seed": rows}
    S21.write_exclusive(out_path, out)
    for M in MS:
        b = summary[str(M)]
        log(f"  M={M:>4} V1 cov {b['V1']['mean_test_cov_all_seeds_unselected_as_0']:.4f} above {b['V1']['n_risk_above_alpha_answered']}"
            f"/{b['V1']['n_answered']} none {b['V1']['n_no_selected_level']} | V2 cov "
            f"{b['V2']['mean_test_cov_all_seeds_unselected_as_0']:.4f} above {b['V2']['n_risk_above_alpha_answered']}/"
            f"{b['V2']['n_answered']} none {b['V2']['n_no_selected_level']} | pi_M certified {b['pi_M']['n_certified']} held "
            f"false {b['pi_M']['n_test_risk_held_false']}")
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
