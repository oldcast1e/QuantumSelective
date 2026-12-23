# -*- coding: utf-8 -*-
"""S24 verdict: the four confirmatory criteria P1 to P4 of plan docs/03_protocols/06_audit_response_plan_v14.md
section 3.4 (after the audit's R9), computed once from the analysis chain's output files, plus the reported items.

  P1 (testing procedure)  S8 `summary.paired_vs_bonf_d360.fs_d54["256"]`: seeds deployed by both fs_d54 (delta/3) and
                          bonf_d360 (delta) at B = 256, same-seed test coverage difference; holds iff the mean is > 0 and
                          the lower end of the two-sided 95% t interval is > 0. n is reported; if n < 20 the 20-seed values
                          with coverage 0 for the undeployed side are reported too.
  P2 (certification, risk) S8 `summary.procedures.fs_d54`: certified_seeds == 20 and deployed_seeds == 20 at all five
                          budgets; test_risk_above_alpha per budget is reported (not part of the rule).
  P3 (shots at equal coverage) S18 definition; judged only if the ladder family is certified in all 20 seeds (S11
                          per_seed[].ladder.certified); holds iff mean r = B / M_eq and the upper end of its 95% t interval
                          are < 0.5. Otherwise not held, and the certified seeds' values (runner output
                          cc_s24_s18_certified_subset_<tag>.json) are reported.
  P4 (early deferral)     S6 per_seed q1.r and q1.c: mean r >= 0.10, #{r >= 0.05} >= 16, mean c >= -0.002,
                          #{c < -0.005} <= 2 (all four). Computed here because S6's main() evaluates them for _cf tags only.

Every criterion is also recomputed from the per-seed records and checked against the stored summary of the same file
(exact), and the run stops without output on a difference.

Modes:
  --tag mg_ts | ht_ts        reads results/, writes results/cc_s24_verdict_<tag>.json (exclusive create, once)
  --validate                 before the freeze, on stored existing results: P1, P2, P3 on sb_ts and q12_ts reproduce the
                             stored summaries; P4 on sb_ts_cf reproduces the stored summary.q1.criteria. Writes nothing.
  --dry-tag sb_ts|q12_ts --results-dir D --out-dir O   the verdict on a dry chain's temporary outputs (O outside results/)

CPU only, stored values only (no shot draws).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                           # noqa: E402
import datetime as _dt                                    # noqa: E402
import hashlib                                            # noqa: E402
import json                                               # noqa: E402
import platform                                           # noqa: E402
import sys                                                # noqa: E402
from pathlib import Path                                  # noqa: E402

import numpy as np                                        # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_s6_early_deferral as S6                         # noqa: E402  (frozen: constants and t_interval)
import cc_s17_frontier_gap as S17                         # noqa: E402  (summ, the S18 summary function)
from cc_s3_confirm_summary import c2_for_budget           # noqa: E402  (S8's paired-difference definition)

PLAN = "docs/03_protocols/06_audit_response_plan_v14.md section 3.4 (S24 criteria P1 to P4, after R9)"
THIRD = {"mg_ts": "mg_ctl", "ht_ts": "ht_ctl"}
DRY = {"sb_ts": "sb_ctl", "q12_ts": "q12_ctl"}
N_SEEDS = 20
BUDGETS = ("64", "128", "256", "512", "1024")
P1_BUDGET = "256"
P1_PROC, P1_BASE = "fs_d54", "bonf_d360"
P3_LIMIT = 0.5
P4_MEAN_R_MIN, P4_R_SEED_MIN, P4_COUNT_R_MIN = 0.10, 0.05, 16
P4_MEAN_C_MIN, P4_C_SEED_BAD, P4_COUNT_C_MAX = -0.002, -0.005, 2
# the plan's P4 constants are S6's Q1 constants for 20 seeds
assert (P4_MEAN_R_MIN, P4_R_SEED_MIN, P4_MEAN_C_MIN, P4_C_SEED_BAD) == (
    S6.Q1_MEAN_R_MIN, S6.Q1_R_SEED_MIN, S6.Q1_MEAN_C_MIN, S6.Q1_C_SEED_BAD)
assert (P4_COUNT_R_MIN, P4_COUNT_C_MAX) == (S6.Q1_COUNT_R["sb"], S6.Q1_COUNT_C["sb"])


class Mismatch(SystemExit):
    pass


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"REFUSED: input {path} is missing")
    return json.loads(path.read_text(encoding="utf-8"))


def _eq(a, b, what: str) -> None:
    if a != b:
        raise Mismatch(f"STOP (no output): recomputed {what} {a!r} differs from the stored {b!r}")


# ------------------------------------------------------------------------------------- criteria
def criterion_p1(s8: dict, n_expected: int = N_SEEDS) -> dict:
    stored = s8["summary"]["paired_vs_bonf_d360"][P1_PROC][P1_BUDGET]
    deltas, seeds, d_all = [], [], []
    for r in s8["per_seed"]:
        a = r["procedures"][P1_PROC]["by_budget"].get(P1_BUDGET)
        b = r["procedures"][P1_BASE]["by_budget"].get(P1_BUDGET)
        if a is not None and b is not None:
            deltas.append(a["test_cov"] - b["test_cov"])
            seeds.append(r["seed"])
        d_all.append((a["test_cov"] if a is not None else 0.0) - (b["test_cov"] if b is not None else 0.0))
    c = c2_for_budget(deltas)
    for k in ("n", "mean", "sd", "ci_low", "ci_high", "status"):
        _eq(c[k], stored[k], f"P1 {k}")
    _eq(seeds, stored["seeds"], "P1 seeds")
    holds = bool(c["status"] == "computed" and c["mean"] > 0 and c["ci_low"] > 0)
    out = {"definition": "S8 summary.paired_vs_bonf_d360.fs_d54['256']: seeds deployed by both fs_d54 (delta/3) and "
                         "bonf_d360 (delta) at B = 256, test coverage fs_d54 - bonf_d360, two-sided 95% t interval; "
                         "holds iff mean > 0 and lower end > 0",
           "n": c["n"], "seeds": seeds, "mean": c["mean"], "ci95_t": [c["ci_low"], c["ci_high"]], "sd": c["sd"],
           "status": c["status"], "holds": holds, "recomputed_from_per_seed_equals_stored_summary": True}
    if c["n"] < n_expected:
        c20 = c2_for_budget(d_all)
        out["reported_all_seeds_zero_if_undeployed"] = {"n": c20["n"], "mean": c20["mean"],
                                                        "ci95_t": [c20["ci_low"], c20["ci_high"]],
                                                        "status": c20["status"]}
    return out


def criterion_p2(s8: dict, n_expected: int = N_SEEDS) -> dict:
    proc = s8["summary"]["procedures"][P1_PROC]
    rows = s8["per_seed"]
    cert = int(sum(r["procedures"][P1_PROC]["n_certified"] > 0 for r in rows))
    _eq(cert, proc["certified_seeds"], "P2 certified_seeds")
    by = {}
    for B in BUDGETS:
        sel = [(r, r["procedures"][P1_PROC]["by_budget"].get(B)) for r in rows]
        dep = [(r, x) for r, x in sel if x is not None]
        over = [r["seed"] for r, x in dep if x["test_risk"] is not None and x["test_risk"] > r["alpha"]]
        st = proc["by_budget"][B]
        _eq(len(dep), st["deployed_seeds"], f"P2 deployed_seeds B={B}")
        _eq(len(over), st["test_risk_above_alpha"], f"P2 test_risk_above_alpha B={B}")
        by[B] = {"deployed_seeds": len(dep), "test_risk_above_alpha": len(over), "seeds_test_risk_above_alpha": over,
                 "mean_test_cov": st["mean_test_cov"], "mean_test_risk": st["mean_test_risk"],
                 "mean_test_cost": st["mean_test_cost"]}
    holds = bool(cert == n_expected and all(by[B]["deployed_seeds"] == n_expected for B in BUDGETS))
    return {"definition": "S8 summary.procedures.fs_d54: certified_seeds == 20 and deployed_seeds == 20 at B = 64, 128, "
                          "256, 512, 1024 (test_risk_above_alpha per budget is a reported item)",
            "n_seeds": len(rows), "certified_seeds": cert, "by_budget": by, "holds": holds,
            "recomputed_from_per_seed_equals_stored_summary": True}


def criterion_p3(s11: dict, s18: dict | None, subset: dict | None, n_expected: int = N_SEEDS) -> dict:
    lad = {int(r["seed"]): bool(r["ladder"]["certified"]) for r in s11["per_seed"]}
    unc = sorted(s for s, c in lad.items() if not c)
    base = {"definition": "S18: ladder family certified on the comparison grid (S11 per_seed[].ladder), exact test "
                          "probabilities, M_eq = first M in 1..4096 reaching the ladder's exact coverage (4096 if not "
                          "reached), r = B / M_eq; judged only if the ladder is certified in all 20 seeds; holds iff the "
                          "mean of r and the upper end of its 95% t interval are < 0.5",
            "ladder_certified_seeds": len(lad) - len(unc), "ladder_uncertified_seeds": unc}
    if unc or len(lad) != n_expected:
        rep = None
        if subset is not None:
            rep = {"file": "cc_s24_s18_certified_subset", "seeds_used": subset["config"]["seeds_used"],
                   "r": subset["summary"]["r"] if subset["summary"] else None,
                   "M_eq": subset["summary"]["M_eq"] if subset["summary"] else None,
                   "B": subset["summary"]["B"] if subset["summary"] else None}
        return {**base, "holds": False, "judged": False,
                "reason": "the ladder is not certified in every seed (plan 3.4: P3 does not hold)",
                "reported_certified_seeds": rep}
    if s18 is None:
        raise SystemExit("REFUSED: every ladder is certified but the S18 output is missing")
    rows = s18["per_seed"]
    _eq([int(x["seed"]) for x in rows], sorted(lad), "P3 S18 seeds")
    r = [x["r"] for x in rows]
    sm = S17.summ(r)
    st = s18["summary"]["r"]
    for k in ("n", "mean", "sd", "ci95_t", "df"):
        _eq(sm[k], st[k], f"P3 r {k}")
    holds = bool(sm["mean"] < P3_LIMIT and sm["ci95_t"][1] < P3_LIMIT)
    return {**base, "judged": True, "n": sm["n"], "mean_r": sm["mean"], "ci95_t": sm["ci95_t"], "sd": sm["sd"],
            "holds": holds, "M_eq_mean": s18["summary"]["M_eq"]["mean"], "B_mean": s18["summary"]["B"]["mean"],
            "seeds_not_reached_at_m_cap": s18["summary"]["seeds_not_reached_at_m_cap"],
            "ratio_of_means": s18["summary"]["ratio_of_means"]["mean_B_over_mean_M_eq"],
            "recomputed_from_per_seed_equals_stored_summary": True}


def criterion_p4(s6: dict, n_expected: int = N_SEEDS) -> dict:
    rows = s6["per_seed"]
    r = [float(x["q1"]["r"]) for x in rows]
    c = [float(x["q1"]["c"]) for x in rows]
    tr, tc = S6.t_interval(r), S6.t_interval(c)
    n_r = int(sum(v >= P4_R_SEED_MIN for v in r))
    n_c = int(sum(v < P4_C_SEED_BAD for v in c))
    q1 = s6["summary"]["q1"]
    _eq(tr["mean"], q1["r"]["mean"], "P4 mean r")
    _eq(tc["mean"], q1["c"]["mean"], "P4 mean c")
    _eq(n_r, q1["n_r_ge_0.05"], "P4 count r >= 0.05")
    _eq(n_c, q1["n_c_lt_-0.005"], "P4 count c < -0.005")
    cond = {"a_mean_r_ge_0.10": bool(tr["mean"] >= P4_MEAN_R_MIN),
            "b_count_r_ge_0.05": bool(n_r >= P4_COUNT_R_MIN),
            "c_mean_c_ge_-0.002": bool(tc["mean"] >= P4_MEAN_C_MIN),
            "d_count_c_lt_-0.005": bool(n_c <= P4_COUNT_C_MAX)}
    cond["all_four"] = bool(all(cond.values()))
    return {"definition": "S6 per_seed q1.r (1 - C test shots / E test shots if both certified, else 0) and q1.c (C test "
                          "coverage - E test coverage, uncertified side 0): mean r >= 0.10, #{r >= 0.05} >= 16, "
                          "mean c >= -0.002, #{c < -0.005} <= 2",
            "n_seeds": len(rows), "seeds": [int(x["seed"]) for x in rows], "n_seeds_expected": n_expected,
            "mean_r": tr["mean"], "ci95_t_r": tr["ci95_t"], "n_r_ge_0.05": n_r,
            "mean_c": tc["mean"], "ci95_t_c": tc["ci95_t"], "n_c_lt_-0.005": n_c,
            "certification_cases": q1["certification_cases"], "conditions": cond,
            "holds": bool(cond["all_four"] and len(rows) == n_expected),
            "s6_stored_criteria_field": q1["criteria"]}


# ------------------------------------------------------------------------------------- reported items
def _gain_block(g: dict) -> dict:
    return {k: g[k] for k in ("mean", "ci95_t", "n_positive", "interval_side") if k in g}


def reported_items(tag: str, control: str, rd: Path, s8: dict) -> dict:
    out = {}
    merged = rd / f"cc_{tag}.json"
    if merged.exists():
        runs = load(merged)["runs"]
        v = [r["vqc"]["test_acc"] for r in runs]
        lr = [r["classical"]["logreg"]["test_acc"] for r in runs]
        out["test_accuracy_vs_logistic_regression"] = {
            "file": merged.name, "n": len(runs), "vqc_test_acc_mean": float(np.mean(v)),
            "logreg_test_acc_mean": float(np.mean(lr)),
            "vqc_minus_logreg": S6.t_interval([a - b for a, b in zip(v, lr)]),
            "vqc_test_bacc_mean": float(np.mean([r["vqc"]["test_bacc"] for r in runs])),
            "logreg_test_bacc_mean": float(np.mean([r["classical"]["logreg"]["test_bacc"] for r in runs]))}
    else:
        out["test_accuracy_vs_logistic_regression"] = f"not available ({merged.name} missing)"
    pv = s8["summary"]["paired_vs_bonf_d360"]["fs_d18"][P1_BUDGET]
    out["nominal_level_fs_d18"] = {
        "paired_vs_bonf_d360_B256": {k: pv[k] for k in ("n", "mean", "ci_low", "ci_high", "status")},
        "by_budget": {B: {k: s8["summary"]["procedures"]["fs_d18"]["by_budget"][B][k]
                          for k in ("deployed_seeds", "mean_test_cov", "test_risk_above_alpha")} for B in BUDGETS}}
    p = rd / f"cc_s11_fine_fixed_{tag}.json"
    if p.exists():
        g = load(p)["summary"]["gain"]
        out["gains_S11"] = {k: _gain_block(g[k]) for k in ("g5", "g_fine", "g_cal", "g_match")}
    p = rd / f"cc_s7_cost_diagnostics_{tag}.json"
    if p.exists():
        s7 = load(p)
        out["unresolved_margin_mass_S7"] = {"skipped_seeds": s7["config"]["skipped_seeds_ladder_not_certified"],
                                            "U": (s7["summary"] or {}).get("U"),
                                            "C_star": (s7["summary"] or {}).get("C_star")}
    p = rd / f"cc_s14_classwise_{tag}.json"
    if p.exists():
        s14 = load(p)["summary"]
        out["classwise_S14"] = {"B256": s14["wording_rule_numbers_B256"], "by_budget": s14["by_budget"]}
    p = rd / f"cc_s13_common_target_{control}_vs_{tag}.json"
    if p.exists():
        s13 = load(p)["summary"]
        out["scale_control_S13"] = {"wording_rule_fs_d18_B256_value_i": s13["wording_rule"],
                                    "note": "main model minus control, nominal level delta/18 (S13 definition)"}
    for name in ("s20", "s21", "s23"):
        files = sorted(rd.glob(f"cc_{name}_*_{tag}.json"))
        out[f"{name.upper()}_outputs"] = [{"file": f.name, "sha256": sha256_file(f),
                                           "summary": load(f).get("summary")} for f in files] or "not available"
    return out


# ------------------------------------------------------------------------------------- verdict
def compute(tag: str, control: str, rd: Path) -> dict:
    files = {"S8": rd / f"cc_s8_fs_levels_{tag}.json", "S6": rd / f"cc_s6_early_deferral_{tag}.json",
             "S11": rd / f"cc_s11_fine_fixed_{tag}.json"}
    s8, s6, s11 = (load(files[k]) for k in ("S8", "S6", "S11"))
    s18_p = rd / f"cc_s18_equal_coverage_shots_{tag}.json"
    sub_p = rd / f"cc_s24_s18_certified_subset_{tag}.json"
    s18 = load(s18_p) if s18_p.exists() else None
    sub = load(sub_p) if sub_p.exists() else None
    for k, p in (("S18", s18_p), ("S18_certified_subset", sub_p)):
        if p.exists():
            files[k] = p
    res = {"P1": criterion_p1(s8), "P2": criterion_p2(s8), "P3": criterion_p3(s11, s18, sub), "P4": criterion_p4(s6)}
    held = [k for k in ("P1", "P2", "P3", "P4") if res[k]["holds"]]
    chain = rd / f"cc_s24_chain_{tag}.json"
    return {"config": {"tag": tag, "control_tag": control, "plan": PLAN, "n_seeds": N_SEEDS,
                       "criteria": {"P1": res["P1"]["definition"], "P2": res["P2"]["definition"],
                                    "P3": res["P3"]["definition"], "P4": res["P4"]["definition"]}},
            "criteria": res, "held": held, "n_held": len(held),
            "summary_line": f"{len(held)} of 4 criteria hold: " + ", ".join(
                f"{k} {'holds' if res[k]['holds'] else 'does not hold'}" for k in ("P1", "P2", "P3", "P4")),
            "reported_items": reported_items(tag, control, rd, s8),
            "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                           "script_sha256": sha256_file(Path(__file__)),
                           "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                           "python": platform.python_version(), "numpy": np.__version__,
                           "inputs_sha256": {p.name: sha256_file(p) for p in files.values()},
                           "chain_record_sha256": sha256_file(chain) if chain.exists() else None,
                           "modules_sha256": {n: sha256_file(HERE / n) for n in
                                              ("cc_s6_early_deferral.py", "cc_s17_frontier_gap.py",
                                               "cc_s3_confirm_summary.py")}}}


def write_new(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False))
    print(f"wrote {path}")


def validate(rd: Path = RESULTS) -> dict:
    """P1, P2, P3 on sb_ts and q12_ts; P4 on sb_ts_cf (and the main tags for information). Raises on a difference."""
    out = {}
    for tag in ("sb_ts", "q12_ts"):
        s8 = load(rd / f"cc_s8_fs_levels_{tag}.json")
        s11 = load(rd / f"cc_s11_fine_fixed_{tag}.json")
        s18 = load(rd / f"cc_s18_equal_coverage_shots_{tag}.json")
        out[tag] = {"P1": criterion_p1(s8), "P2": criterion_p2(s8), "P3": criterion_p3(s11, s18, None)}
    s6cf = load(rd / "cc_s6_early_deferral_sb_ts_cf.json")
    p4 = criterion_p4(s6cf)
    stored = s6cf["summary"]["q1"]["criteria"]
    if p4["conditions"] != stored:
        raise Mismatch(f"STOP: P4 conditions {p4['conditions']} differ from stored sb_ts_cf criteria {stored}")
    out["sb_ts_cf"] = {"P4": p4, "P4_equals_stored_summary_q1_criteria": True}
    for tag in ("sb_ts", "q12_ts"):
        out[tag]["P4_information_only"] = criterion_p4(load(rd / f"cc_s6_early_deferral_{tag}.json"))
    return out


def build_parser():
    ap = argparse.ArgumentParser(description="S24 verdict (P1 to P4)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tag", choices=sorted(THIRD))
    g.add_argument("--validate", action="store_true")
    g.add_argument("--dry-tag", choices=sorted(DRY))
    ap.add_argument("--results-dir", default=None, help="--dry-tag only: folder of the dry chain's outputs")
    ap.add_argument("--out-dir", default=None, help="--dry-tag only: output folder outside results/")
    return ap


def _outside_results(p: Path) -> bool:
    try:
        p.resolve().relative_to(RESULTS.resolve())
        return False
    except ValueError:
        return True


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.validate:
        v = validate()
        for tag in ("sb_ts", "q12_ts"):
            p1, p3 = v[tag]["P1"], v[tag]["P3"]
            print(f"{tag}: P1 n={p1['n']} mean {p1['mean']:+.6f} CI [{p1['ci95_t'][0]:+.6f}, {p1['ci95_t'][1]:+.6f}] "
                  f"holds {p1['holds']} | P2 holds {v[tag]['P2']['holds']} | P3 mean r {p3['mean_r']:.6f} "
                  f"CI [{p3['ci95_t'][0]:.6f}, {p3['ci95_t'][1]:.6f}] holds {p3['holds']} (recomputed = stored)")
        p4 = v["sb_ts_cf"]["P4"]
        print(f"sb_ts_cf: P4 conditions {p4['conditions']} equal the stored summary.q1.criteria")
        print("VALIDATION PASS (nothing written)")
        return v
    if a.dry_tag:
        if not a.results_dir or not a.out_dir:
            raise SystemExit("REFUSED: --dry-tag needs --results-dir and --out-dir")
        rd, od = Path(a.results_dir), Path(a.out_dir)
        if not _outside_results(rd) or not _outside_results(od):
            raise SystemExit("REFUSED: dry folders must be outside results/")
        tag, control = a.dry_tag, DRY[a.dry_tag]
    else:
        if a.results_dir or a.out_dir:
            raise SystemExit("REFUSED: the third-dataset verdict reads and writes results/ only")
        rd = od = RESULTS
        tag, control = a.tag, THIRD[a.tag]
    out_path = od / f"cc_s24_verdict_{tag}.json"
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    v = compute(tag, control, rd)
    write_new(out_path, v)
    print(v["summary_line"])
    return v


if __name__ == "__main__":
    main()
