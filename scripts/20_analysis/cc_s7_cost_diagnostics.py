# -*- coding: utf-8 -*-
"""S7 - measurement-cost diagnostics of the manuscript ladder on the real tasks (descriptive, no judgement).

Plan: docs/03_protocols/06_audit_response_plan_v10.md section 4 (approved after the round-2 audit
docs/05_review/10_fable_audit_plan_v10.md, required change 2). Theory: note v01
(docs/01_narrative/03_theory_measurement_cost_v01.md) and its proof audit 09; item (c) only in the
kappa-free Phi form of proof-audit 09 R3 (a), which is theorem F1 (b) of note v02. The dual form F1 (a) of
note v02 is NOT computed (not yet re-audited).

Policies: E (manuscript ladder, `cc_e2_heterogeneity.ladder_decide`) and the fixed budgets
M in {64, 128, 256, 512, 1024} (`fixed_decide`, interval level 1 - delta_shot). lambda and delta_shot per seed
are the ladder deployment of results/cc_a2_real_task_gain_<tag>.json; seeds whose ladder is not certified
are skipped and counted. Test split, p_exact_test, every input; exact in the measurement randomness.

Per seed:
  (a) information gap K(p) = kl(p, nearest band edge) outside the band [(1-lam)/2, (1+lam)/2], 0 inside;
      summary of its distribution (per seed only, never pooled across seeds because K depends on lambda).
  (b) unresolved margin mass U_R = mean 1{Delta > lam} (1 - a_R(p)) for E and each fixed budget, with the
      exact coverage cov_R = mean a_R, eps_R = mean 1{Delta <= lam} a_R and the identity residual of
      proposition A: (C* - cov_R) - (U_R - eps_R). U is the same-lambda slack, not a bound on the gain at the
      certified threshold (common-threshold caveat of proposition A); the test-split value is computed
      without Monte Carlo error over the measurement randomness and estimates the population U.
  (d) E[N 1{A=1}] and W = E[N 1{A=0}] of E by the dynamic programme; B = their sum (expected shots).
  (c) "empirical plug-in value" of theorem F1 in the kappa-free Phi form
          (ln2/Lam) P(K>0) + (1 - ln2/Lam) Phi(B / (Lam - ln2)) + dshot P(K=0),   Lam = ln(1/dshot),
      Phi = fractional knapsack value filled in decreasing K including the fractional part of the last item;
      beside the trivial ceiling C*(lam) + dshot (1 - C*(lam)), their difference and the flag
      "no information at this delta_shot" when the difference is <= 1e-9; and the "asymptotic baseline"
      Phi(B / Lam) (the delta -> 0 limit baseline, NOT a limit that holds at the experiment's delta).

Usage: python scripts/20_analysis/cc_s7_cost_diagnostics.py --tag sb_ts   (also q12_ts)
Refuses to overwrite its output. CPU, at most 2 threads.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import hashlib
import json
import math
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
import cc_e2_heterogeneity as E2                       # noqa: E402
import cc_ladder_dp as DP                              # noqa: E402

TAGS = ("sb_ts", "q12_ts")
N_SEEDS = 20
NO_INFO_TOL = 1e-9
LN2 = math.log(2.0)
NOTE_FILES = ("docs/01_narrative/03_theory_measurement_cost_v01.md",
              "docs/01_narrative/03_theory_measurement_cost_v02.md")
PROOF_AUDIT = "docs/05_review/09_fable_proof_audit_measurement_cost_v01.md"
K_QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)


# ------------------------------------------------------------------------------------- theory pieces
def kl(x, y):
    """Binary relative entropy kl(x, y) with the conventions 0 ln 0 = 0 (x in [0,1], y in (0,1))."""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(x > 0, x * np.log(np.where(x > 0, x, 1.0) / y), 0.0)
        t2 = np.where(x < 1, (1 - x) * np.log(np.where(x < 1, 1 - x, 1.0) / (1 - y)), 0.0)
    return t1 + t2


def info_gap(p1, lam: float):
    """K(p): kl from p to the nearest edge of the band [(1-lam)/2, (1+lam)/2] outside it, 0 inside.

    Outside the band is Delta = |2p - 1| > lam (the same strict inequality as the acceptance rule).
    """
    p1 = np.asarray(p1, dtype=float)
    above = np.abs(2 * p1 - 1) > lam
    e_hi, e_lo = (1 + lam) / 2, (1 - lam) / 2
    edge = np.where(p1 > 0.5, e_hi, e_lo)
    return np.where(above, kl(p1, edge), 0.0), above


def knapsack_phi(K, b: float) -> float:
    """Phi(b) = max mean(a) s.t. mean(a / K) <= b, 0 <= a <= 1, a = 0 where K = 0 (empirical distribution).

    Items with K > 0 are filled in decreasing K; the fractional part of the last item is included.
    """
    K = np.asarray(K, dtype=float)
    n = len(K)
    pos = np.sort(K[K > 0])[::-1]
    if b <= 0 or len(pos) == 0:
        return 0.0
    cost = 1.0 / (n * pos)                 # cost of taking item i fully
    cum = np.cumsum(cost)
    full = int(np.searchsorted(cum, b, side="right"))   # number of items with cumulative cost <= b
    if full >= len(pos):
        return len(pos) / n
    used = cum[full - 1] if full > 0 else 0.0
    frac = (b - used) / cost[full]
    return (full + frac) / n


def f1_phi_bound(K, B: float, dshot: float):
    """Theorem F1 (b) (proof-audit 09 R3 (a)): kappa-free Phi form. Requires Lam = ln(1/dshot) > ln 2."""
    lam_ = math.log(1.0 / dshot)
    if not lam_ > LN2:
        raise ValueError("F1 (b) needs ln(1/delta_shot) > ln 2")
    K = np.asarray(K, dtype=float)
    pk = float((K > 0).mean())
    phi = knapsack_phi(K, B / (lam_ - LN2))
    return (LN2 / lam_) * pk + (1 - LN2 / lam_) * phi + dshot * (1 - pk)


def trivial_ceiling(K, dshot: float) -> float:
    pk = float((np.asarray(K) > 0).mean())
    return pk + dshot * (1 - pk)


def asymptotic_baseline(K, B: float, dshot: float) -> float:
    return knapsack_phi(K, B / math.log(1.0 / dshot))


# ------------------------------------------------------------------------------------- per seed
def analyse_seed(p1, lam: float, dshot: float) -> dict:
    K, above = info_gap(p1, lam)
    n = len(p1)
    c_star = float(above.mean())
    pos = K[K > 0]
    lam_ = math.log(1.0 / dshot)
    rec = {"lambda": float(lam), "dshot": float(dshot), "n_test": int(n), "Lambda": lam_,
           "C_star": c_star}
    # (a)
    rec["a_K"] = {"P_K_pos": c_star,
                  "quantiles_of_K_given_K_pos": ({str(q): float(np.quantile(pos, q)) for q in K_QUANTILES}
                                                  if len(pos) else None),
                  "mean_K_given_K_pos": float(pos.mean()) if len(pos) else None,
                  "W0plus_mean_1_over_K": float((1.0 / pos).sum() / n) if len(pos) else 0.0,
                  "K_max_theory": float(math.log(2.0 / (1.0 + lam)))}
    # (b) and (d): ladder E
    a_lad, n_acc, n_rej = DP.ladder_exact(p1, lam, dshot)
    pols = {"ladder_E": a_lad}
    for M in E2.FIXED_MS:
        pols[f"fixed_M{M}"] = DP.fixed_accept_prob(p1, M, lam, dshot)
    b = {}
    for name, a in pols.items():
        cov = float(a.mean())
        U = float((above * (1 - a)).mean())
        eps = float((~above * a).mean())
        b[name] = {"U": U, "cov_exact": cov, "eps": eps,
                   "propA_residual": (c_star - cov) - (U - eps)}
    rec["b_U"] = b
    e_acc, w = float(n_acc.mean()), float(n_rej.mean())
    B = e_acc + w
    rec["d_shots"] = {"E_N_accepted": e_acc, "W_E_N_not_accepted": w, "B_expected_shots": B,
                      "share_not_accepted": w / B if B > 0 else None}
    # (c)
    f1 = f1_phi_bound(K, B, dshot)
    triv = trivial_ceiling(K, dshot)
    rec["c_F1_phi"] = {"empirical_plugin_value": f1, "trivial_ceiling": triv, "difference": triv - f1,
                       "no_information_at_this_delta_shot": bool(triv - f1 <= NO_INFO_TOL),
                       "asymptotic_baseline_Phi_B_over_Lambda": asymptotic_baseline(K, B, dshot),
                       "ladder_exact_coverage": b["ladder_E"]["cov_exact"],
                       "bound_holds_for_ladder": bool(b["ladder_E"]["cov_exact"] <= f1 + 1e-12)}
    return rec


# ------------------------------------------------------------------------------------- driver
def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def summarise(rows: list[dict]) -> dict:
    def m(path):
        vals = []
        for r in rows:
            x = r
            for key in path:
                x = x[key]
            vals.append(float(x))
        v = np.array(vals)
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                "min": float(v.min()), "max": float(v.max())}
    out = {"n_seeds": len(rows), "C_star": m(["C_star"]),
           "U": {k: m(["b_U", k, "U"]) for k in rows[0]["b_U"]},
           "cov_exact": {k: m(["b_U", k, "cov_exact"]) for k in rows[0]["b_U"]},
           "E_N_accepted": m(["d_shots", "E_N_accepted"]), "W": m(["d_shots", "W_E_N_not_accepted"]),
           "B": m(["d_shots", "B_expected_shots"]), "share_not_accepted": m(["d_shots", "share_not_accepted"]),
           "F1_phi": m(["c_F1_phi", "empirical_plugin_value"]), "trivial": m(["c_F1_phi", "trivial_ceiling"]),
           "difference": m(["c_F1_phi", "difference"]),
           "asymptotic_baseline": m(["c_F1_phi", "asymptotic_baseline_Phi_B_over_Lambda"]),
           "n_no_information": int(sum(r["c_F1_phi"]["no_information_at_this_delta_shot"] for r in rows)),
           "n_bound_holds": int(sum(r["c_F1_phi"]["bound_holds_for_ladder"] for r in rows)),
           "max_abs_propA_residual": float(max(abs(v["propA_residual"]) for r in rows for v in r["b_U"].values()))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="S7 measurement-cost diagnostics (descriptive)")
    ap.add_argument("--tag", required=True, choices=TAGS)
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--out-dir", default=str(RESULTS))
    a = ap.parse_args(argv)
    rd, od = Path(a.results_dir), Path(a.out_dir)
    out_path = od / f"cc_s7_cost_diagnostics_{a.tag}.json"
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    a2_path = rd / f"cc_a2_real_task_gain_{a.tag}.json"
    a2 = json.loads(a2_path.read_text(encoding="utf-8"))
    lad = {int(r["seed"]): r["ladder"] for r in a2["per_seed"]}
    files = [rd / "instances" / f"cc_{a.tag}_seed{s}.npz" for s in range(N_SEEDS)]
    missing = [str(f) for f in files if not f.exists()]
    if missing or sorted(lad) != list(range(N_SEEDS)):
        raise SystemExit(f"dump or A2 seed set differs from plan (seeds 0..19): missing {missing[:3]}")
    print(f"S7 [{a.tag}] test split, {N_SEEDS} seeds, A2 file {a2_path.name}, threads {os.environ.get('OMP_NUM_THREADS')}",
          flush=True)
    t0 = time.time()
    rows, skipped = [], []
    for s, f in zip(range(N_SEEDS), files):
        L = lad[s]
        if not L["certified"]:
            skipped.append(s)
            continue
        d = np.load(f)
        assert int(d["seed"]) == s
        rec = analyse_seed(np.asarray(d["p_exact_test"])[:, 1], float(L["lambda"]), float(L["dshot"]))
        rec.update({"seed": s, "a2_ladder_test_cov_one_draw": float(L["test_cov"]),
                    "a2_ladder_test_shots_one_draw": float(L["test_shots"])})
        rows.append(rec)
        c = rec["c_F1_phi"]
        print(f"  seed {s:2d} lam={rec['lambda']:.4f} dsh={rec['dshot']:.2f} C*={rec['C_star']:.4f} "
              f"U_E={rec['b_U']['ladder_E']['U']:.4f} U_64={rec['b_U']['fixed_M64']['U']:.4f} "
              f"B={rec['d_shots']['B_expected_shots']:.1f} W={rec['d_shots']['W_E_N_not_accepted']:.1f} "
              f"F1={c['empirical_plugin_value']:.4f} triv={c['trivial_ceiling']:.4f} diff={c['difference']:.2e} "
              f"({time.time() - t0:.0f}s)", flush=True)
    mods = ["cc_s7_cost_diagnostics.py", "cc_ladder_dp.py", "cc_e2_heterogeneity.py", "cc_risk_control.py"]
    out = {"config": {"tag": a.tag, "plan": "docs/03_protocols/06_audit_response_plan_v10.md section 4 (S7)",
                      "split": "test (descriptive statistic, used once)", "seeds": list(range(N_SEEDS)),
                      "skipped_seeds_ladder_not_certified": skipped,
                      "source_of_lambda_dshot": a2_path.name + " per_seed[].ladder",
                      "fixed_Ms": list(E2.FIXED_MS), "no_information_tolerance": NO_INFO_TOL,
                      "theory": {"note_files_sha256": {n: sha256_file(ROOT / n) for n in NOTE_FILES
                                                       if (ROOT / n).exists()},
                                 "proof_audit": PROOF_AUDIT,
                                 "item_c_form": "theorem F1 (b) of note v02 = proof-audit 09 R3 (a), kappa-free Phi form; "
                                                "dual form F1 (a) not computed (not re-audited)"},
                      "labels": {"c_F1_phi.empirical_plugin_value": "empirical plug-in value (test-split distribution)",
                                 "c_F1_phi.asymptotic_baseline_Phi_B_over_Lambda":
                                     "asymptotic baseline: the delta -> 0 limit baseline, not a limit that holds at "
                                     "the experiment's delta",
                                 "b_U.*.U": "same-lambda slack (common-threshold caveat of proposition A); not a bound "
                                            "on the gain at the certified threshold; computed without Monte Carlo error "
                                            "over the measurement randomness, estimates the population U",
                                 "d_shots": "exact by the dynamic programme; the one-sided identity M_S (1 - cov) is "
                                            "not used for E"}},
           "provenance": {"script_and_modules_sha256": {m_: sha256_file(HERE / m_) for m_ in mods},
                          "dumps_sha256": {f.name: sha256_file(f) for f in files},
                          "a2_file_sha256": sha256_file(a2_path),
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "elapsed_sec": round(time.time() - t0, 1)},
           "summary": summarise(rows) if rows else None, "per_seed": rows}
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(out_path)
    print(f"wrote {out_path}")
    return out


if __name__ == "__main__":
    main()
