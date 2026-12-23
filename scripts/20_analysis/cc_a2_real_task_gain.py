# -*- coding: utf-8 -*-
"""A2 analysis: real-task ladder gain, gates G1 / G2 / P1, margin shape, mechanism check V5.

Plan: docs/03_protocols/06_audit_response_plan_v03.md, section 4.2 (path 5, readout structure).

Per-family certification is exactly the E2 path (`cc_e2_heterogeneity.certify`) on the UNMODIFIED
`p_exact` (no temperature transform, no mixing):
  widened lambda grid (28 points in [0.02, 0.95]) x delta_shot {0.01, 0.05, 0.10},
  Bonferroni delta / 84 per policy family, alpha = 0.8 x dev error,
  calibration shots default_rng(1000 + seed) (fresh generator per fixed M and for the ladder),
  test shots default_rng(2000 + seed), the maximum-calibration-coverage configuration is deployed.

Per-seed gain g_s (plan 4.2):
  ladder certified:      g_s = cov_lad - max{cov_M : M <= shots_lad, M certified}   (empty set -> 0)
  ladder not certified:  g_s = -max{cov_M : M certified, any M}                      (0 if none)
The mean is over all 20 seeds (denominator 20).

Gates (reported mechanically, no interpretation):
  G1: mean over seeds of bacc(parity) - bacc(single wire) >= -0.01      (tag sb_par vs sb)
  G2: for each budget B in {64,...,1024}, #seeds whose deployed E1 joint-grid configuration has
      test risk > alpha (held == false) <= 4; no deployment is not a violation.
  P1: mean g >= +0.02 and #{g_s > 0} >= 15 of 20.

V5 (tag sb_par for Spambase, tag q12 for Credit Card): purity Tr(rho_0^2) of the wire-0 reduced
state of the SINGLE-WIRE models (stored weights) against the single-wire margin |2 p1 - 1|.

Usage:  python cc_a2_real_task_gain.py --tag sb_par      (refuses to overwrite the output JSON)
CPU only; import of torch / pennylane is deferred to the V5 block.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.stats import binom, pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "10_experiments"))

import cc_e2_heterogeneity as E2                     # noqa: E402
from cc_risk_control import DELTA_FWER                # noqa: E402

BUDGETS = [64, 128, 256, 512, 1024]
ALPHA_SCALE = 0.8
G1_THRESHOLD = -0.01
G2_MAX_VIOLATIONS = 4
P1_MEAN_MIN = 0.02
P1_COUNT_MIN = 15
PLAN = "docs/03_protocols/06_audit_response_plan_v03.md section 4.2"

# tag -> (reference single-wire tag for G1, E1 json tag, A1 json tag)
TAG_INFO = {
    "sb_par": {"ref": "sb", "dataset": "sb", "n_qubits": 8},
    "sb12_par": {"ref": "sb", "dataset": "sb", "n_qubits": 12},
    "sb_par_trn": {"ref": "sb", "dataset": "sb", "n_qubits": 8},
    "sb_par_cap": {"ref": "sb", "dataset": "sb", "n_qubits": 8},
    "sb_ts": {"ref": "sb", "dataset": "sb", "n_qubits": 8},
    "q12_ts": {"ref": "q12", "dataset": "cc", "n_qubits": 12},
    "sb": {"ref": None, "dataset": "sb", "n_qubits": 8},
    "q12": {"ref": None, "dataset": "cc", "n_qubits": 12},
}


def bacc(pred, y):
    # imported lazily-free copy would diverge; use cc_core's function (no torch import needed? it is
    # defined in cc_core which imports pennylane/torch), so import it here on demand.
    import cc_core
    return cc_core.balanced_accuracy(pred, y)


def margin_of(p):
    return np.abs(2.0 * p[:, 1] - 1.0)


def margin_shape(margins):
    m = np.asarray(margins, float)
    return {"n": int(m.size), "mean": float(m.mean()), "sd_ddof1": float(m.std(ddof=1)),
            "frac_gt_0.9": float((m > 0.9).mean()), "frac_lt_0.2": float((m < 0.2).mean()),
            "p95": float(np.percentile(m, 95)), "max": float(m.max())}


def seed_files(tag):
    fs = glob.glob(str(RESULTS / "instances" / f"cc_{tag}_seed*.npz"))
    fs = sorted(fs, key=lambda f: int(Path(f).stem.rsplit("seed", 1)[1]))
    return fs


def analyze_seed(d):
    """E2 certification path for one seed; returns the per-seed record."""
    seed = int(d["seed"])
    pd_, pc, pt = d["p_exact_dev"], d["p_exact_cal"], d["p_exact_test"]
    yd, yc, yt = d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int)
    alpha = ALPHA_SCALE * float((pd_.argmax(1) != yd).mean())

    fixed = {}
    for M in E2.FIXED_MS:
        rc = np.random.default_rng(1000 + seed)
        kc = E2.fixed_sim(pc, M, rc)
        b = E2.certify(lambda lam, dsh, kc=kc, M=M: E2.fixed_decide(kc, M, lam, dsh), yc, alpha)
        if b is None:
            fixed[M] = {"certified": False}
            continue
        rt = np.random.default_rng(2000 + seed)
        kt = E2.fixed_sim(pt, M, rt)
        ac, pr = E2.fixed_decide(kt, M, b[1], b[2])
        cov = float(ac.mean()) if ac.any() else 0.0
        risk = float((pr[ac] != yt[ac]).mean()) if ac.any() else 0.0
        fixed[M] = {"certified": True, "lambda": float(b[1]), "dshot": float(b[2]),
                    "cal_accepted": int(b[0]), "test_cov": cov, "test_risk": risk,
                    "test_risk_held": bool(risk <= alpha)}

    rc = np.random.default_rng(1000 + seed)
    trc = E2.ladder_sim(pc, rc)
    b = E2.certify(lambda lam, dsh: E2.ladder_decide(trc, lam, dsh)[:2], yc, alpha)
    lad = {"certified": b is not None}
    if b is not None:
        rt = np.random.default_rng(2000 + seed)
        ac, pr, sh = E2.ladder_decide(E2.ladder_sim(pt, rt), b[1], b[2])
        risk = float((pr[ac] != yt[ac]).mean()) if ac.any() else 0.0
        lad.update({"lambda": float(b[1]), "dshot": float(b[2]), "cal_accepted": int(b[0]),
                    "test_cov": float(ac.mean()), "test_shots": float(sh.mean()),
                    "test_risk": risk, "test_risk_held": bool(risk <= alpha)})

    cert_fixed = {M: v for M, v in fixed.items() if v["certified"]}
    if lad["certified"]:
        pool = [v["test_cov"] for M, v in cert_fixed.items() if M <= lad["test_shots"]]
        g = lad["test_cov"] - (max(pool) if pool else 0.0)
        # strict-domination bookkeeping (E2 `dominated`, certified fixed policies only)
        pts = [(v["test_cov"], float(M)) for M, v in cert_fixed.items()]
        ladder_nondominated = not E2.dominated(lad["test_cov"], lad["test_shots"], pts)
        dominates = [int(M) for M, v in cert_fixed.items()
                     if E2.dominated(v["test_cov"], float(M), [(lad["test_cov"], lad["test_shots"])])]
    else:
        g = -max([v["test_cov"] for v in cert_fixed.values()], default=0.0)
        ladder_nondominated = None
        dominates = []
    return {"seed": seed, "alpha": alpha, "fixed": {str(M): v for M, v in fixed.items()},
            "ladder": lad, "g": float(g), "ladder_nondominated": ladder_nondominated,
            "fixed_Ms_strictly_dominated_by_ladder": dominates}


def read_e1_a1(tag):
    out = {}
    p = RESULTS / f"cc_e1_joint_grid_{tag}.json"
    if p.exists():
        e1 = json.loads(p.read_text(encoding="utf-8"))
        out["e1_joint_grid"] = {"file": p.name, "selection_counts": e1["selection_counts"],
                                "L_joint": e1["config"]["L_joint"], "_raw": e1}
    p = RESULTS / f"cc_a1_fixed_sequence_{tag}.json"
    if p.exists():
        a1 = json.loads(p.read_text(encoding="utf-8"))
        bb = a1["summary"]["primary"]["by_budget"]
        out["a1_primary"] = {"file": p.name,
                             "selection_counts": {B: bb[B]["selection_counts"] for B in bb},
                             "deployed_seeds": {B: bb[B]["deployed_seeds"] for B in bb}}
    return out


def g2_from_e1(e1raw):
    res = {}
    for B in BUDGETS:
        viol, deployed, seeds_viol = 0, 0, []
        for r in e1raw["per_seed"]:
            v = r["by_budget"].get(str(B))
            if not v:
                continue                      # nothing deployed: not a violation
            deployed += 1
            if not v["held"]:
                viol += 1
                seeds_viol.append(r["seed"])
        res[str(B)] = {"deployed_seeds": deployed, "violations": viol, "violating_seeds": seeds_viol}
    ok = all(v["violations"] <= G2_MAX_VIOLATIONS for v in res.values())
    return {"by_budget": res, "max_violations_allowed": G2_MAX_VIOLATIONS, "pass": bool(ok)}


def v5_purity(tag):
    """V5: purity of the wire-0 reduced state of the single-wire models vs single-wire margin."""
    import torch
    import cc_core
    import cc_readout
    torch.set_num_threads(1)
    info = TAG_INFO[tag]
    cc_core.N_QUBITS = info["n_qubits"]
    cc_readout.set_readout("wire0")
    if info["dataset"] == "sb":
        from run_spambase import build_split_sb
        ref_tag, seeds, nmax = "sb", list(range(20)), None
        make = lambda s: build_split_sb(s, cc_core.N_QUBITS)
    else:
        ref_tag, seeds, nmax = "q12", list(range(5)), 2000
        make = lambda s: cc_core.build_split(s, n_components=cc_core.N_QUBITS, subsample=None)

    all_m, all_P, per_seed, viol_max = [], [], [], -1.0
    for s in seeds:
        d = np.load(RESULTS / "instances" / f"cc_{ref_tag}_seed{s}.npz")
        sp = make(s)
        assert np.array_equal(sp.y_test.astype(int), d["y_test"].astype(int)), f"split mismatch seed {s}"
        x, pt = sp.x_test, d["p_exact_test"]
        if nmax is not None:
            x, pt = x[:nmax], pt[:nmax]
        P = cc_readout.wire0_reduced_purity(x, d["weights"], int(d["n_layers"]))
        m = margin_of(pt)
        bound = np.sqrt(np.clip(2 * P - 1, 0, None))
        slack = bound - m
        viol_max = max(viol_max, float((m - bound).max()))
        r_p = float(pearsonr(P, m)[0]) if np.std(P) > 0 else float("nan")
        r_s = float(spearmanr(P, m)[0]) if np.std(P) > 0 else float("nan")
        per_seed.append({"seed": s, "n": int(len(m)), "mean_purity": float(P.mean()),
                         "min_purity": float(P.min()), "mean_margin": float(m.mean()),
                         "max_margin": float(m.max()), "mean_bound": float(bound.mean()),
                         "frac_purity_lt_0.99": float((P < 0.99).mean()),
                         "pearson_purity_margin": r_p, "spearman_purity_margin": r_s,
                         "max_margin_minus_bound": float((m - bound).max()),
                         "mean_slack": float(slack.mean())})
        all_m.append(m); all_P.append(P)
        print(f"  V5 seed {s}: mean purity {P.mean():.4f}, mean margin {m.mean():.4f}, "
              f"mean bound {bound.mean():.4f}, frac P<0.99 {(P < 0.99).mean():.3f}", flush=True)
    m = np.concatenate(all_m); P = np.concatenate(all_P)
    bound = np.sqrt(np.clip(2 * P - 1, 0, None))
    ratio = m[bound > 1e-6] / bound[bound > 1e-6]
    pooled = {
        "n_instances": int(m.size), "seeds": seeds,
        "n_test_per_seed": nmax if nmax else "full test split",
        "purity": {"mean": float(P.mean()), "min": float(P.min()), "p05": float(np.percentile(P, 5)),
                   "p50": float(np.percentile(P, 50)), "max": float(P.max())},
        "frac_purity_lt_0.99": float((P < 0.99).mean()),
        "frac_purity_lt_0.90": float((P < 0.90).mean()),
        "bound_sqrt_2P_minus_1": {"mean": float(bound.mean()), "p05": float(np.percentile(bound, 5)),
                                  "p50": float(np.percentile(bound, 50)),
                                  "p95": float(np.percentile(bound, 95)), "max": float(bound.max()),
                                  "frac_lt_0.9": float((bound < 0.9).mean())},
        "margin": margin_shape(m),
        "bound_check": {"max_margin_minus_bound": float(viol_max), "holds_within_1e-9": bool(viol_max <= 1e-9),
                        "n_violations_gt_1e-9": int(sum(
                            int(((a - np.sqrt(np.clip(2 * b - 1, 0, None))) > 1e-9).sum())
                            for a, b in zip(all_m, all_P)))},
        "margin_over_bound_ratio": {"mean": float(ratio.mean()), "p05": float(np.percentile(ratio, 5)),
                                    "p50": float(np.percentile(ratio, 50)),
                                    "p95": float(np.percentile(ratio, 95))},
        "pooled_pearson_purity_margin": float(pearsonr(P, m)[0]),
        "pooled_spearman_purity_margin": float(spearmanr(P, m)[0]),
        "pooled_pearson_bound_margin": float(pearsonr(bound, m)[0]),
        "pooled_spearman_bound_margin": float(spearmanr(bound, m)[0]),
        "per_seed_pearson_purity_margin": {"mean": float(np.nanmean([r["pearson_purity_margin"] for r in per_seed])),
                                           "min": float(np.nanmin([r["pearson_purity_margin"] for r in per_seed])),
                                           "max": float(np.nanmax([r["pearson_purity_margin"] for r in per_seed]))},
        "per_seed": per_seed,
    }
    return pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(TAG_INFO))
    ap.add_argument("--no-v5", action="store_true", help="skip the V5 purity block")
    a = ap.parse_args()
    out_path = RESULTS / f"cc_a2_real_task_gain_{a.tag}.json"
    if out_path.exists():
        sys.exit(f"refusing to overwrite {out_path}")
    info = TAG_INFO[a.tag]

    files = seed_files(a.tag)
    assert len(files) == 20, f"expected 20 dumps for tag {a.tag}, found {len(files)}"
    print(f"A2 analysis tag={a.tag}: {len(files)} seeds, L_family={E2.L_FAMILY}, "
          f"Bonferroni level={DELTA_FWER / E2.L_FAMILY:.6f}", flush=True)

    per_seed, margins, bacc_self = [], [], {}
    for f in files:
        d = np.load(f)
        rec = analyze_seed(d)
        pt = d["p_exact_test"]
        rec["bacc_test"] = bacc(pt.argmax(1), d["y_test"].astype(int))
        bacc_self[rec["seed"]] = rec["bacc_test"]
        margins.append(margin_of(pt))
        per_seed.append(rec)
        lad = rec["ladder"]
        print(f"  seed {rec['seed']:2d}: ladder "
              + (f"cert cov={lad['test_cov']:.3f} sh={lad['test_shots']:.1f}" if lad["certified"] else "NOT cert")
              + f" | g={rec['g']:+.4f} | bacc={rec['bacc_test']:.4f}", flush=True)

    g = np.array([r["g"] for r in per_seed])
    n_pos = int((g > 0).sum())
    p1 = {"mean_g": float(g.mean()), "n_g_positive": n_pos, "n_seeds": len(g),
          "sign_test_p_one_sided": float(binom.sf(n_pos - 1, len(g), 0.5)) if n_pos > 0 else 1.0,
          "n_ladder_certified": int(sum(r["ladder"]["certified"] for r in per_seed)),
          "n_ladder_nondominated_E2": int(sum(bool(r["ladder_nondominated"]) for r in per_seed)),
          "n_seeds_ladder_strictly_dominates_some_certified_fixed": int(
              sum(1 for r in per_seed if r["fixed_Ms_strictly_dominated_by_ladder"])),
          "n_nondominated_but_g_not_positive_or_reverse": int(sum(
              1 for r in per_seed if r["ladder"]["certified"] and (bool(r["ladder_nondominated"]) != (r["g"] > 0)))),
          "thresholds": {"mean_g_min": P1_MEAN_MIN, "count_min": P1_COUNT_MIN},
          "pass": bool(g.mean() >= P1_MEAN_MIN and n_pos >= P1_COUNT_MIN)}

    result = {
        "config": {"tag": a.tag, "plan": PLAN, "lambda_grid": E2.LAMBDA_GRID.tolist(),
                   "dshot_grid": [0.01, 0.05, 0.10], "L_family": E2.L_FAMILY, "delta": DELTA_FWER,
                   "alpha_scale": ALPHA_SCALE, "fixed_Ms": E2.FIXED_MS,
                   "cal_shot_seed": "1000+seed", "test_shot_seed": "2000+seed",
                   "note": "unmodified p_exact, no temper, no mixing; E2 certification path"},
        "provenance": {"script": Path(__file__).name, "python": platform.python_version(),
                       "numpy": np.__version__},
        "per_seed": per_seed,
        "P1": p1,
        "margin_shape_test_pooled": margin_shape(np.concatenate(margins)),
    }

    if info["ref"]:
        ref = {}
        for f in seed_files(info["ref"]):
            d = np.load(f)
            ref[int(d["seed"])] = bacc(d["p_exact_test"].argmax(1), d["y_test"].astype(int))
        dd = np.array([bacc_self[s] - ref[s] for s in sorted(bacc_self)])
        result["G1"] = {"reference_tag": info["ref"], "d_s": {str(s): float(x) for s, x in zip(sorted(bacc_self), dd)},
                        "mean_d": float(dd.mean()), "threshold": G1_THRESHOLD,
                        "mean_bacc_this": float(np.mean(list(bacc_self.values()))),
                        "mean_bacc_reference": float(np.mean([ref[s] for s in sorted(ref)])),
                        "pass": bool(dd.mean() >= G1_THRESHOLD)}
        e1p = RESULTS / f"cc_e1_joint_grid_{a.tag}.json"
        e1 = json.loads(e1p.read_text(encoding="utf-8"))
        result["G2"] = dict(g2_from_e1(e1), source=e1p.name)
        result["gates_summary"] = {"G1": result["G1"]["pass"], "G2": result["G2"]["pass"],
                                   "P1": p1["pass"],
                                   "all_pass": bool(result["G1"]["pass"] and result["G2"]["pass"] and p1["pass"])}
    else:
        result["note_gates"] = ("single-wire reference tag: G1 and G2 are not defined here; "
                                "P1 numbers are reported for reference only.")

    sec = read_e1_a1(a.tag)
    if "e1_joint_grid" in sec:
        sec["e1_joint_grid"].pop("_raw")
    result["secondary_selection_counts"] = sec

    if a.tag in ("sb_par", "q12") and not a.no_v5:
        print("V5: purity of the wire-0 reduced state (single-wire models)", flush=True)
        result["V5_purity_single_wire"] = v5_purity(a.tag)

    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nP1: mean g={p1['mean_g']:+.4f}, g>0 in {n_pos}/20, pass={p1['pass']}")
    if "G1" in result:
        print(f"G1: mean d={result['G1']['mean_d']:+.4f}, pass={result['G1']['pass']}")
        print("G2: " + ", ".join(f"B{B}:{v['violations']}" for B, v in result["G2"]["by_budget"].items())
              + f", pass={result['G2']['pass']}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
