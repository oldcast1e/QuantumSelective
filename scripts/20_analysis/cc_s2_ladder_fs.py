# -*- coding: utf-8 -*-
"""S2 - fixed-sequence testing on the LADDER-ONLY grid (60 configurations).

Plan: docs/03_protocols/06_audit_response_plan_v08.md, section 3.2 (S2), with the plan-audit
additions (docs/05_review/05_fable_audit_plan_v08.md). Procedure SPECIFICATION WITH PART OF THE
RESULT ALREADY KNOWN (not a pre-specification): the joint-grid analysis A1 already tested the same
three ladder chains at level delta/18 with the same alpha and calibration shot stream.

Ladder-only grid: 3 chains, one per interval budget delta_shot in {0.01, 0.05, 0.10}; each chain has
20 hypotheses (the thresholds lambda). Procedures, always reported side by side:

  * fixed_sequence : inside each chain the 20 thresholds are tested in DECREASING order of lambda
                     (fixed a priori: a larger lambda is more conservative), each chain at level
                     delta/3, stopping at the first non-rejection (LTT Algorithm 1). The certified
                     set is the union of the rejected prefixes. Pure function
                     `fixed_sequence_reject` of cc_a1_fixed_sequence.py, used unchanged.
  * bonferroni     : delta/60 per configuration (chains of length 1 through the SAME function).

The result of S2 does NOT choose the manuscript's main procedure; the main column of every table is
the main procedure of the manuscript and both procedures are always shown.

Random streams and every analysis choice are those of the original ladder-only analyses
(cc_risk_control.py / cc_compare_cw.py = base deployment, cc_e3_drift.py, cc_e6_ceiling.py):
calibration trajectory default_rng(1000+seed), test trajectory default_rng(2000+seed), alpha =
0.8 x dev error of the exact classifier, deployed configuration = the certified one with the largest
calibration coverage (ties: delta_shot ascending, lambda ascending, as in the originals).

Modes:
  --mode base  : per seed, both procedures -> results/cc_s2_ladder_fs_<tag>.json
  --mode drift : the seven depolarizing drift levels of E3 (Credit Card tags) -> results/cc_s2_drift_fs_<tag>.json
  --mode all   : base, then drift for Credit Card tags (the E3 analysis exists for q12 only)

Regressions computed inside the script (the run aborts BEFORE writing if one fails):
  R1  Bonferroni column == results/cc_compare_cw.json[tag]              (base deployment)
  R2  Bonferroni column == results/cc_e3_drift_<tag>.json               (drift, drift mode)
  R3  Bonferroni column == results/cc_e6_ceiling_<tag>.json             (savings ceiling)
  R4  A1 `chain_prefix_len` (3 ladder chains, level delta/18) <= S2 prefix length at delta/3, per
      seed and chain (also reported: exact reproduction of A1's stored prefix from the S2 p-values)

Outputs are never overwritten (the run stops if a target exists). Existing analysis scripts are
imported (functions only), never run. CPU only, no torch / pennylane.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import datetime as _dt
import glob
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from cc_risk_control import (simulate_trajectory, apply_rule, LAMBDA_GRID, DSHOT_GRID,  # noqa: E402
                             L_GRID, DELTA_FWER, MMAX, RESULTS)
from cc_a1_fixed_sequence import (fixed_sequence_reject, single_config_reject,  # noqa: E402
                                  binom_pvalues, alpha_from_dev, primary_order,
                                  CHAIN_LABELS, ALPHA_SCALE, SEED_CAL, SEED_TEST)
from cc_e3_drift import EPS_GRID  # noqa: E402
from cc_e6_ceiling import normal_ladder  # noqa: E402

N_LAM = len(LAMBDA_GRID)                       # 20
N_CHAINS = len(DSHOT_GRID)                     # 3 (ladder only: one chain per delta_shot)
LEVEL_FS = DELTA_FWER / N_CHAINS               # delta/3 per chain
LEVEL_BONF = DELTA_FWER / L_GRID               # delta/60 per configuration (L_GRID = 60)
LADDER_LABELS = [lab for lab in CHAIN_LABELS if lab.startswith("ladder|")]
PROCEDURES = ("fixed_sequence", "bonferroni")
TOL = 1e-12                                    # regression tolerance for continuous values
KEYS = ("seed", "y_cal", "y_test", "y_dev", "p_exact_cal", "p_exact_test", "p_exact_dev")

assert L_GRID == N_CHAINS * N_LAM == 60 and len(LADDER_LABELS) == N_CHAINS


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def _nn(x):
    """float -> JSON-safe (NaN -> None)."""
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else x


def _nan(x):
    return float("nan") if x is None else float(x)


def _refuse_existing(path: Path):
    if path.exists():
        raise SystemExit(f"REFUSED: output {path} already exists (results are never overwritten)")


def _write_json(path: Path, obj):
    _refuse_existing(path)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {path}")


def _provenance():
    return {"script": "scripts/20_analysis/cc_s2_ladder_fs.py",
            "plan": "docs/03_protocols/06_audit_response_plan_v08.md section 3.2",
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}


def load_dumps(tag: str, results_dir: Path = RESULTS):
    """Dumps in the glob order of the original analyses (lexicographic file names)."""
    files = sorted(glob.glob(str(Path(results_dir) / "instances" / f"cc_{tag}_seed*.npz")))
    if not files:
        raise SystemExit(f"no dumps found for tag={tag} under {results_dir}")
    out = []
    for f in files:
        z = np.load(f)
        out.append({k: z[k] for k in KEYS})
    return out


# ---------------------------------------------------------------------------------------
# calibration statistics, testing, selection, deployment
# ---------------------------------------------------------------------------------------
def calibration_stats(d, alpha_scale: float = ALPHA_SCALE):
    """Ladder p-values of the 3 x 20 grid for one dump (calibration trajectory 1000+seed)."""
    seed = int(d["seed"])
    yc = np.asarray(d["y_cal"]).astype(int)
    alpha = alpha_from_dev(d, alpha_scale)
    rng = np.random.default_rng(SEED_CAL + seed)
    traj = simulate_trajectory(np.asarray(d["p_exact_cal"]), rng)
    m = np.zeros((N_CHAINS, N_LAM), dtype=np.int64)
    k = np.zeros((N_CHAINS, N_LAM), dtype=np.int64)
    cost = np.zeros((N_CHAINS, N_LAM))
    for j, dsh in enumerate(DSHOT_GRID):
        for h, lam in enumerate(LAMBDA_GRID):
            acc, pred, shots = apply_rule(traj, lam, dsh)
            m[j, h] = int(acc.sum())
            k[j, h] = int((pred[acc] != yc[acc]).sum()) if m[j, h] else 0
            cost[j, h] = float(shots.mean())
    p = binom_pvalues(k, m, alpha)                     # 1 where m = 0 (never certified)
    return {"seed": seed, "alpha": alpha, "n_cal": len(yc), "m": m, "k": k, "p": p, "cost": cost}


def ladder_order():
    """lambda DESCENDING in every one of the 3 chains (depends only on the lambda values)."""
    return primary_order(LAMBDA_GRID, n_chains=N_CHAINS)


def certify(p, procedure: str, level_override=None):
    """Boolean certified mask [3, 20] for one procedure; both go through fixed_sequence_reject."""
    if procedure == "fixed_sequence":
        return fixed_sequence_reject(p, ladder_order(), LEVEL_FS if level_override is None else level_override)
    if procedure == "bonferroni":
        return single_config_reject(p, LEVEL_BONF if level_override is None else level_override)
    raise ValueError(procedure)


def select_config(cert, m):
    """Original rule: max calibration coverage among certified; ties go to the first configuration
    in the order delta_shot ascending, lambda ascending (strict '>' as in the originals)."""
    best = None
    for j in range(N_CHAINS):
        for h in range(N_LAM):
            if cert[j, h] and (best is None or int(m[j, h]) > best[0]):
                best = (int(m[j, h]), j, h)
    return best


def deploy(d, lam: float, dsh: float, eps=None, with_ceiling: bool = False):
    """Apply the SAME rule on the test split (test trajectory 2000+seed).

    eps=None: undrifted test probabilities (base deployment). eps given: E3 depolarization
    p' = (1 - eps) p + eps/2. with_ceiling adds the normal-approximation ladder of E6 on the same
    trajectory.
    """
    seed = int(d["seed"])
    yt = np.asarray(d["y_test"]).astype(int)
    pt = np.asarray(d["p_exact_test"])
    if eps is not None:
        pt = (1 - eps) * pt + eps * 0.5
    rt = np.random.default_rng(SEED_TEST + seed)
    traj_t = simulate_trajectory(pt, rt)
    acc, pred, sh = apply_rule(traj_t, lam, dsh)
    risk = float((pred[acc] != yt[acc]).mean()) if acc.any() else float("nan")
    out = {"test_cov": float(acc.mean()), "test_risk": risk, "n_accept": int(acc.sum()),
           "mean_test_shots": float(sh.mean()), "savings": float(1 - sh.mean() / MMAX)}
    if with_ceiling:
        _, _, sh_nm = normal_ladder(traj_t, lam)
        out["ceiling_savings"] = float(1 - sh_nm.mean() / MMAX)
    return out


# ---------------------------------------------------------------------------------------
# base mode
# ---------------------------------------------------------------------------------------
def procedure_record(d, cs, cert, cache):
    n_cal, alpha = cs["n_cal"], cs["alpha"]
    rec = {"n_certified": int(cert.sum()),
           "chain_certified_count": {LADDER_LABELS[j]: int(cert[j].sum()) for j in range(N_CHAINS)},
           "deployed": None}
    best = select_config(cert, cs["m"])
    if best is not None:
        mc, j, h = best
        lam, dsh = float(LAMBDA_GRID[h]), float(DSHOT_GRID[j])
        key = (cs["seed"], j, h)
        if key not in cache:
            cache[key] = deploy(d, lam, dsh, with_ceiling=True)
        dep = cache[key]
        risk = dep["test_risk"]
        rec["deployed"] = {"lambda": lam, "dshot": dsh, "cal_cov": mc / n_cal,
                           "cal_risk": int(cs["k"][j, h]) / mc, "cal_cost": float(cs["cost"][j, h]),
                           "p_value": float(cs["p"][j, h]), "alpha": alpha,
                           "test_cov": dep["test_cov"], "test_risk": _nn(risk),
                           "n_test_accept": dep["n_accept"], "mean_test_shots": dep["mean_test_shots"],
                           "savings": dep["savings"], "ceiling_savings": dep["ceiling_savings"],
                           "violated": bool(risk > alpha),          # NaN (nothing accepted) is not a violation
                           "held_original": bool(risk <= alpha)}    # original `held` flag (NaN -> False)
    return rec


def analyse_seed_base(d, cs):
    cache = {}
    row = {"seed": cs["seed"], "alpha": cs["alpha"], "n_cal": cs["n_cal"],
           "min_cal_p": float(cs["p"].min()), "procedures": {}}
    certs = {}
    for proc in PROCEDURES:
        certs[proc] = certify(cs["p"], proc)
        rec = procedure_record(d, cs, certs[proc], cache)
        if proc == "fixed_sequence":
            rec["chain_prefix_len"] = {LADDER_LABELS[j]: int(certs[proc][j].sum()) for j in range(N_CHAINS)}
        row["procedures"][proc] = rec
    # level delta/18 of the joint grid A1, for the A1 regression (same p-values, same order)
    cert_a1 = fixed_sequence_reject(cs["p"], ladder_order(), DELTA_FWER / 18)
    row["a1_level_prefix_len"] = {LADDER_LABELS[j]: int(cert_a1[j].sum()) for j in range(N_CHAINS)}
    return row


def summarise_procedure(rows, proc):
    recs = [(r["seed"], r["procedures"][proc]) for r in rows]
    dep = [(s, x["deployed"]) for s, x in recs if x["deployed"] is not None]
    out = {"certified_seeds": len(dep), "n_seeds": len(rows),
           "uncertified_seeds": [s for s, x in recs if x["deployed"] is None],
           "mean_n_certified": float(np.mean([x["n_certified"] for _, x in recs]))}
    if dep:
        g = lambda key: [x[key] for _, x in dep]          # noqa: E731
        risks = [x["test_risk"] for _, x in dep if x["test_risk"] is not None]
        sv, ce = float(np.mean(g("savings"))), float(np.mean(g("ceiling_savings")))
        out.update({"mean_cal_cov": float(np.mean(g("cal_cov"))),
                    "mean_test_cov": float(np.mean(g("test_cov"))),
                    "mean_test_risk": float(np.mean(risks)) if risks else None,
                    "mean_alpha": float(np.mean(g("alpha"))),
                    "violations": int(sum(x["violated"] for _, x in dep)),
                    "violating_seeds": [s for s, x in dep if x["violated"]],
                    "mean_test_shots": float(np.mean(g("mean_test_shots"))),
                    "mean_savings": sv, "mean_ceiling_savings": ce,
                    "savings_over_ceiling": sv / ce if ce > 0 else None,
                    "deployed_configs": {str(s): [x["lambda"], x["dshot"]] for s, x in dep}})
    return out


def paired_comparison(rows):
    """Fixed-sequence minus Bonferroni, seed by seed."""
    fs = {r["seed"]: r["procedures"]["fixed_sequence"]["deployed"] for r in rows}
    bf = {r["seed"]: r["procedures"]["bonferroni"]["deployed"] for r in rows}
    both = [s for s in fs if fs[s] is not None and bf[s] is not None]
    only_fs = [s for s in fs if fs[s] is not None and bf[s] is None]
    only_bf = [s for s in fs if fs[s] is None and bf[s] is not None]
    out = {"seeds_certified_by_both": len(both), "seeds_only_fixed_sequence": only_fs,
           "seeds_only_bonferroni": only_bf,
           "same_deployed_config": int(sum((fs[s]["lambda"], fs[s]["dshot"]) == (bf[s]["lambda"], bf[s]["dshot"])
                                           for s in both))}
    if both:
        for key in ("test_cov", "cal_cov", "mean_test_shots", "savings"):
            dlt = np.array([fs[s][key] - bf[s][key] for s in both])
            out[f"mean_diff_{key}"] = float(dlt.mean())
            out[f"max_diff_{key}"] = float(dlt.max())
            out[f"min_diff_{key}"] = float(dlt.min())
    return out


def _cmp(a, b):
    """(max |a-b| over entries finite in both, number of NaN/None pattern mismatches)."""
    a = np.array([_nan(x) for x in a], float)
    b = np.array([_nan(x) for x in b], float)
    if a.shape != b.shape:
        return float("inf"), -1
    mism = int((np.isnan(a) != np.isnan(b)).sum())
    both = ~np.isnan(a) & ~np.isnan(b)
    return (float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0), mism


def regress_compare_cw(rows, stored_rows):
    """R1: the Bonferroni column against results/cc_compare_cw.json[tag].theorem1."""
    mine = {r["seed"]: r["procedures"]["bonferroni"]["deployed"] for r in rows}
    st = {int(x["seed"]): x for x in stored_rows}
    seeds = sorted(st)
    bad_set = sorted(set(mine) ^ set(st))
    res = {"stored": "results/cc_compare_cw.json", "n_rows": len(seeds), "seed_set_mismatch": bad_set,
           "tolerance": TOL, "max_abs_diff": {}, "nan_pattern_mismatch": {}}
    cert_mism = held_mism = 0
    alpha_by_seed = {r["seed"]: r["alpha"] for r in rows}      # defined for every seed, certified or not
    md, mm = _cmp([alpha_by_seed.get(s) for s in seeds], [st[s]["alpha"] for s in seeds])
    res["max_abs_diff"]["alpha"], res["nan_pattern_mismatch"]["alpha"] = md, mm
    cols = {"test_cov": ("vqc_cov", "test_cov"), "test_risk": ("vqc_risk", "test_risk"),
            "savings": ("savings", "savings")}
    for name, (skey, mkey) in cols.items():
        a = [(_nan(mine[s][mkey]) if mine.get(s) is not None else float("nan")) for s in seeds]
        md, mm = _cmp(a, [st[s][skey] for s in seeds])
        res["max_abs_diff"][name] = md
        res["nan_pattern_mismatch"][name] = mm
    for s in seeds:
        stored_cert = not math.isnan(_nan(st[s]["vqc_cov"]))
        cert_mism += int((mine.get(s) is not None) != stored_cert)
        mine_held = bool(mine[s]["held_original"]) if mine.get(s) is not None else False
        held_mism += int(mine_held != bool(st[s]["held"]))
    res["certified_flag_mismatch"] = cert_mism
    res["held_flag_mismatch"] = held_mism
    res["max_abs_diff_overall"] = max(res["max_abs_diff"].values())
    res["pass"] = (not bad_set and cert_mism == 0 and held_mism == 0
                   and all(v == 0 for v in res["nan_pattern_mismatch"].values())
                   and res["max_abs_diff_overall"] <= TOL)
    return res


def regress_e6(rows, stored, dump_seed_order):
    """R3: per-seed CP savings and ceiling savings against results/cc_e6_ceiling_<tag>.json.

    The stored lists contain the certified seeds only, in the glob order of the dumps.
    """
    dep = {r["seed"]: r["procedures"]["bonferroni"]["deployed"] for r in rows}
    order = [s for s in dump_seed_order if dep[s] is not None]
    a_cp = [dep[s]["savings"] for s in order]
    a_nm = [dep[s]["ceiling_savings"] for s in order]
    d_cp, m1 = _cmp(a_cp, stored["per_seed_cp"])
    d_nm, m2 = _cmp(a_nm, stored["per_seed_ceiling"])
    agg_cp = abs(float(np.mean(a_cp)) - stored["cp_savings"]) if a_cp else float("inf")
    agg_nm = abs(float(np.mean(a_nm)) - stored["ceiling_savings"]) if a_nm else float("inf")
    res = {"stored": "results/cc_e6_ceiling_<tag>.json", "tolerance": TOL,
           "n_seeds_mine": len(order), "n_seeds_stored": int(stored["n_seeds"]),
           "max_abs_diff_per_seed_cp": d_cp, "max_abs_diff_per_seed_ceiling": d_nm,
           "abs_diff_mean_cp": agg_cp, "abs_diff_mean_ceiling": agg_nm,
           "length_mismatch": m1 == -1 or m2 == -1}
    res["max_abs_diff_overall"] = max(d_cp, d_nm, agg_cp, agg_nm)
    res["pass"] = (len(order) == int(stored["n_seeds"]) and not res["length_mismatch"]
                   and m1 == 0 and m2 == 0 and res["max_abs_diff_overall"] <= TOL)
    return res


def regress_a1_prefix(rows, a1):
    """R4: A1 chain_prefix_len (level delta/18) <= S2 prefix at delta/3, per seed and chain."""
    a1_rows = {int(r["seed"]): r for r in a1["per_seed"]}
    n = n_leq = n_eq = n_gain = 0
    gain_total = 0
    viol = []
    for r in rows:
        s = r["seed"]
        if s not in a1_rows:
            viol.append({"seed": s, "reason": "seed missing in A1 JSON"})
            continue
        a1p = a1_rows[s]["procedures"]["primary"]["chain_prefix_len"]
        s2p = r["procedures"]["fixed_sequence"]["chain_prefix_len"]
        mine18 = r["a1_level_prefix_len"]
        for lab in LADDER_LABELS:
            n += 1
            a, b = int(a1p[lab]), int(s2p[lab])
            if a <= b:
                n_leq += 1
            else:
                viol.append({"seed": s, "chain": lab, "a1": a, "s2": b})
            n_eq += int(a == b)
            if b > a:
                n_gain += 1
                gain_total += b - a
            if int(mine18[lab]) != a:
                viol.append({"seed": s, "chain": lab, "a1_stored": a, "s2_recomputed_at_delta_over_18": int(mine18[lab])})
    return {"stored": "results/cc_a1_fixed_sequence_<tag>.json", "n_seed_chain_pairs": n,
            "a1_prefix_le_s2_prefix": n_leq, "equal_prefix": n_eq, "s2_longer_than_a1": n_gain,
            "total_extra_prefix_length": gain_total, "violations": viol, "pass": (n_leq == n and not viol)}


def run_base(tag, results_dir: Path = RESULTS, out_dir: Path = RESULTS, dry_run=False, cal_cache=None,
             compare_cw_file=None):
    out_path = Path(out_dir) / f"cc_s2_ladder_fs_{tag}.json"
    if not dry_run:
        _refuse_existing(out_path)
    dumps = load_dumps(tag, results_dir)
    order_seeds = [int(d["seed"]) for d in dumps]
    print(f"S2 base [{tag}] {len(dumps)} seeds | ladder-only grid 3 chains x 20 lambda | "
          f"fixed sequence level delta/3 = {LEVEL_FS:.4e} (lambda descending) | Bonferroni delta/60 = "
          f"{LEVEL_BONF:.4e} | alpha = {ALPHA_SCALE} x dev error", flush=True)
    rows = []
    for d in dumps:
        cs = calibration_stats(d)
        if cal_cache is not None:
            cal_cache[cs["seed"]] = cs
        row = analyse_seed_base(d, cs)
        rows.append(row)
        pr = row["procedures"]
        f_, b_ = pr["fixed_sequence"]["deployed"], pr["bonferroni"]["deployed"]
        fmt = lambda x: "none" if x is None else f"lam={x['lambda']:.3f} dsh={x['dshot']:.2f} cov={x['test_cov']:.3f}"  # noqa: E731
        print(f"  seed {row['seed']:>2} alpha={row['alpha']:.4f} certified n: FS {pr['fixed_sequence']['n_certified']:>2} "
              f"Bonf {pr['bonferroni']['n_certified']:>2} | FS {fmt(f_)} | Bonf {fmt(b_)}", flush=True)

    summary = {proc: summarise_procedure(rows, proc) for proc in PROCEDURES}
    paired = paired_comparison(rows)

    reg = {}
    cw_path = Path(compare_cw_file) if compare_cw_file else Path(results_dir) / "cc_compare_cw.json"
    if cw_path.exists():
        cw = json.loads(cw_path.read_text(encoding="utf-8"))
        if tag in cw:
            reg["R1_compare_cw"] = regress_compare_cw(rows, cw[tag]["theorem1"])
            if compare_cw_file:
                reg["R1_compare_cw"]["stored"] = cw_path.name
    e6_path = Path(results_dir) / f"cc_e6_ceiling_{tag}.json"
    if e6_path.exists():
        reg["R3_e6_ceiling"] = regress_e6(rows, json.loads(e6_path.read_text(encoding="utf-8")), order_seeds)
        reg["R3_e6_ceiling"]["stored"] = e6_path.name
    a1_path = Path(results_dir) / f"cc_a1_fixed_sequence_{tag}.json"
    if a1_path.exists():
        reg["R4_a1_prefix"] = regress_a1_prefix(rows, json.loads(a1_path.read_text(encoding="utf-8")))
        reg["R4_a1_prefix"]["stored"] = a1_path.name
    for name, r in reg.items():
        extra = {k: v for k, v in r.items() if k.startswith("max_abs_diff_overall") or k in
                 ("a1_prefix_le_s2_prefix", "n_seed_chain_pairs", "s2_longer_than_a1")}
        print(f"  regression {name}: {'PASS' if r['pass'] else 'FAIL'} {extra}")
    if not reg:
        print("  no stored analysis found for this tag: no regression was possible")
    failed = [n for n, r in reg.items() if not r["pass"]]

    print()
    for proc in PROCEDURES:
        s = summary[proc]
        print(f"[{proc}] certified seeds {s['certified_seeds']}/{s['n_seeds']}  mean n_cert {s['mean_n_certified']:.1f}", end="")
        if s["certified_seeds"]:
            print(f"  cov {s['mean_test_cov']:.4f}  risk {s['mean_test_risk']:.4f}  alpha {s['mean_alpha']:.4f}  "
                  f"violations {s['violations']}  shots {s['mean_test_shots']:.1f}  savings {s['mean_savings']:.1%}  "
                  f"ceiling {s['mean_ceiling_savings']:.1%}  ratio {s['savings_over_ceiling']:.1%}")
        else:
            print()
    print(f"paired: both {paired['seeds_certified_by_both']}  only FS {paired['seeds_only_fixed_sequence']}  "
          f"only Bonf {paired['seeds_only_bonferroni']}  same deployed config {paired['same_deployed_config']}")
    if "mean_diff_test_cov" in paired:
        print(f"        FS - Bonf: test cov {paired['mean_diff_test_cov']:+.4f}  cal cov {paired['mean_diff_cal_cov']:+.4f}  "
              f"shots {paired['mean_diff_mean_test_shots']:+.2f}  savings {paired['mean_diff_savings']:+.4f}")

    out = {"config": {"tag": tag, "grid": "ladder only: 3 chains (delta_shot) x 20 lambda = 60",
                      "n_seeds": len(dumps), "delta": DELTA_FWER, "chain_labels": LADDER_LABELS,
                      "lambda_grid": [float(x) for x in LAMBDA_GRID], "dshot_grid": [float(x) for x in DSHOT_GRID],
                      "level_fixed_sequence": LEVEL_FS, "level_bonferroni": LEVEL_BONF,
                      "alpha_scale": ALPHA_SCALE,
                      "order": "lambda descending (0.60 -> 0.02) in every chain, fixed a priori",
                      "streams": {"cal": "default_rng(1000+seed)", "test": "default_rng(2000+seed)"},
                      "selection": "certified configuration with the largest calibration coverage; ties by delta_shot "
                                   "ascending, lambda ascending (as cc_risk_control / cc_compare_cw / cc_e3 / cc_e6)",
                      "label": "procedure specification with part of the result already known (not a pre-specification)",
                      "role": "S2 does not choose the manuscript's main procedure; both procedures are always reported",
                      "disclosure": "A1 already tested the same three ladder chains at level delta/18 with the same alpha and "
                                    "the same calibration shot stream; a lower bound of this result was known beforehand. "
                                    "Bound for a reader who regards the choice as data dependent: 3*(delta/3+19*delta/60) "
                                    "= 1.95*delta (3*delta if the earlier development-split order is counted)."},
           "provenance": _provenance(), "summary": summary, "paired": paired, "regression": reg, "per_seed": rows}
    if failed:
        raise SystemExit(f"REGRESSION FAILED ({', '.join(failed)}): nothing was written")
    if not dry_run:
        _write_json(out_path, out)
    return out


# ---------------------------------------------------------------------------------------
# drift mode (E3)
# ---------------------------------------------------------------------------------------
def regress_e3(by_eps_mine, stored):
    """R2: the Bonferroni column of every eps against results/cc_e3_drift_<tag>.json."""
    res = {"tolerance": TOL, "by_eps": {}, "pass": True}
    for eps in EPS_GRID:
        key = str(eps)
        a, b = by_eps_mine["bonferroni"][key], stored["by_eps"][key]
        rm = {int(r["seed"]): r for r in a["rows"]}
        rs = {int(r["seed"]): r for r in b["rows"]}
        seeds = sorted(rs)
        bad_set = sorted(set(rm) ^ set(rs))
        diffs = {}
        mism = 0
        for fld in ("cov", "risk", "alpha"):
            dd, mm = _cmp([rm[s][fld] if s in rm else None for s in seeds], [rs[s][fld] for s in seeds])
            diffs[fld] = dd
            mism += abs(mm)
        viol_mism = sum(int(bool(rm[s]["violated"]) != bool(rs[s]["violated"])) for s in seeds if s in rm)
        agg = {fld: _cmp([a[fld]], [b[fld]])[0] for fld in ("mean_cov", "mean_risk", "max_gap")}
        rec = {"max_abs_diff_rows": diffs, "max_abs_diff_aggregates": agg, "violations_mine": a["violations"],
               "violations_stored": b["violations"], "n_mine": a["n"], "n_stored": b["n"],
               "seed_set_mismatch": bad_set, "nan_pattern_mismatch": mism, "violated_flag_mismatch": viol_mism}
        rec["max_abs_diff"] = max(list(diffs.values()) + list(agg.values()))
        rec["pass"] = (not bad_set and mism == 0 and viol_mism == 0 and a["violations"] == b["violations"]
                       and a["n"] == b["n"] and rec["max_abs_diff"] <= TOL)
        res["by_eps"][key] = rec
        res["pass"] = res["pass"] and rec["pass"]
    res["max_abs_diff_overall"] = max(r["max_abs_diff"] for r in res["by_eps"].values())
    return res


def run_drift(tag, results_dir: Path = RESULTS, out_dir: Path = RESULTS, dry_run=False, cal_cache=None):
    if tag.startswith("sb"):
        raise SystemExit("drift mode is defined for the Credit Card tags only (the E3 analysis exists for q12)")
    out_path = Path(out_dir) / f"cc_s2_drift_fs_{tag}.json"
    if not dry_run:
        _refuse_existing(out_path)
    dumps = load_dumps(tag, results_dir)
    print(f"S2 drift [{tag}] {len(dumps)} seeds | eps grid {EPS_GRID} | certify once on CLEAN calibration, "
          f"deploy on p' = (1-eps) p + eps/2", flush=True)
    cfg = {proc: {} for proc in PROCEDURES}
    alphas = {}
    for d in dumps:
        seed = int(d["seed"])
        cs = cal_cache[seed] if (cal_cache is not None and seed in cal_cache) else calibration_stats(d)
        alphas[seed] = cs["alpha"]
        for proc in PROCEDURES:
            best = select_config(certify(cs["p"], proc), cs["m"])
            if best is not None:
                cfg[proc][seed] = (cs["alpha"], float(LAMBDA_GRID[best[2]]), float(DSHOT_GRID[best[1]]))
    for proc in PROCEDURES:
        print(f"  certified on clean calibration [{proc}]: {len(cfg[proc])}/{len(dumps)} seeds", flush=True)

    cache = {}
    by_eps = {proc: {} for proc in PROCEDURES}
    print(f"\n{'eps':>6} | " + " | ".join(f"{p[:5]:>5}: cov    risk   alpha  viol  max gap" for p in PROCEDURES))
    for eps in EPS_GRID:
        line = f"{eps:>6.3f} |"
        for proc in PROCEDURES:
            rows = []
            for d in dumps:
                seed = int(d["seed"])
                if seed not in cfg[proc]:
                    continue
                alpha, lam, dsh = cfg[proc][seed]
                key = (seed, lam, dsh, eps)
                if key not in cache:
                    cache[key] = deploy(d, lam, dsh, eps=eps)
                dep = cache[key]
                if dep["n_accept"] == 0:
                    rows.append({"seed": seed, "cov": 0.0, "risk": None, "alpha": alpha, "violated": False,
                                 "lambda": lam, "dshot": dsh})
                else:
                    rows.append({"seed": seed, "cov": dep["test_cov"], "risk": dep["test_risk"], "alpha": alpha,
                                 "violated": bool(dep["test_risk"] > alpha), "lambda": lam, "dshot": dsh})
            if rows:
                cov = float(np.mean([r["cov"] for r in rows]))
                rk_list = [r["risk"] for r in rows if r["risk"] is not None]
                rk = float(np.mean(rk_list)) if rk_list else None
                al = float(np.mean([r["alpha"] for r in rows]))
                gaps = [r["risk"] - r["alpha"] for r in rows if r["risk"] is not None]
                gap = float(max(gaps)) if gaps else None
            else:
                cov = rk = al = gap = None
            vio = int(sum(r["violated"] for r in rows))
            by_eps[proc][str(eps)] = {"mean_cov": cov, "mean_risk": rk, "mean_alpha": al, "violations": vio,
                                      "n": len(rows), "max_gap": gap, "rows": rows}
            f = lambda x, w=7, p=4: f"{x:>{w}.{p}f}" if x is not None else f"{'-':>{w}}"  # noqa: E731
            line += f" {f(cov)} {f(rk)} {f(al)} {vio:>3}/{len(rows):<3} {f(gap, 8)} |"
        print(line, flush=True)

    reg = {}
    e3_path = Path(results_dir) / f"cc_e3_drift_{tag}.json"
    if e3_path.exists():
        # E3 stores NaN risk as NaN; the comparison treats None and NaN alike
        stored = json.loads(e3_path.read_text(encoding="utf-8"))
        reg["R2_e3_drift"] = regress_e3(by_eps, stored)
        reg["R2_e3_drift"]["stored"] = e3_path.name
        r = reg["R2_e3_drift"]
        print(f"  regression R2_e3_drift (Bonferroni column vs {e3_path.name}): {'PASS' if r['pass'] else 'FAIL'} "
              f"max_abs_diff_overall={r['max_abs_diff_overall']:.3e}")
    else:
        print("  no stored E3 analysis for this tag: no regression was possible")

    out = {"config": {"tag": tag, "n_seeds": len(dumps), "eps_grid": EPS_GRID, "alpha_scale": ALPHA_SCALE,
                      "drift": "p' = (1 - eps) p + eps * 0.5 on the test probabilities only; calibration clean",
                      "level_fixed_sequence": LEVEL_FS, "level_bonferroni": LEVEL_BONF,
                      "chain_labels": LADDER_LABELS,
                      "label": "procedure specification with part of the result already known (not a pre-specification)",
                      "role": "S2 does not choose the manuscript's main procedure; both procedures are always reported"},
           "provenance": _provenance(), "deployed_configs": {proc: {str(s): [v[1], v[2]] for s, v in cfg[proc].items()}
                                                              for proc in PROCEDURES},
           "certified_seeds": {proc: len(cfg[proc]) for proc in PROCEDURES},
           "regression": reg, "by_eps": by_eps}
    if any(not r["pass"] for r in reg.values()):
        raise SystemExit("REGRESSION FAILED (R2_e3_drift): nothing was written")
    if not dry_run:
        _write_json(out_path, out)
    return out


# ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="S2: fixed-sequence testing on the ladder-only grid")
    ap.add_argument("--tag", required=True, help="dump tag, e.g. q12 or sb")
    ap.add_argument("--mode", choices=["base", "drift", "all"], default="all")
    ap.add_argument("--results-dir", default=str(RESULTS), help="where dumps and stored analyses are read from")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where outputs are written (never overwritten)")
    ap.add_argument("--dry-run", action="store_true", help="compute and print, write nothing")
    ap.add_argument("--compare-cw-file", default=None,
                    help="stored base-deployment file for regression R1 (default <results-dir>/cc_compare_cw.json)")
    a = ap.parse_args()
    rd, od = Path(a.results_dir), Path(a.out_dir)
    cache = {}
    if a.mode in ("base", "all"):
        run_base(a.tag, rd, od, a.dry_run, cal_cache=cache, compare_cw_file=a.compare_cw_file)
    if a.mode == "drift" or (a.mode == "all" and not a.tag.startswith("sb")):
        print()
        run_drift(a.tag, rd, od, a.dry_run, cal_cache=cache)
    elif a.mode == "all":
        print("\n(drift mode skipped: E3 is a Credit Card analysis; Spambase tags have no drift run)")


if __name__ == "__main__":
    main()
