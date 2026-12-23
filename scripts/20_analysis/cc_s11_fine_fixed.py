# -*- coding: utf-8 -*-
"""S11 - matched-cost comparison with a finer fixed-budget grid and a matched budget (descriptive).

Plan: docs/03_protocols/06_audit_response_plan_v11.md section 3.2 (audit docs/05_review/15_fable_audit_plan_v11_v01.md,
required change F2). Per-family certification is exactly A2's E2 path (frozen modules imported, not copied):
  widened lambda grid (28 points) x delta_shot {0.01, 0.05, 0.10} = 84 configurations per family, Bonferroni
  delta/84 inside each family (`E2.certify`), alpha = 0.8 x dev error, calibration shots fresh
  default_rng(1000+seed), test shots fresh default_rng(2000+seed), the maximum-calibration-acceptance configuration
  is deployed. Fixed families: M in [64, 96, 128, 192, 256, 384, 512, 768, 1024] (fixed before the results) plus,
  per seed, the matched family M*_s = floor(c_s). The ladder family is A2's (`E2.ladder_sim`, `E2.ladder_decide`).

Gains per seed (t_s = mean test shots of the deployed ladder, c_s = mean calibration shots of the same deployed
ladder configuration; inside each pool the comparator is the budget with the largest test coverage, as A2):
  g5      A2's g on the five budgets (regression value, = analyze_seed(d)["g"])
  g_fine  pool: certified budgets of the nine with M <= t_s     (main definition)
  g_cal   pool: certified budgets of the nine with M <= c_s
  g_match pool: the g_cal pool plus the M*_s family if certified
  ladder certified:     g = cov_ladder - max(pool)   (empty pool -> 0)
  ladder not certified: g = -max{cov_M : M certified among the nine} (0 if none), the same for all three
                        (`cc_e2r_perseed.gain_from_records` convention).

Regression (the run stops without output on any difference): the five-budget fixed records, the ladder record and
g5 must equal `cc_a2_real_task_gain.analyze_seed(d)` exactly (same process); for the main tags also the stored
results/cc_a2_real_task_gain_<tag>.json per_seed (fixed, ladder, g) within 1e-12; for the confirmation tags the
stored results/cc_s6_early_deferral_<tag>.json per_seed[].fixed, per_seed[].policies.E and per_seed[].q2.g_E within
1e-12.

Usage:  python scripts/20_analysis/cc_s11_fine_fixed.py --tag sb_ts [--label X] [--dry-run]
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
import cc_a2_real_task_gain as A2                       # noqa: E402
import cc_e2_heterogeneity as E2                        # noqa: E402
from cc_e2r_perseed import gain_from_records            # noqa: E402
from cc_s6_early_deferral import t_interval, describe   # noqa: E402
from cc_risk_control import DELTA_FWER                  # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v11.md section 3.2 (S11)"
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb"}
FINE_MS = [64, 96, 128, 192, 256, 384, 512, 768, 1024]
BASE_MS = list(E2.FIXED_MS)                            # [64, 128, 256, 512, 1024]
DEFS = ("g_fine", "g_cal", "g_match")
STORED_TOL = 1e-12
LADDER_KEYS = ("certified", "lambda", "dshot", "cal_accepted", "test_cov", "test_shots", "test_risk", "test_risk_held")
FIXED_KEYS = ("certified", "lambda", "dshot", "cal_accepted", "test_cov", "test_risk", "test_risk_held")
PLAN_MODULES = ("cc_s6_early_deferral.py", "cc_e2_heterogeneity.py", "cc_risk_control.py", "cc_a2_real_task_gain.py",
                "cc_a1_fixed_sequence.py", "cc_e1_joint_grid.py", "cc_a4_baselines.py", "cc_a3_readout_noise.py")


# ------------------------------------------------------------------------------------- families
def fixed_record(pc, pt, yc, yt, M: int, seed: int, alpha: float) -> dict:
    """One fixed-budget family, A2's code path (fresh generators 1000+seed and 2000+seed)."""
    kc = E2.fixed_sim(pc, M, np.random.default_rng(1000 + seed))
    b = E2.certify(lambda lam, dsh: E2.fixed_decide(kc, M, lam, dsh), yc, alpha)
    if b is None:
        return {"certified": False}
    kt = E2.fixed_sim(pt, M, np.random.default_rng(2000 + seed))
    ac, pr = E2.fixed_decide(kt, M, b[1], b[2])
    cov = float(ac.mean()) if ac.any() else 0.0
    risk = float((pr[ac] != yt[ac]).mean()) if ac.any() else 0.0
    return {"certified": True, "lambda": float(b[1]), "dshot": float(b[2]), "cal_accepted": int(b[0]),
            "test_cov": cov, "test_risk": risk, "test_risk_held": bool(risk <= alpha)}


def ladder_record(pc, pt, yc, yt, seed: int, alpha: float):
    """A2's ladder record plus c_s, the mean calibration shots of the deployed ladder configuration."""
    trc = E2.ladder_sim(pc, np.random.default_rng(1000 + seed))
    b = E2.certify(lambda lam, dsh: E2.ladder_decide(trc, lam, dsh)[:2], yc, alpha)
    lad = {"certified": b is not None}
    if b is None:
        return lad, None
    ac, pr, sh = E2.ladder_decide(E2.ladder_sim(pt, np.random.default_rng(2000 + seed)), b[1], b[2])
    risk = float((pr[ac] != yt[ac]).mean()) if ac.any() else 0.0
    lad.update({"lambda": float(b[1]), "dshot": float(b[2]), "cal_accepted": int(b[0]),
                "test_cov": float(ac.mean()), "test_shots": float(sh.mean()),
                "test_risk": risk, "test_risk_held": bool(risk <= alpha)})
    c_s = float(E2.ladder_decide(trc, b[1], b[2])[2].mean())
    return lad, c_s


# ------------------------------------------------------------------------------------- gains
def best_in_pool(pool: dict):
    """(max test coverage, comparator budget) of a pool {M: cov}; ties -> the smallest M; empty -> (None, None)."""
    if not pool:
        return None, None
    best = max(pool.values())
    return best, min(M for M, v in pool.items() if v == best)


def gains(lad: dict, c_s, fixed9: dict, star: dict | None, m_star) -> dict:
    """The three gain definitions of plan 3.2 for one seed. fixed9: {M: record}, star: record of M*_s."""
    cert9 = {int(M): v["test_cov"] for M, v in fixed9.items() if v["certified"]}
    out = {}
    if lad["certified"]:
        t_s = lad["test_shots"]
        pools = {"g_fine": {M: c for M, c in cert9.items() if M <= t_s},
                 "g_cal": {M: c for M, c in cert9.items() if M <= c_s}}
        match = dict(pools["g_cal"])
        if star is not None and star["certified"]:
            match[int(m_star)] = star["test_cov"]
        pools["g_match"] = match
        for name in DEFS:
            best, comp = best_in_pool(pools[name])
            g = lad["test_cov"] - (best if best is not None else 0.0)
            out[name] = {"g": float(g), "pool": sorted(pools[name]), "comparator": comp,
                         "comparator_cov": best,
                         "comparator_over_ladder_test_shots": (comp / t_s) if comp is not None else None}
    else:
        best, comp = best_in_pool(cert9)
        g = 0.0 if (best is None or best == 0) else -float(best)
        for name in DEFS:
            out[name] = {"g": float(g), "pool": sorted(cert9), "comparator": comp, "comparator_cov": best,
                         "comparator_over_ladder_test_shots": None}
    return out


# ------------------------------------------------------------------------------------- regression helpers
def _close(a, b, tol, path, bad):
    if isinstance(b, bool) or isinstance(a, bool):
        if a != b:
            bad.append(f"{path}: {a} vs {b}")
    elif isinstance(b, int) and not isinstance(b, bool):
        if a != b:
            bad.append(f"{path}: {a} vs {b}")
    else:
        if a is None or b is None or abs(float(a) - float(b)) > tol:
            bad.append(f"{path}: {a} vs {b}")


def compare_record(ours: dict, ref: dict, keys, tol: float, path: str) -> list:
    """Compare the given keys of two records; key sets restricted to `keys` must agree."""
    bad = []
    ka = {k for k in keys if k in ours}
    kb = {k for k in keys if k in ref}
    if ka != kb:
        return [f"{path}: keys {sorted(ka)} vs {sorted(kb)}"]
    for k in sorted(ka):
        _close(ours[k], ref[k], tol, f"{path}.{k}", bad)
    return bad


def check_in_process(fixed5: dict, lad: dict, g5: float, a2: dict) -> list:
    bad = []
    if fixed5 != a2["fixed"]:
        bad.append(f"fixed records differ from analyze_seed: {fixed5} vs {a2['fixed']}")
    if lad != a2["ladder"]:
        bad.append(f"ladder record differs from analyze_seed: {lad} vs {a2['ladder']}")
    if g5 != a2["g"]:
        bad.append(f"g {g5} differs from analyze_seed g {a2['g']}")
    return bad


def check_stored(tag: str, fixed5: dict, lad: dict, g5: float, st: dict) -> list:
    """Main tags: st is the stored A2 per_seed row. Confirmation tags: st is the stored S6 per_seed row."""
    bad = []
    st_fixed = st["fixed"]
    if sorted(st_fixed, key=int) != sorted(fixed5, key=int):
        return [f"stored fixed budgets {sorted(st_fixed)} vs {sorted(fixed5)}"]
    for M in fixed5:
        bad += compare_record(fixed5[M], st_fixed[M], FIXED_KEYS, STORED_TOL, f"fixed[{M}]")
    if tag.endswith("_cf"):
        bad += compare_record(lad, st["policies"]["E"], LADDER_KEYS, STORED_TOL, "ladder vs S6 policies.E")
        _close(g5, st["q2"]["g_E"], STORED_TOL, "g vs S6 q2.g_E", bad)
    else:
        bad += compare_record(lad, st["ladder"], LADDER_KEYS, STORED_TOL, "ladder vs A2 ladder")
        _close(g5, st["g"], STORED_TOL, "g vs A2 g", bad)
    return bad


# ------------------------------------------------------------------------------------- per seed
def analyse_seed(d, regression_only: bool = False, tag: str | None = None, stored_row: dict | None = None) -> dict:
    """Five budgets, ladder and g first; checked in process (and against `stored_row` when given) BEFORE the four
    added budgets and the matched family are computed."""
    seed = int(d["seed"])
    pd_, pc, pt = d["p_exact_dev"], d["p_exact_cal"], d["p_exact_test"]
    yd, yc, yt = d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int)
    alpha = A2.ALPHA_SCALE * float((pd_.argmax(1) != yd).mean())
    a2 = A2.analyze_seed(d)                                   # in-process reference
    if alpha != a2["alpha"]:
        raise SystemExit(f"seed {seed}: alpha {alpha} differs from analyze_seed {a2['alpha']}")
    fixed = {M: fixed_record(pc, pt, yc, yt, M, seed, alpha) for M in BASE_MS}
    lad, c_s = ladder_record(pc, pt, yc, yt, seed, alpha)
    fixed5 = {str(M): fixed[M] for M in BASE_MS}
    g5 = gain_from_records(fixed5, lad)[0]
    bad = check_in_process(fixed5, lad, g5, a2)
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (in process): " + "; ".join(bad[:6]))
    if stored_row is not None:
        bad = check_stored(tag, fixed5, lad, g5, stored_row)
        if bad:
            raise SystemExit(f"REGRESSION FAILED seed {seed} vs stored reference: " + "; ".join(bad[:6]))
    row = {"seed": seed, "alpha": alpha, "fixed5": fixed5, "ladder": lad, "g5": g5}
    if regression_only:
        return row
    for M in FINE_MS:
        if M not in fixed:
            fixed[M] = fixed_record(pc, pt, yc, yt, M, seed, alpha)
    fixed = {M: fixed[M] for M in FINE_MS}
    m_star = int(math.floor(c_s)) if c_s is not None else None
    star = fixed_record(pc, pt, yc, yt, m_star, seed, alpha) if m_star is not None else None
    if m_star is not None and m_star in fixed and star != fixed[m_star]:
        raise SystemExit(f"seed {seed}: M*={m_star} family differs from the same budget in the nine")
    g = gains(lad, c_s, fixed, star, m_star)
    # internal consistency: g_fine is A2's definition with the nine budgets
    g_ref = gain_from_records({str(M): v for M, v in fixed.items()}, lad)[0]
    if g["g_fine"]["g"] != g_ref:
        raise SystemExit(f"seed {seed}: g_fine {g['g_fine']['g']} differs from gain_from_records {g_ref}")
    row.update({"fixed9": {str(M): v for M, v in fixed.items()}, "c_s_ladder_cal_shots": c_s,
                "t_s_ladder_test_shots": lad.get("test_shots"), "M_star": m_star, "M_star_record": star,
                "gains": g})
    return row


# ------------------------------------------------------------------------------------- summary
def interval_side(ci):
    if ci is None:
        return None
    if ci[0] > 0:
        return "above"
    if ci[1] < 0:
        return "below"
    return "contains_0"


def summarise(rows: list) -> dict:
    out = {"n_seeds": len(rows), "n_ladder_certified": int(sum(r["ladder"]["certified"] for r in rows))}
    vals = {"g5": [r["g5"] for r in rows]}
    for name in DEFS:
        vals[name] = [r["gains"][name]["g"] for r in rows]
    out["gain"] = {}
    for name, v in vals.items():
        ti = t_interval(v)
        out["gain"][name] = {**ti, **describe(v), "n_positive": int(sum(x > 0 for x in v)),
                             "interval_side": interval_side(ti["ci95_t"])}
    cert = [r for r in rows if r["ladder"]["certified"]]
    out["ladder"] = {"mean_test_shots": float(np.mean([r["t_s_ladder_test_shots"] for r in cert])) if cert else None,
                     "mean_cal_shots": float(np.mean([r["c_s_ladder_cal_shots"] for r in cert])) if cert else None,
                     "mean_test_cov": float(np.mean([r["ladder"]["test_cov"] for r in cert])) if cert else None,
                     "test_shots": describe([r["t_s_ladder_test_shots"] for r in cert]) if cert else None,
                     "cal_shots": describe([r["c_s_ladder_cal_shots"] for r in cert]) if cert else None,
                     "M_star": describe([r["M_star"] for r in cert]) if cert else None}
    out["fixed_certified_seeds"] = {str(M): int(sum(r["fixed9"][str(M)]["certified"] for r in rows)) for M in FINE_MS}
    out["M_star_certified_seeds"] = int(sum(1 for r in cert if r["M_star_record"]["certified"]))
    out["comparators"] = {}
    for name in DEFS:
        cnt = {}
        for r in rows:
            c = r["gains"][name]["comparator"]
            key = "none" if c is None else str(c)
            cnt[key] = cnt.get(key, 0) + 1
        ratios = [r["gains"][name]["comparator_over_ladder_test_shots"] for r in rows
                  if r["gains"][name]["comparator_over_ladder_test_shots"] is not None]
        out["comparators"][name] = {"counts": cnt,
                                    "ratio_to_ladder_test_shots": ({**describe(ratios), "mean": float(np.mean(ratios)),
                                                                    "n": len(ratios)} if ratios else None)}
    sides = {name: out["gain"][name]["interval_side"] for name in DEFS}
    rule = {"interval_sides": sides,
            "all_three_above_0": bool(all(s == "above" for s in sides.values())),
            "any_contains_0": bool(any(s == "contains_0" for s in sides.values())),
            "any_below_0": bool(any(s == "below" for s in sides.values()))}
    branches = []
    if rule["all_three_above_0"]:
        branches.append("1")
    if rule["any_contains_0"]:
        branches.append("2")
    if rule["any_below_0"]:
        branches.append("3")
    rule["branches_applying"] = branches
    rule["branch_text"] = {"1": "all three intervals above 0", "2": "at least one interval contains 0",
                           "3": "at least one interval below 0"}
    out["wording_rule"] = rule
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


def stored_path(rd: Path, tag: str) -> Path:
    return rd / (f"cc_s6_early_deferral_{tag}.json" if tag.endswith("_cf") else f"cc_a2_real_task_gain_{tag}.json")


def build_parser():
    ap = argparse.ArgumentParser(description="S11: matched-cost comparison with a finer fixed-budget grid")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--label", default=None, help="writes cc_s11_fine_fixed_<tag>_<label>.json (re-run after an output)")
    ap.add_argument("--results-dir", default=str(RESULTS), help="where dumps and the stored A2 / S6 file are read")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--dry-run", action="store_true",
                    help="regression checks only (five budgets, ladder, g); no output, no new quantity printed")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    rd, od = Path(a.results_dir), Path(a.out_dir)
    out_path = od / (f"cc_s11_fine_fixed_{a.tag}" + (f"_{a.label}" if a.label else "") + ".json")
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    seeds = TAG_SEEDS[a.tag]
    files = seed_files(rd / "instances", a.tag)
    if sorted(files) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(files)} differ from the plan {seeds}")
    sp = stored_path(rd, a.tag)
    if not sp.exists():
        raise SystemExit(f"REFUSED: stored reference {sp} is missing")
    stored = {int(r["seed"]): r for r in json.loads(sp.read_text(encoding="utf-8"))["per_seed"]}
    if sorted(stored) != seeds:
        raise SystemExit(f"REFUSED: stored seeds {sorted(stored)} in {sp.name} differ from the plan {seeds}")
    print(f"S11 [{a.tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | "
          f"{'DRY RUN: five budgets, ladder and g only' if a.dry_run else 'budgets ' + str(FINE_MS) + ' + M*'} | "
          f"stored reference {sp.name} | threads={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    t0 = time.time()
    rows = []
    for s in seeds:
        d = np.load(files[s])
        if int(d["seed"]) != s:
            raise SystemExit(f"seed field {int(d['seed'])} differs from file name {files[s].name}")
        row = analyse_seed(d, regression_only=a.dry_run, tag=a.tag, stored_row=stored[s])
        bad = check_stored(a.tag, row["fixed5"], row["ladder"], row["g5"], stored[s])
        if bad:
            raise SystemExit(f"REGRESSION FAILED seed {s} vs {sp.name}: " + "; ".join(bad[:6]))
        rows.append(row)
        print(f"  seed {s:2d}: five budgets, ladder and g equal analyze_seed (exact) and {sp.name} (<= 1e-12) "
              f"({time.time() - t0:.0f}s)", flush=True)
    print(f"regression PASS: {len(rows)} seeds", flush=True)
    if a.dry_run:
        print("dry run: no output written")
        return None
    summary = summarise(rows)
    out = {"config": {"tag": a.tag, "dataset": DATASET[a.tag], "plan": PLAN, "seeds": seeds,
                      "role": ("confirmation seeds (already opened in S3 and S6): descriptive values"
                               if a.tag.endswith("_cf") else "main seeds"),
                      "fixed_Ms_fine": FINE_MS, "fixed_Ms_base": BASE_MS,
                      "matched_budget": "M*_s = floor(c_s), c_s = mean calibration shots of the deployed ladder "
                                        "configuration; certified like the other families",
                      "lambda_grid": [float(x) for x in E2.LAMBDA_GRID], "dshot_grid": [float(x) for x in E2.DSHOT_GRID],
                      "L_family": E2.L_FAMILY, "delta": DELTA_FWER, "family_level": DELTA_FWER / E2.L_FAMILY,
                      "alpha_scale": A2.ALPHA_SCALE,
                      "streams": {"cal": "fresh default_rng(1000+seed) per family", "test": "fresh default_rng(2000+seed) per family"},
                      "definitions": {
                          "g5": "A2 g on [64,128,256,512,1024] (regression value)",
                          "g_fine": "pool = certified budgets of the nine with M <= t_s (main definition)",
                          "g_cal": "pool = certified budgets of the nine with M <= c_s",
                          "g_match": "pool = g_cal pool plus the M*_s family if certified",
                          "comparator": "largest test coverage in the pool (ties -> smallest M); empty pool -> 0",
                          "ladder_not_certified": "-max test coverage over the certified budgets of the nine (0 if none), "
                                                  "same for all three definitions"},
                      "table_notes": ["the four added budgets and the M*_s family are comparison-only and not part of "
                                      "the deployment certification of the joint grid (360 configurations)",
                                      "each family is certified separately; this is not a certification for choosing "
                                      "one family among several",
                                      "the comparator is chosen by test coverage, which favours the fixed budgets"],
                      "summary_interval": "two-sided 95% t interval over seeds (cc_s6_early_deferral.t_interval)"},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "command_line": [Path(sys.executable).name] + sys.argv,
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "modules": module_hashes(),
                          "dumps_sha256": {files[s].name: sha256_file(files[s]) for s in seeds},
                          "stored_reference_sha256": {sp.name: sha256_file(sp)},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": {"in_process": "fixed (5 budgets), ladder and g equal cc_a2_real_task_gain.analyze_seed(d) "
                                        "exactly, every seed",
                          "stored": (f"{sp.name}: per_seed[].fixed, per_seed[].policies.E, per_seed[].q2.g_E within "
                                     f"{STORED_TOL}" if a.tag.endswith("_cf") else
                                     f"{sp.name}: per_seed[].fixed, ladder, g within {STORED_TOL}"),
                          "result": "PASS (run aborts without output otherwise)"},
           "summary": summary, "per_seed": rows}
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    od.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(out_path)
    for name in ("g5",) + DEFS:
        gs = summary["gain"][name]
        ci = gs["ci95_t"]
        print(f"  {name:<8} mean {gs['mean']:+.4f} CI [{ci[0]:+.4f}, {ci[1]:+.4f}] positive {gs['n_positive']}/{len(rows)}")
    print(f"  wording rule branches: {summary['wording_rule']['branches_applying']}")
    print(f"wrote {out_path}")
    return out


if __name__ == "__main__":
    main()
