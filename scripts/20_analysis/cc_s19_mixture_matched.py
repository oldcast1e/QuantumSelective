# -*- coding: utf-8 -*-
"""S19 - matched-cost comparison on the controlled low-margin mixtures (descriptive, no judgement).

Plan:  docs/03_protocols/06_audit_response_plan_v13b.md sections 3 and 6 (S19, required changes R4, R5, R6)
Audit: docs/05_review/21_fable_audit_plan_v13b.md section 2

What is computed. For tag in {q12_ts, sb_ts}, variant in {orig, relabel}, every h of the E2 grid (0, 0.15, 0.3, 0.5, 0.7,
0.85, 1.0) and seeds 0..19 the S11 matched-cost comparison is repeated on the mixture probabilities:
  * the mixtures are rebuilt exactly as S17 does (`cc_s17_frontier_gap.rebuild_mixture`: ONE generator
    default_rng(50000 + seed), order dev, cal, test; `cc_e2r_perseed.mix_checked`);
  * alpha = 0.8 x (error rate of argmax of the MIXED dev probabilities on the variant's dev labels); labels of `orig` are the
    dump's, labels of `relabel` are `cc_e2r_perseed.redraw_labels` (default_rng([52000 + seed, split]) on the mixed
    probabilities);
  * families (plan R4, the convention shared by S11 and e2r): the nine fixed budgets M in {64, 96, 128, 192, 256, 384, 512,
    768, 1024}, the matched family M*_s = floor(c_s) (c_s = mean calibration shots of the deployed ladder configuration) and
    the ladder; EACH family certified on its own 84-configuration grid (28 lambda x 3 delta_shot, Bonferroni delta/84) with
    its own fresh calibration stream default_rng(1000 + seed) and its own fresh test stream default_rng(2000 + seed);
    functions imported from `cc_s11_fine_fixed` (`fixed_record`, `ladder_record`, `gains`, `summarise`), not copied;
  * g_fine, g_cal, g_match and the five-budget g5 per seed exactly as `cc_s11_fine_fixed.gains` defines them (ladder certified:
    cov_ladder - best certified test coverage in the pool, empty pool -> 0; ladder not certified: -(best certified fixed
    coverage of the nine), same for the three definitions).
Per (tag, variant, h): `cc_s11_fine_fixed.summarise` over ALL 20 seeds (denominator 20): mean, two-sided 95% t interval,
number of seeds with a positive gain, number of seeds with a certified ladder, comparator counts; additionally the number of
seeds whose ladder is certified but whose g_match pool is empty ("no comparator") and the class of each interval
("above zero", "contains zero", "below zero").

Regression (the run stops without output on any difference, plan R5): (1) the three checks of S17 plus its g identity
(`cc_s17_frontier_gap.check_task`, `check_regression`): hard-component share, seed-mean test margin and the ladder replay at
the stored configuration against the stored `cc_e2r_perseed_<tag>.json`; (2) for every (variant, h, seed) the five-budget
fixed records (64, 128, 256, 512, 1024), the ladder record, alpha and g5 equal the stored e2r `per_seed[variant][h][seed]`
(`fixed`, `ladder`, `alpha`, `g`) within 1e-12. Check (2) is the only comparison that sees the labels of `relabel`.

Usage:  python scripts/20_analysis/cc_s19_mixture_matched.py --tag q12_ts [--workers 4] [--checks-only]
Refuses to overwrite its output. CPU only (numpy / scipy), one BLAS thread per process. The worker pool only splits the
independent (seed, h) cells (each cell builds its own generators); the numbers do not depend on the worker count.
`--checks-only` runs checks (1) and (2) and writes nothing; it computes no g_fine, g_cal, g_match, no summary.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import datetime as _dt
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
import cc_e2_heterogeneity as E2                       # noqa: E402  (frozen)
import cc_e2r_perseed as E2R                           # noqa: E402
import cc_s11_fine_fixed as S11                        # noqa: E402
import cc_s17_frontier_gap as S17                      # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v13b.md sections 3 and 6 (S19, R4 to R6)"
AUDIT = "docs/05_review/21_fable_audit_plan_v13b.md"
TAGS = ("q12_ts", "sb_ts")
TOL = S17.TOL
CLASS_NAME = {"above": "above zero", "contains_0": "contains zero", "below": "below zero"}


# ------------------------------------------------------------------------------------- per (variant, h, seed)
def variant_data(d, mix: dict, seed: int, variant: str):
    """(yd, yc, yt, alpha) of one variant, as `cc_e2r_perseed.process_h` builds them."""
    pd_, pc, pt = mix["dev"][0], mix["cal"][0], mix["test"][0]
    if variant == "orig":
        yd, yc, yt = d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int)
    else:
        yd = E2R.redraw_labels(pd_, seed, E2R.SPLITS["dev"])
        yc = E2R.redraw_labels(pc, seed, E2R.SPLITS["cal"])
        yt = E2R.redraw_labels(pt, seed, E2R.SPLITS["test"])
    alpha = E2R.DEFAULT_ALPHA_SCALE * float((pd_.argmax(1) != yd).mean())
    return yd, yc, yt, alpha


def base_records(pc, pt, yc, yt, seed: int, alpha: float) -> dict:
    """The five budgets of the regression, the ladder with c_s, and g5 (S11 functions; fresh streams per family)."""
    fixed5 = {str(M): S11.fixed_record(pc, pt, yc, yt, M, seed, alpha) for M in S11.BASE_MS}
    lad, c_s = S11.ladder_record(pc, pt, yc, yt, seed, alpha)
    g5 = E2R.gain_from_records(fixed5, lad)[0]
    return {"alpha": float(alpha), "fixed5": fixed5, "ladder": lad, "c_s": c_s, "g5": g5}


def finish_row(pc, pt, yc, yt, seed: int, alpha: float, base: dict) -> dict:
    """Add the four fine budgets and the matched family to the base records and form the S11 gains (the part of
    `cc_s11_fine_fixed.analyse_seed` after its regression)."""
    fixed = {M: base["fixed5"][str(M)] for M in S11.BASE_MS}
    for M in S11.FINE_MS:
        if M not in fixed:
            fixed[M] = S11.fixed_record(pc, pt, yc, yt, M, seed, alpha)
    fixed = {M: fixed[M] for M in S11.FINE_MS}
    lad, c_s = base["ladder"], base["c_s"]
    m_star = int(math.floor(c_s)) if c_s is not None else None
    star = S11.fixed_record(pc, pt, yc, yt, m_star, seed, alpha) if m_star is not None else None
    if m_star is not None and m_star in fixed and star != fixed[m_star]:
        raise SystemExit(f"seed {seed}: M*={m_star} family differs from the same budget in the nine")
    g = S11.gains(lad, c_s, fixed, star, m_star)
    g_ref = E2R.gain_from_records({str(M): v for M, v in fixed.items()}, lad)[0]
    if g["g_fine"]["g"] != g_ref:
        raise SystemExit(f"seed {seed}: g_fine {g['g_fine']['g']} differs from gain_from_records {g_ref}")
    return {"seed": seed, "alpha": float(alpha), "fixed5": base["fixed5"], "ladder": lad, "g5": base["g5"],
            "fixed9": {str(M): v for M, v in fixed.items()}, "c_s_ladder_cal_shots": c_s,
            "t_s_ladder_test_shots": lad.get("test_shots"), "M_star": m_star, "M_star_record": star, "gains": g}


# ------------------------------------------------------------------------------------- worker tasks
def check_task19(t: dict) -> dict:
    """Phase 1: S17's mixture and replay quantities plus the base records of every variant at one (seed, h)."""
    out = S17.check_task(t)
    d = np.load(t["dump"])
    seed = int(d["seed"])
    mix = S17.rebuild_mixture(d, t["h"], seed)
    out["base"] = {}
    for v in S17.VARIANTS:
        _yd, yc, yt, alpha = variant_data(d, mix, seed, v)
        out["base"][v] = base_records(mix["cal"][0], mix["test"][0], yc, yt, seed, alpha)
    return out


def compute_task19(t: dict) -> dict:
    """Phase 2: the four fine budgets, the matched family and the gains of every variant at one (seed, h)."""
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    mix = S17.rebuild_mixture(d, t["h"], seed)
    out = {}
    for v in S17.VARIANTS:
        _yd, yc, yt, alpha = variant_data(d, mix, seed, v)
        base = t["base"][v]
        if alpha != base["alpha"]:
            raise SystemExit(f"seed {seed} h {t['h']} {v}: alpha {alpha} differs from the checked base {base['alpha']}")
        out[v] = finish_row(mix["cal"][0], mix["test"][0], yc, yt, seed, alpha, base)
    return out


# ------------------------------------------------------------------------------------- regression (R5)
def _max_numeric_diff(ours: dict, ref: dict, keys) -> float:
    mx = 0.0
    for k in keys:
        if k in ours and k in ref and not isinstance(ours[k], bool) and not isinstance(ref[k], bool):
            mx = max(mx, abs(float(ours[k]) - float(ref[k])))
    return mx


def check_base(e2r: dict, ph1: dict) -> dict:
    """R5: five-budget records, ladder record, alpha and g5 equal the stored e2r per_seed values (1e-12)."""
    bad, n_rec, mx = [], 0, 0.0
    for v in S17.VARIANTS:
        for h in S17.H_GRID:
            hs = str(h)
            for s in S17.SEEDS:
                st = e2r["per_seed"][v][hs][s]
                if int(st["seed"]) != s:
                    bad.append(f"{v} h {hs}: stored seed order differs at index {s}")
                    continue
                b = ph1[(hs, s)]["base"][v]
                where = f"{v} h {hs} seed {s}"
                probs = []
                for M in S11.BASE_MS:
                    probs += S11.compare_record(b["fixed5"][str(M)], st["fixed"][str(M)], S11.FIXED_KEYS, TOL,
                                                f"fixed[{M}]")
                    mx = max(mx, _max_numeric_diff(b["fixed5"][str(M)], st["fixed"][str(M)], S11.FIXED_KEYS))
                    n_rec += 1
                probs += S11.compare_record(b["ladder"], st["ladder"], S11.LADDER_KEYS, TOL, "ladder")
                mx = max(mx, _max_numeric_diff(b["ladder"], st["ladder"], S11.LADDER_KEYS))
                n_rec += 1
                for name, a, r in (("alpha", b["alpha"], st["alpha"]), ("g5", b["g5"], st["g"])):
                    dif = abs(float(a) - float(r))
                    mx = max(mx, dif)
                    if dif > TOL:
                        probs.append(f"{name}: {a} vs {r}")
                bad += [f"{where}: {p}" for p in probs]
    if bad:
        raise SystemExit("REGRESSION FAILED (no output written): five-budget / ladder / g records differ from the stored "
                         "e2r values: " + " | ".join(bad[:6]) + (f" | ... {len(bad)} failures in all" if len(bad) > 6 else ""))
    return {"compared": "per (variant, h, seed): fixed records at M = 64, 128, 256, 512, 1024, ladder record, alpha and g "
                        "against cc_e2r_perseed_<tag>.json per_seed[variant][h][seed] (fixed, ladder, alpha, g)",
            "n_cells": len(S17.VARIANTS) * len(S17.H_GRID) * len(S17.SEEDS), "n_records_compared": n_rec,
            "max_abs_diff_numeric_fields": mx, "tolerance": TOL, "pass": True}


# ------------------------------------------------------------------------------------- summary of one cell
def cell_summary(rows: list) -> dict:
    s = S11.summarise(rows)
    n = len(rows)
    out = {"n_seeds": n, "summary": s}
    cert = [r for r in rows if r["ladder"]["certified"]]
    out["n_ladder_certified"] = len(cert)
    out["n_ladder_not_certified"] = n - len(cert)
    out["n_ladder_certified_no_comparator"] = {
        name: int(sum(1 for r in cert if r["gains"][name]["comparator"] is None)) for name in S11.DEFS}
    out["n_ladder_not_certified_no_fixed_certified"] = int(sum(
        1 for r in rows if not r["ladder"]["certified"] and r["gains"]["g_match"]["comparator"] is None))
    out["summarise_counts_none_includes_uncertified_seeds"] = {
        name: int(s["comparators"][name]["counts"].get("none", 0)) for name in S11.DEFS}
    out["interval_class"] = {name: CLASS_NAME[s["gain"][name]["interval_side"]] for name in ("g5",) + S11.DEFS}
    out["n_positive"] = {name: int(s["gain"][name]["n_positive"]) for name in ("g5",) + S11.DEFS}
    return out


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S19: matched-cost comparison on the controlled low-margin mixtures")
    ap.add_argument("--tag", required=True, choices=TAGS)
    ap.add_argument("--results-dir", default=str(RESULTS), help="stored e2r (and S7 for S17's loader) results and "
                                                                "results/instances")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=4, help="processes over the independent (seed, h) cells")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression checks only; no g_fine, g_cal, g_match or summary is computed, no output is written")
    return ap


def free_memory_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().available / 2 ** 30, 2)
    except Exception:
        return None


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    out_path = od / f"cc_s19_mixture_matched_{tag}.json"
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    dumps = S17.seed_files(rd / "instances", tag)
    if sorted(dumps) != S17.SEEDS:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {S17.SEEDS}")
    e2r_path, e2r, _s7_path, _s7 = S17.load_stored(rd, tag)
    if E2R.DEFAULT_ALPHA_SCALE != float(e2r["config"]["alpha_scale"]) or E2R.DEFAULT_ALPHA_SCALE != S11.A2.ALPHA_SCALE:
        raise SystemExit("REFUSED: alpha scale differs between e2r, its stored config and A2")

    def log(msg):
        print(msg, flush=True)

    mem0 = free_memory_gb()
    log(f"S19 [{tag}] variants {list(S17.VARIANTS)}, h {S17.H_GRID}, seeds {S17.SEEDS[0]}..{S17.SEEDS[-1]} | "
        f"workers={a.workers} threads/process={os.environ.get('OMP_NUM_THREADS')} | free memory {mem0} GB | "
        f"{'CHECKS ONLY' if a.checks_only else 'full run'}")
    t0 = time.time()
    tasks = []
    for h in S17.H_GRID:
        for s in S17.SEEDS:
            lad = {}
            for v in S17.VARIANTS:
                L = e2r["per_seed"][v][str(h)][s]["ladder"]
                if int(e2r["per_seed"][v][str(h)][s]["seed"]) != s:
                    raise SystemExit(f"stored seed order differs at {v} h {h} index {s}")
                lad[v] = ({"lambda": float(L["lambda"]), "dshot": float(L["dshot"]),
                           "test_shots": float(L["test_shots"])} if L["certified"] else None)
            tasks.append({"tag": tag, "h": h, "seed": s, "dump": str(dumps[s]), "ladders": lad})
    log("phase 1: mixture rebuild, S17's three checks, then the five-budget / ladder / g records against the stored e2r")
    ph1 = S17.run_tasks(check_task19, tasks, a.workers, "phase 1", log)
    regression = S17.check_regression(e2r, ph1)
    for k, v in regression.items():
        log(f"  PASS {k}: " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk != "pass"))
    regression["R5_five_budgets_ladder_alpha_g_equal_stored_e2r"] = check_base(e2r, ph1)
    v = regression["R5_five_budgets_ladder_alpha_g_equal_stored_e2r"]
    log("  PASS R5_five_budgets_ladder_alpha_g_equal_stored_e2r: "
        + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk not in ("pass", "compared")))
    t_phase1 = round(time.time() - t0, 1)
    if a.checks_only:
        log(f"checks only: all regression checks pass ({t_phase1}s); no output written")
        return None
    log("phase 2: four fine budgets, the matched family M*_s and the gains (S11 definitions)")
    t1 = time.time()
    tasks2 = [dict(t, base={v_: ph1[(str(t["h"]), t["seed"])]["base"][v_] for v_ in S17.VARIANTS}) for t in tasks]
    ph2 = S17.run_tasks(compute_task19, tasks2, a.workers, "phase 2", log)
    t_phase2 = round(time.time() - t1, 1)

    per_seed, per_h = {v_: {} for v_ in S17.VARIANTS}, {v_: {} for v_ in S17.VARIANTS}
    for v_ in S17.VARIANTS:
        for h in S17.H_GRID:
            hs = str(h)
            rows = [ph2[(hs, s)][v_] for s in S17.SEEDS]
            per_seed[v_][hs] = rows
            per_h[v_][hs] = cell_summary(rows)
    fz1 = S17.frozen_state()
    if not all(v_["match"] for v_ in fz1.values()):
        raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                         + ", ".join(k for k, v_ in fz1.items() if not v_["match"]))
    regression["frozen_files_sha256"] = {"before": fz0, "after": fz1,
                                         "all_equal_D21_before_and_after": bool(
                                             all(v_["match"] for v_ in fz0.values())
                                             and all(v_["match"] for v_ in fz1.values()))}
    mh = S17.module_hashes()
    mh["sha256"][Path(__file__).name] = S17.sha256_file(Path(__file__))
    out = {"config": {"tag": tag, "plan": PLAN, "audit": AUDIT, "variants": list(S17.VARIANTS), "h": S17.H_GRID,
                      "seeds": S17.SEEDS, "fixed_Ms_fine": S11.FINE_MS, "fixed_Ms_base": S11.BASE_MS,
                      "matched_budget": "M*_s = floor(c_s), c_s = mean calibration shots of the deployed ladder "
                                        "configuration; certified like the other families",
                      "lambda_grid": [float(x) for x in E2.LAMBDA_GRID], "dshot_grid": [float(x) for x in E2.DSHOT_GRID],
                      "L_family": E2.L_FAMILY, "delta": S11.DELTA_FWER, "family_level": S11.DELTA_FWER / E2.L_FAMILY,
                      "alpha": "0.8 x error rate of argmax of the mixed dev probabilities on the variant's dev labels",
                      "t_easy": E2R.DEFAULT_T_EASY, "t_hard": E2R.DEFAULT_T_HARD,
                      "streams": {"mixture": f"default_rng({E2R.MIX_STREAM} + seed), order dev, cal, test",
                                  "relabel": f"default_rng([{E2R.RELABEL_STREAM} + seed, split]) on the mixed probabilities",
                                  "cal": "fresh default_rng(1000 + seed) per family (each fixed budget, M*_s, ladder)",
                                  "test": "fresh default_rng(2000 + seed) per family (each fixed budget, M*_s, ladder)"},
                      "definitions": {
                          "g5": "A2 / e2r gain on [64, 128, 256, 512, 1024] (regression value)",
                          "g_fine": "pool = certified budgets of the nine with M <= t_s (t_s = mean test shots of the ladder)",
                          "g_cal": "pool = certified budgets of the nine with M <= c_s",
                          "g_match": "pool = the g_cal pool plus the M*_s family if certified; the comparison is the ladder "
                                     "against the certified fixed budget, certified separately, with the largest test "
                                     "coverage at or below the ladder's mean calibration shots",
                          "comparator": "largest test coverage in the pool (ties -> smallest M); empty pool -> comparison "
                                        "coverage 0",
                          "ladder_not_certified": "-max test coverage over the certified budgets of the nine (0 if none), "
                                                  "same for all three definitions",
                          "denominator": "mean and interval always over all 20 seeds",
                          "no_comparator_counts": "n_ladder_certified_no_comparator counts seeds with a certified ladder "
                                                  "and an empty pool; summarise_counts_none_includes_uncertified_seeds is "
                                                  "S11.summarise comparators.<def>.counts.none, which also counts seeds "
                                                  "with an uncertified ladder and no certified fixed budget"},
                      "table_notes": ["each family is certified separately; this is not a certification for choosing one "
                                      "family among several",
                                      "the comparator is chosen by test coverage, which favours the fixed budgets",
                                      "profiles are synthetic mixtures (temperature transform); relabel draws synthetic "
                                      "labels from the transformed probabilities and alpha changes with h"],
                      "interval": "two-sided 95% t interval over the 20 seeds (cc_s6_early_deferral.t_interval)",
                      "interval_class": CLASS_NAME, "workers": a.workers},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "command_line": [Path(sys.executable).name] + sys.argv,
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(),
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "free_memory_gb_at_start": mem0,
                          "modules": mh,
                          "e2r_file_sha256": {e2r_path.name: S17.sha256_file(e2r_path)},
                          "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in S17.SEEDS},
                          "elapsed_sec": round(time.time() - t0, 1), "elapsed_phase1_sec": t_phase1,
                          "elapsed_phase2_sec": t_phase2},
           "regression": regression, "per_h": per_h, "per_seed": per_seed}
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    od.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(out_path)
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
