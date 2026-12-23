# -*- coding: utf-8 -*-
"""S18 - shots a fixed read needs to reach the ladder's exact coverage (descriptive, no judgement).

Plan:  docs/03_protocols/06_audit_response_plan_v13b.md sections 2 and 6 (S18, required changes R1, R2, R3)
Audit: docs/05_review/21_fable_audit_plan_v13b.md section 1

Per seed, at the ladder's deployed configuration (lambda, delta_shot), no new shot draws, exact probabilities:
  c_lad  exact coverage of the ladder (`b_U.ladder_E.cov_exact` of `cc_s7_cost_diagnostics.analyse_seed`)
  B      expected shots of the ladder (`d_shots.B_expected_shots` of the same function)
  M_eq   scanning M = 1, 2, 3, ... WITHOUT skipping (no bisection: the exact fixed-read coverage is not monotone in M),
         the first integer M whose exact fixed-read coverage (`cc_ladder_dp.fixed_accept_prob`, mean over the test
         split) at the same (lambda, delta_shot) is >= c_lad; M is scanned up to 4096; when no M <= 4096 reaches c_lad
         the seed is recorded as "not reached", M_eq is set to 4096 for the ratio and this is stated
  r      B / M_eq (shot ratio), saving 1 - r
Per tag: mean, median and two-sided 95% t interval (`cc_s6_early_deferral.t_interval`) of r and of 1 - r; mean, median
and range of M_eq and of B; the ratio of the means (mean B / mean M_eq), labelled as such (it differs from the mean of r).

Configuration source (plan R2):
  main tags (q12_ts, sb_ts)     results/cc_s7_cost_diagnostics_<tag>.json per_seed[]: lambda, dshot, c_lad, B. Regression
                                checks: the exact fixed-read coverage at M = 64, 128, 256, 512, 1024 equals the stored
                                `b_U.fixed_M<M>.cov_exact` (1e-12), and (lambda, dshot) equals results/cc_s11_fine_fixed_<tag>.json
                                per_seed[].ladder.
  confirmation tags (q12_ts_cf seeds 20..29, sb_ts_cf seeds 20..39)
                                (lambda, dshot) from results/cc_s11_fine_fixed_<tag>.json per_seed[].ladder (checked against
                                results/cc_s6_early_deferral_<tag>.json per_seed[].policies.E, 1e-12); c_lad and B computed from
                                the dump's p_exact_test with `cc_s7_cost_diagnostics.analyse_seed` (its Proposition A identity
                                residual must be <= 1e-9).
The plan has no rule for a seed whose ladder is not certified; such a seed stops the run (none exists in the four tags).

Usage:  python scripts/20_analysis/cc_s18_equal_coverage_shots.py --tag q12_ts [--workers 4] [--checks-only]
Refuses to overwrite its output. CPU only (numpy / scipy), one BLAS thread per process. The worker pool only splits the
independent seeds; the numbers do not depend on the worker count. `--checks-only` runs the regression checks and writes
nothing; it computes no M_eq, no r, no summary statistic.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import datetime as _dt
import json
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
import cc_ladder_dp as DP                              # noqa: E402
import cc_s7_cost_diagnostics as S7                    # noqa: E402
import cc_s17_frontier_gap as S17                      # noqa: E402  (run_tasks, summ, frozen_state, module_hashes, ...)
from cc_s6_early_deferral import describe              # noqa: E402  (frozen)

PLAN = "docs/03_protocols/06_audit_response_plan_v13b.md sections 2 and 6 (S18, R1 to R3)"
AUDIT = "docs/05_review/21_fable_audit_plan_v13b.md"
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
MAIN_TAGS = ("q12_ts", "sb_ts")
CHECK_MS = (64, 128, 256, 512, 1024)
M_CAP = 4096
TOL = S17.TOL
PROPA_TOL = 1e-9
KEY = "-"                                              # S17.run_tasks keys results by (str(h), seed)


# ------------------------------------------------------------------------------------- the definition
def find_m_eq(p1, lam: float, dshot: float, c_lad: float, m_cap: int = M_CAP, progress=None) -> dict:
    """First integer M in 1..m_cap (every integer, in order) with exact fixed-read coverage >= c_lad.

    The coverage is `cc_ladder_dp.fixed_accept_prob(p1, M, lam, dshot).mean()`. No bisection and no skipping (plan R1).
    Returns {reached, M_eq (= m_cap when not reached), cov_fixed_at_M_eq, cov_fixed_at_M_eq_minus_1, n_evaluated,
    max_cov_scanned, M_at_max_cov_scanned}.
    """
    t0, prev = time.time(), None
    best, best_M = -1.0, None
    for M in range(1, int(m_cap) + 1):
        cov = float(DP.fixed_accept_prob(p1, M, lam, dshot).mean())
        if cov > best:
            best, best_M = cov, M
        if cov >= c_lad:
            return {"reached": True, "M_eq": M, "cov_fixed_at_M_eq": cov, "cov_fixed_at_M_eq_minus_1": prev,
                    "n_evaluated": M, "max_cov_scanned": best, "M_at_max_cov_scanned": best_M}
        prev = cov
        if progress is not None and M % 32 == 0:
            progress(M, time.time() - t0)
    return {"reached": False, "M_eq": int(m_cap), "cov_fixed_at_M_eq": prev, "cov_fixed_at_M_eq_minus_1": None,
            "n_evaluated": int(m_cap), "max_cov_scanned": best, "M_at_max_cov_scanned": best_M}


def ratio_fields(B: float, m_eq: int) -> dict:
    r = float(B) / float(m_eq)
    return {"r": r, "saving_1_minus_r": 1.0 - r}


# ------------------------------------------------------------------------------------- worker tasks
def check_task18(t: dict) -> dict:
    """Phase 1 (main tags): exact fixed-read coverage at M in CHECK_MS vs the stored S7 cov_exact."""
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    p1 = np.asarray(d["p_exact_test"])[:, 1]
    diffs = {}
    for M in CHECK_MS:
        cov = float(DP.fixed_accept_prob(p1, M, t["lambda"], t["dshot"]).mean())
        diffs[str(M)] = abs(cov - float(t["stored_fixed_cov_exact"][str(M)]))
    return {"seed": seed, "abs_diff_by_M": diffs}


def scan_task18(t: dict) -> dict:
    """Phase 2: c_lad and B (stored for the main tags, computed for the confirmation tags), then the M_eq scan."""
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    p1 = np.asarray(d["p_exact_test"])[:, 1]
    lam, dsh = float(t["lambda"]), float(t["dshot"])
    t0 = time.time()
    rec = {"seed": seed, "lambda": lam, "dshot": dsh}
    if t["stored"] is not None:
        rec.update({"c_lad": float(t["stored"]["c_lad"]), "B": float(t["stored"]["B"]),
                    "c_lad_B_source": "stored cc_s7_cost_diagnostics per_seed"})
    else:
        a = S7.analyse_seed(p1, lam, dsh)
        resid = max(abs(v["propA_residual"]) for v in a["b_U"].values())
        if resid > PROPA_TOL:
            raise SystemExit(f"REGRESSION FAILED seed {seed}: Proposition A residual {resid:.3e} > {PROPA_TOL}")
        rec.update({"c_lad": float(a["b_U"]["ladder_E"]["cov_exact"]), "B": float(a["d_shots"]["B_expected_shots"]),
                    "c_lad_B_source": "computed: cc_s7_cost_diagnostics.analyse_seed(p_exact_test[:, 1], lambda, dshot)",
                    "max_abs_propA_residual": resid,
                    "one_draw_test_cov_stored_S11": float(t["one_draw"]["test_cov"]),
                    "one_draw_test_shots_stored_S11": float(t["one_draw"]["test_shots"])})
    progress = None
    if t.get("progress_file"):
        pf = Path(t["progress_file"])

        def progress(M, sec):
            pf.write_text(f"seed {seed} M {M} elapsed {sec:.0f}s", encoding="utf-8")
    scan = find_m_eq(p1, lam, dsh, rec["c_lad"], int(t["m_cap"]), progress)
    rec.update(scan)
    rec.update(ratio_fields(rec["B"], rec["M_eq"]))
    rec["elapsed_sec"] = round(time.time() - t0, 1)
    return rec


# ------------------------------------------------------------------------------------- summary
def summarise_tag(rows: list) -> dict:
    r = [x["r"] for x in rows]
    sav = [x["saving_1_minus_r"] for x in rows]
    m_eq = [x["M_eq"] for x in rows]
    B = [x["B"] for x in rows]
    mean_B, mean_M = float(np.mean(B)), float(np.mean(m_eq))
    not_reached = [x["seed"] for x in rows if not x["reached"]]
    out = {"n_seeds": len(rows), "n_reached": len(rows) - len(not_reached), "seeds_not_reached_at_m_cap": not_reached,
           "r": {**S17.summ(r), **describe(r)},
           "saving_1_minus_r": {**S17.summ(sav), **describe(sav)},
           "M_eq": {"mean": mean_M, **describe(m_eq)},
           "B": {"mean": mean_B, **describe(B)},
           "c_lad_mean": float(np.mean([x["c_lad"] for x in rows])),
           "ratio_of_means": {"mean_B_over_mean_M_eq": mean_B / mean_M,
                              "one_minus_mean_B_over_mean_M_eq": 1.0 - mean_B / mean_M,
                              "note": "ratio of the two means, NOT the mean of the per-seed ratios r"},
           "labels": {"r_mean": "mean over seeds of the per-seed ratio r = B / M_eq",
                      "saving_mean": "mean over seeds of 1 - r (equals 1 - mean r)",
                      "ratio_of_means": "mean B divided by mean M_eq; a different number from the mean of r",
                      "not_reached_rule": "seeds whose fixed-read coverage stays below c_lad up to M = 4096 are listed; "
                                          "their M_eq is 4096 and r is computed with 4096"}}
    return out


# ------------------------------------------------------------------------------------- stored inputs
def load_inputs(tag: str, rd: Path) -> dict:
    """Seeds, configuration, stored fields and the regression bookkeeping inputs of one tag."""
    seeds = TAG_SEEDS[tag]
    dumps = S17.seed_files(rd / "instances", tag)
    if sorted(dumps) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {seeds}")
    s11_path = rd / f"cc_s11_fine_fixed_{tag}.json"
    if not s11_path.exists():
        raise SystemExit(f"REFUSED: stored input {s11_path} is missing")
    s11 = json.loads(s11_path.read_text(encoding="utf-8"))
    if list(s11["config"]["seeds"]) != seeds or [int(r["seed"]) for r in s11["per_seed"]] != seeds:
        raise SystemExit(f"REFUSED: seeds of {s11_path.name} differ from the plan {seeds}")
    if not all(r["ladder"]["certified"] for r in s11["per_seed"]):
        raise SystemExit(f"STOP: a ladder in {s11_path.name} is not certified; the plan has no rule for that")
    s11_lad = {int(r["seed"]): r["ladder"] for r in s11["per_seed"]}
    files = {s11_path.name: s11_path}
    inp = {"seeds": seeds, "dumps": dumps, "files": files, "s11_ladder": s11_lad, "cfg": {}, "stored": {},
           "one_draw": {}, "stored_fixed": {}}
    if tag in MAIN_TAGS:
        s7_path = rd / f"cc_s7_cost_diagnostics_{tag}.json"
        if not s7_path.exists():
            raise SystemExit(f"REFUSED: stored input {s7_path} is missing")
        s7 = json.loads(s7_path.read_text(encoding="utf-8"))
        if s7["config"]["skipped_seeds_ladder_not_certified"]:
            raise SystemExit("STOP: the stored S7 file skips seeds (ladder not certified); the plan has no rule for that")
        if [int(r["seed"]) for r in s7["per_seed"]] != seeds:
            raise SystemExit(f"REFUSED: seeds of {s7_path.name} differ from the plan {seeds}")
        files[s7_path.name] = s7_path
        for r in s7["per_seed"]:
            s = int(r["seed"])
            inp["cfg"][s] = (float(r["lambda"]), float(r["dshot"]))
            inp["stored"][s] = {"c_lad": float(r["b_U"]["ladder_E"]["cov_exact"]),
                                "B": float(r["d_shots"]["B_expected_shots"])}
            inp["stored_fixed"][s] = {str(M): float(r["b_U"][f"fixed_M{M}"]["cov_exact"]) for M in CHECK_MS}
    else:
        s6_path = rd / f"cc_s6_early_deferral_{tag}.json"
        if not s6_path.exists():
            raise SystemExit(f"REFUSED: stored input {s6_path} is missing")
        s6 = json.loads(s6_path.read_text(encoding="utf-8"))
        files[s6_path.name] = s6_path
        s6_e = {int(r["seed"]): r["policies"]["E"] for r in s6["per_seed"]}
        if sorted(s6_e) != seeds:
            raise SystemExit(f"REFUSED: seeds of {s6_path.name} differ from the plan {seeds}")
        for s in seeds:
            L = s11_lad[s]
            inp["cfg"][s] = (float(L["lambda"]), float(L["dshot"]))
            inp["one_draw"][s] = {"test_cov": float(L["test_cov"]), "test_shots": float(L["test_shots"])}
            inp["stored"][s] = None
        inp["s6_ladder"] = s6_e
    return inp


def config_checks(tag: str, inp: dict) -> dict:
    """(lambda, dshot) of the plan's source equals the second stored source (1e-12); raises on a difference."""
    bad, n, mx = [], 0, 0.0
    for s in inp["seeds"]:
        lam, dsh = inp["cfg"][s]
        other = inp["s11_ladder"][s] if tag in MAIN_TAGS else inp["s6_ladder"][s]
        for name, a, b in (("lambda", lam, float(other["lambda"])), ("dshot", dsh, float(other["dshot"]))):
            dif = abs(a - b)
            n += 1
            mx = max(mx, dif)
            if dif > TOL:
                bad.append(f"seed {s} {name}: {a} vs {b}")
    if bad:
        raise SystemExit("REGRESSION FAILED (no output written): configuration sources differ: " + " | ".join(bad[:6]))
    return {"compared": "S7 per_seed (lambda, dshot) vs S11 per_seed[].ladder" if tag in MAIN_TAGS
            else "S11 per_seed[].ladder (lambda, dshot) vs S6 per_seed[].policies.E", "n_compared": n,
            "max_abs_diff": mx, "tolerance": TOL, "pass": True}


def check_fixed_coverages(ph1: dict) -> dict:
    bad, n, mx = [], 0, 0.0
    for s, r in sorted(ph1.items(), key=lambda kv: kv[0][1]):
        for M, dif in r["abs_diff_by_M"].items():
            n += 1
            mx = max(mx, dif)
            if dif > TOL:
                bad.append(f"seed {r['seed']} M {M}: |recomputed - stored cov_exact| = {dif:.3e}")
    if bad:
        raise SystemExit("REGRESSION FAILED (no output written): " + " | ".join(bad[:6]))
    return {"compared": "exact fixed-read coverage at M = 64, 128, 256, 512, 1024 vs stored S7 b_U.fixed_M<M>.cov_exact",
            "n_compared": n, "max_abs_diff": mx, "tolerance": TOL, "pass": True}


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S18: shots a fixed read needs to reach the ladder's exact coverage")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="stored S7 / S11 / S6 results and results/instances")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=4, help="processes over the independent seeds")
    ap.add_argument("--progress-dir", default=None,
                    help="optional scratch directory: each seed task writes 'seed M elapsed' there (monitoring only)")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression checks only; no M_eq, r or summary is computed, no output is written")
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
    out_path = od / f"cc_s18_equal_coverage_shots_{tag}.json"
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    inp = load_inputs(tag, rd)
    seeds = inp["seeds"]
    pdir = Path(a.progress_dir) if a.progress_dir else None
    if pdir is not None:
        pdir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    mem0 = free_memory_gb()
    log(f"S18 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} "
        f"threads/process={os.environ.get('OMP_NUM_THREADS')} | free memory {mem0} GB | "
        f"{'CHECKS ONLY' if a.checks_only else 'full run'}")
    t0 = time.time()
    regression = {"configuration_sources_agree": config_checks(tag, inp)}
    log("  PASS configuration_sources_agree: " + ", ".join(
        f"{k}={v}" for k, v in regression["configuration_sources_agree"].items() if k != "pass"))
    tasks = []
    for s in seeds:
        lam, dsh = inp["cfg"][s]
        tasks.append({"tag": tag, "h": KEY, "seed": s, "dump": str(inp["dumps"][s]), "lambda": lam, "dshot": dsh,
                      "stored": inp["stored"][s], "stored_fixed_cov_exact": inp["stored_fixed"].get(s),
                      "one_draw": inp["one_draw"].get(s), "m_cap": M_CAP,
                      "progress_file": str(pdir / f"{tag}_seed{s}.txt") if pdir is not None else None})
    if tag in MAIN_TAGS:
        log("phase 1: fixed-read coverage at M = 64..1024 vs the stored S7 cov_exact")
        ph1 = S17.run_tasks(check_task18, tasks, a.workers, "phase 1", log)
        regression["fixed_read_coverage_equals_stored_S7_cov_exact"] = check_fixed_coverages(ph1)
        v = regression["fixed_read_coverage_equals_stored_S7_cov_exact"]
        log("  PASS fixed_read_coverage_equals_stored_S7_cov_exact: "
            + ", ".join(f"{k}={vv}" for k, vv in v.items() if k not in ("pass", "compared")))
    t_phase1 = round(time.time() - t0, 1)
    if a.checks_only:
        log(f"checks only: all regression checks pass ({t_phase1}s); no output written")
        return None
    log(f"phase 2: M_eq scan (M = 1..{M_CAP}, every integer), c_lad and B "
        f"{'from the stored S7 file' if tag in MAIN_TAGS else 'from analyse_seed'}")
    t1 = time.time()
    ph2 = S17.run_tasks(scan_task18, tasks, a.workers, "phase 2", log)
    t_phase2 = round(time.time() - t1, 1)
    rows = [ph2[(KEY, s)] for s in seeds]
    summary = summarise_tag(rows)
    if tag not in MAIN_TAGS:
        regression["analyse_seed_propA_identity"] = {
            "max_abs_residual": max(x["max_abs_propA_residual"] for x in rows), "tolerance": PROPA_TOL, "pass": True}
    fz1 = S17.frozen_state()
    if not all(v["match"] for v in fz1.values()):
        raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                         + ", ".join(k for k, v in fz1.items() if not v["match"]))
    regression["frozen_files_sha256"] = {"before": fz0, "after": fz1,
                                         "all_equal_D21_before_and_after": bool(
                                             all(v["match"] for v in fz0.values()) and all(v["match"] for v in fz1.values()))}
    mh = S17.module_hashes()
    mh["sha256"][Path(__file__).name] = S17.sha256_file(Path(__file__))
    out = {"config": {"tag": tag, "plan": PLAN, "audit": AUDIT, "seeds": seeds, "m_cap": M_CAP,
                      "check_Ms": list(CHECK_MS),
                      "definitions": {
                          "c_lad": "exact ladder coverage at the deployed (lambda, dshot), mean over the test split "
                                   "(b_U.ladder_E.cov_exact of cc_s7_cost_diagnostics.analyse_seed)",
                          "B": "expected ladder shots at the same configuration (d_shots.B_expected_shots)",
                          "M_eq": "first integer M = 1, 2, 3, ... (every integer, no bisection) whose exact fixed-read "
                                  "coverage (cc_ladder_dp.fixed_accept_prob, mean over the test split) at the same "
                                  "(lambda, dshot) is >= c_lad; M <= 4096, else 'not reached' and M_eq = 4096",
                          "r": "B / M_eq", "saving": "1 - r",
                          "monotonicity": "the exact fixed-read coverage is not monotone in M (acceptance set is two tails "
                                          "at an integer threshold, sawtooth); M_eq is the first crossing, larger M may fall "
                                          "below c_lad again",
                          "scope": "same threshold: the fixed read is placed at the ladder's (lambda, delta_shot) and is not "
                                   "certified separately; not the same kind of comparison as S11 or S19"},
                      "configuration_source": ("stored S7 per_seed (lambda, dshot, c_lad, B)" if tag in MAIN_TAGS else
                                               "stored S11 per_seed[].ladder (lambda, dshot); c_lad and B from analyse_seed"),
                      "workers": a.workers},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "command_line": [Path(sys.executable).name] + sys.argv,
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(),
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "free_memory_gb_at_start": mem0,
                          "modules": mh,
                          "stored_file_sha256": {n: S17.sha256_file(p) for n, p in inp["files"].items()},
                          "dumps_sha256": {inp["dumps"][s].name: S17.sha256_file(inp["dumps"][s]) for s in seeds},
                          "elapsed_sec": round(time.time() - t0, 1), "elapsed_phase1_sec": t_phase1,
                          "elapsed_phase2_sec": t_phase2},
           "regression": regression, "summary": summary, "per_seed": rows}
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
