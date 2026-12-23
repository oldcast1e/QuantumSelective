# -*- coding: utf-8 -*-
"""S25 - exact fixed-read coverage curve at the ladder's deployed configuration (figure input, not a new statistic).

Plan:  docs/03_protocols/06_audit_response_plan_v14.md section 2.5 (S25, required change R12)
Audit: docs/05_review/24_fable_audit_plan_v14.md section 4

Per seed, at the ladder's deployed configuration (lambda, delta_shot) (stored S7 per_seed, as S18 reads it), no shot draw, exact
probabilities: the exact coverage of the fixed read, `cc_ladder_dp.fixed_accept_prob(p_exact_test[:, 1], M, lambda, delta_shot).mean()`
(the function S18 scans with), at M = 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048. Stored next to it: the ladder's
exact coverage c_lad and expected shots B (stored S7 `b_U.ladder_E.cov_exact`, `d_shots.B_expected_shots`), the same values S18 uses.

Regression (stops without output on any difference, tolerance 1e-12): the coverage at M = 64, 128, 256, 512, 1024 equals the stored
S7 `b_U.fixed_M<M>.cov_exact`; (lambda, dshot) of S7 equals S11 per_seed[].ladder (the two stored sources S18 compares).
No new statistic: per M the seed mean, sd and two-sided 95% t interval (`cc_s6_early_deferral.t_interval`) are the figure's curve and band.

Usage:  python scripts/20_analysis/cc_s25_fixed_curve.py --tag q12_ts [--workers 4] [--checks-only]
Tags are registered in TAG_SEEDS (the two main tags; a runner may add a tag whose S7 and S11 results exist). Refuses to overwrite its
output. CPU only (numpy / scipy), one BLAS thread per process; the worker pool only splits the independent seeds.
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
import cc_s17_frontier_gap as S17                      # noqa: E402
import cc_s18_equal_coverage_shots as S18              # noqa: E402  (CHECK_MS, the function S18 scans with is DP.fixed_accept_prob)
from cc_s6_early_deferral import describe              # noqa: E402  (frozen)

PLAN = "docs/03_protocols/06_audit_response_plan_v14.md section 2.5 (S25, R12)"
AUDIT = "docs/05_review/24_fable_audit_plan_v14.md section 4"
PLAN_FILE = ROOT / "docs" / "03_protocols" / "06_audit_response_plan_v14.md"
PLAN_SHA256_FINAL = "bf9086b340f24971d1a17ad3c22854952034e120c660aeb65af67ca68aa87eaf"   # after the second audit
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20))}
M_LIST = [32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
CHECK_MS = tuple(S18.CHECK_MS)                          # (64, 128, 256, 512, 1024): the stored S7 values
TOL = S17.TOL
KEY = "-"


# ------------------------------------------------------------------------------------- worker task
def curve_task(t: dict) -> dict:
    """Exact fixed-read coverage of one seed at the given M list (the S18 function, same threshold)."""
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    p1 = np.asarray(d["p_exact_test"])[:, 1]
    lam, dsh = float(t["lambda"]), float(t["dshot"])
    cov = {str(M): float(DP.fixed_accept_prob(p1, M, lam, dsh).mean()) for M in t["ms"]}
    diffs = {str(M): abs(cov[str(M)] - float(t["stored_fixed_cov_exact"][str(M)])) for M in CHECK_MS if str(M) in cov}
    return {"seed": seed, "lambda": lam, "dshot": dsh, "cov_fixed_by_M": cov, "abs_diff_vs_S7": diffs}


# ------------------------------------------------------------------------------------- inputs and checks
def load_inputs(tag: str, rd: Path) -> dict:
    seeds = TAG_SEEDS[tag]
    dumps = S17.seed_files(rd / "instances", tag)
    if sorted(dumps) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {seeds}")
    s7_path, s11_path = rd / f"cc_s7_cost_diagnostics_{tag}.json", rd / f"cc_s11_fine_fixed_{tag}.json"
    for p in (s7_path, s11_path):
        if not p.exists():
            raise SystemExit(f"REFUSED: stored input {p} is missing")
    s7 = json.loads(s7_path.read_text(encoding="utf-8"))
    s11 = json.loads(s11_path.read_text(encoding="utf-8"))
    if s7["config"]["skipped_seeds_ladder_not_certified"]:
        raise SystemExit("STOP: the stored S7 file skips seeds (ladder not certified); the plan has no rule for that")
    if [int(r["seed"]) for r in s7["per_seed"]] != seeds or [int(r["seed"]) for r in s11["per_seed"]] != seeds:
        raise SystemExit(f"REFUSED: seeds of {s7_path.name} or {s11_path.name} differ from the plan {seeds}")
    if not all(r["ladder"]["certified"] for r in s11["per_seed"]):
        raise SystemExit(f"STOP: a ladder in {s11_path.name} is not certified; the plan has no rule for that")
    return {"seeds": seeds, "dumps": dumps, "files": {s7_path.name: s7_path, s11_path.name: s11_path},
            "s7": {int(r["seed"]): r for r in s7["per_seed"]}, "s11_ladder": {int(r["seed"]): r["ladder"] for r in s11["per_seed"]}}


def config_checks(inp: dict) -> dict:
    """(lambda, dshot) of S7 equals S11 per_seed[].ladder (1e-12); raises on a difference."""
    bad, n, mx = [], 0, 0.0
    for s in inp["seeds"]:
        for name in ("lambda", "dshot"):
            dif = abs(float(inp["s7"][s][name]) - float(inp["s11_ladder"][s][name]))
            n += 1
            mx = max(mx, dif)
            if dif > TOL:
                bad.append(f"seed {s} {name}")
    if bad:
        raise SystemExit("REGRESSION FAILED (no output written): configuration sources differ: " + " | ".join(bad[:6]))
    return {"compared": "S7 per_seed (lambda, dshot) vs S11 per_seed[].ladder", "n_compared": n, "max_abs_diff": mx,
            "tolerance": TOL, "pass": True}


def check_stored_coverages(rows: dict) -> dict:
    bad, n, mx = [], 0, 0.0
    for s in sorted(rows):
        for M, dif in rows[s]["abs_diff_vs_S7"].items():
            n += 1
            mx = max(mx, dif)
            if dif > TOL:
                bad.append(f"seed {s} M {M}: |recomputed - stored cov_exact| = {dif:.3e}")
    if bad:
        raise SystemExit("REGRESSION FAILED (no output written): " + " | ".join(bad[:6]))
    return {"compared": "exact fixed-read coverage at M = 64, 128, 256, 512, 1024 vs stored S7 b_U.fixed_M<M>.cov_exact",
            "n_compared": n, "max_abs_diff": mx, "tolerance": TOL, "pass": True}


def write_exclusive(path: Path, obj) -> None:
    text = json.dumps(obj, indent=1, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        raise SystemExit(f"REFUSED: output {path} already exists")


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S25: exact fixed-read coverage curve at the ladder's deployed configuration")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="stored S7 / S11 results and results/instances")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=4, help="processes over the independent seeds")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression checks only (M = 64..1024 vs the stored S7); the other M are not computed, nothing is written")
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
    out_path = od / f"cc_s25_fixed_curve_{tag}.json"
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    inp = load_inputs(tag, rd)
    seeds = inp["seeds"]

    def log(msg):
        print(msg, flush=True)

    mem0 = free_memory_gb()
    ms = list(CHECK_MS) if a.checks_only else list(M_LIST)
    log(f"S25 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | M list {ms} | workers={a.workers} "
        f"threads/process={os.environ.get('OMP_NUM_THREADS')} | free memory {mem0} GB | "
        f"{'CHECKS ONLY' if a.checks_only else 'full run'}")
    t0 = time.time()
    regression = {"configuration_sources_agree": config_checks(inp)}
    log("  PASS configuration_sources_agree")
    tasks = [{"tag": tag, "h": KEY, "seed": s, "dump": str(inp["dumps"][s]), "lambda": inp["s7"][s]["lambda"],
              "dshot": inp["s7"][s]["dshot"], "ms": ms,
              "stored_fixed_cov_exact": {str(M): inp["s7"][s]["b_U"][f"fixed_M{M}"]["cov_exact"] for M in CHECK_MS}}
             for s in seeds]
    ph = S17.run_tasks(curve_task, tasks, a.workers, "seeds", log)
    rows = {s: ph[(KEY, s)] for s in seeds}
    regression["fixed_read_coverage_equals_stored_S7_cov_exact"] = check_stored_coverages(rows)
    v = regression["fixed_read_coverage_equals_stored_S7_cov_exact"]
    log("  PASS fixed_read_coverage_equals_stored_S7_cov_exact: " + ", ".join(
        f"{k}={vv}" for k, vv in v.items() if k not in ("pass", "compared")))
    if a.checks_only:
        log(f"checks only: all regression checks pass ({time.time() - t0:.1f}s); no output written")
        return None
    per_seed = []
    for s in seeds:
        r7 = inp["s7"][s]
        per_seed.append({"seed": s, "lambda": rows[s]["lambda"], "dshot": rows[s]["dshot"],
                         "c_lad": float(r7["b_U"]["ladder_E"]["cov_exact"]),
                         "B": float(r7["d_shots"]["B_expected_shots"]),
                         "cov_fixed_by_M": {str(M): rows[s]["cov_fixed_by_M"][str(M)] for M in M_LIST}})
    per_M = {str(M): {**S17.summ([r["cov_fixed_by_M"][str(M)] for r in per_seed]),
                      **describe([r["cov_fixed_by_M"][str(M)] for r in per_seed])} for M in M_LIST}
    ladder = {"c_lad": {**S17.summ([r["c_lad"] for r in per_seed]), **describe([r["c_lad"] for r in per_seed])},
              "B": {**S17.summ([r["B"] for r in per_seed]), **describe([r["B"] for r in per_seed])}}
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
    out = {"config": {"tag": tag, "plan": PLAN, "audit": AUDIT, "seeds": seeds, "M_list": M_LIST, "check_Ms": list(CHECK_MS),
                      "definition": "exact coverage of the fixed read, cc_ladder_dp.fixed_accept_prob(p_exact_test[:, 1], M, "
                                    "lambda, dshot).mean(), at the ladder's deployed (lambda, dshot) of stored S7; the same "
                                    "function and thresholds as S18",
                      "scope": "same threshold: the fixed read is placed at the ladder's (lambda, delta_shot) and is not "
                               "certified separately",
                      "interval": "two-sided 95% t interval over the seeds (cc_s6_early_deferral.t_interval)",
                      "workers": a.workers},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "command_line": [Path(sys.executable).name] + sys.argv,
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "free_memory_gb_at_start": mem0, "modules": mh,
                          "plan_file_sha256": {"file": PLAN_FILE.name, "sha256": S17.sha256_file(PLAN_FILE),
                                               "expected_final": PLAN_SHA256_FINAL,
                                               "match": bool(S17.sha256_file(PLAN_FILE) == PLAN_SHA256_FINAL)},
                          "stored_file_sha256": {n: S17.sha256_file(p) for n, p in inp["files"].items()},
                          "dumps_sha256": {inp["dumps"][s].name: S17.sha256_file(inp["dumps"][s]) for s in seeds},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": regression, "summary": {"per_M": per_M, "ladder": ladder}, "per_seed": per_seed}
    write_exclusive(out_path, out)
    for M in M_LIST:
        c = per_M[str(M)]
        log(f"  M={M:>4} mean exact coverage {c['mean']:.4f} CI [{c['ci95_t'][0]:.4f}, {c['ci95_t'][1]:.4f}]")
    log(f"  ladder: mean c_lad {ladder['c_lad']['mean']:.4f}, mean B {ladder['B']['mean']:.1f}")
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
