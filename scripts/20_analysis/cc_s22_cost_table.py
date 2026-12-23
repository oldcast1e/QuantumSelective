# -*- coding: utf-8 -*-
"""S22 - cost table of the deployed configurations (stored values only, no new shot draw, descriptive).

Plan:  docs/03_protocols/06_audit_response_plan_v14.md section 2.3 (S22, required change R12)
Audit: docs/05_review/24_fable_audit_plan_v14.md section 4

Per task (tag), main procedure delta/3 (`fs_d54` of results/cc_s8_fs_levels_<tag>.json, per-chain level delta/54), five budgets
B in {64, 128, 256, 512, 1024}:
  (a) mean calibration shots and mean test shots of the deployed configuration (mean over the seeds that deploy), the number of
      seeds whose mean test shots exceed B and the largest excess ratio max (test shots / B - 1) over those seeds;
  (b) the most shots one request can use: 1024 for the ladder, M for the fixed policy `M<M>` of the deployed configuration;
  (c) calibration cost: one 1024-shot record per calibration input, shared by every configuration, would cost n_cal x 1024 shots
      ("would suffice": the experiment drew a fresh stream per policy); per seed this divided by the mean test shots of that seed's
      B = 256 deployed configuration is the "deployment request equivalent"; its mean (of the per-seed values) and range.
n_cal is the stored calibration split size of each seed (`per_seed[].n_cal` of the S8 file, checked against the A1 file).
The nominal-level procedure (`primary` of results/cc_a1_fixed_sequence_<tag>.json, delta/18) is tabulated the same way as a
supplementary block.

Stored sanity checks (stop without output): the stored delta/54 level, A1 and S8 agree on alpha and n_cal for every seed, the
deployed configuration's calibration shots do not exceed B (the selection rule), a fixed policy's calibration and test shots both
equal M, a ladder's shots are at most 1024.

Usage:  python scripts/20_analysis/cc_s22_cost_table.py --tag q12_ts [--checks-only]
A third-dataset tag is added by a runner through TAG_SEEDS before main(). Refuses to overwrite its output. CPU only, stored values only.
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
import cc_a1_fixed_sequence as A1                      # noqa: E402
import cc_s17_frontier_gap as S17                      # noqa: E402
from cc_s6_early_deferral import describe              # noqa: E402  (frozen)

PLAN = "docs/03_protocols/06_audit_response_plan_v14.md section 2.3 (S22, R12)"
AUDIT = "docs/05_review/24_fable_audit_plan_v14.md section 4"
PLAN_FILE = ROOT / "docs" / "03_protocols" / "06_audit_response_plan_v14.md"
PLAN_SHA256_FINAL = "bf9086b340f24971d1a17ad3c22854952034e120c660aeb65af67ca68aa87eaf"   # after the second audit
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
BUDGETS = list(A1.BUDGETS)
MMAX = int(A1.MMAX)                                    # 1024: the ladder's last stage
CAL_BUDGET = 256                                       # the budget whose deployed test shots convert the calibration cost
PROCS = {"delta_over_3": {"file": "s8", "proc": "fs_d54", "divisor": 54, "label": "delta/3 (main), per-chain delta/54"},
         "nominal": {"file": "a1", "proc": "primary", "divisor": 18, "label": "delta (nominal), per-chain delta/18"}}
TOL = S17.TOL


# ------------------------------------------------------------------------------------- the definition
def max_request_shots(dep: dict) -> int:
    """Most shots one request can use under the deployed configuration: 1024 for the ladder, M for the fixed policy."""
    pol = dep["policy"]
    if pol == "ladder":
        return MMAX
    if pol.startswith("M") and pol[1:].isdigit():
        return int(pol[1:])
    raise SystemExit(f"unknown policy name {pol!r}")


def check_deployment(dep: dict, B: int, where: str) -> None:
    """Stored sanity: selection rule (calibration shots <= B), fixed policy shots equal M, ladder shots <= 1024."""
    if dep["cal_cost"] > B + 1e-9:
        raise SystemExit(f"STORED CHECK FAILED {where} B={B}: calibration shots {dep['cal_cost']} exceed the budget")
    m = max_request_shots(dep)
    if dep["policy"] != "ladder":
        if abs(dep["cal_cost"] - m) > TOL or abs(dep["test_cost"] - m) > TOL:
            raise SystemExit(f"STORED CHECK FAILED {where} B={B}: fixed policy {dep['policy']} shots "
                             f"{dep['cal_cost']}/{dep['test_cost']} differ from M")
    elif dep["cal_cost"] > MMAX + 1e-9 or dep["test_cost"] > MMAX + 1e-9:
        raise SystemExit(f"STORED CHECK FAILED {where} B={B}: ladder shots exceed {MMAX}")


def budget_block(rows: dict, proc: str, B: int) -> dict:
    """The (a) and (b) items of one budget; rows = {seed: stored per_seed row}."""
    seeds = sorted(rows)
    deps = [(s, rows[s]["procedures"][proc]["by_budget"].get(str(B))) for s in seeds]
    dep = [(s, d) for s, d in deps if d is not None]
    cal = [float(d["cal_cost"]) for _, d in dep]
    tst = [float(d["test_cost"]) for _, d in dep]
    over = [(s, float(d["test_cost"])) for s, d in dep if float(d["test_cost"]) > B]
    req = [max_request_shots(d) for _, d in dep]
    pol = {}
    for _, d in dep:
        pol[d["policy"]] = pol.get(d["policy"], 0) + 1
    counts = {}
    for v in req:
        counts[str(v)] = counts.get(str(v), 0) + 1
    return {"budget": B, "n_deployed": len(dep), "undeployed_seeds": [s for s, d in deps if d is None],
            "policy_counts": pol,
            "mean_cal_shots": float(np.mean(cal)) if cal else None, "cal_shots": describe(cal) if cal else None,
            "mean_test_shots": float(np.mean(tst)) if tst else None, "test_shots": describe(tst) if tst else None,
            "n_test_shots_above_B": len(over), "seeds_test_shots_above_B": [s for s, _ in over],
            "max_excess_ratio": (max(v / B - 1.0 for _, v in over) if over else None),
            "max_test_shots_over_B": (max(tst) / B if tst else None),
            "max_request_shots": {"mean": float(np.mean(req)), **describe(req), "counts": counts} if req else None,
            "n_ladder_deployed": int(pol.get("ladder", 0))}


def calibration_cost_block(rows: dict, proc: str) -> dict:
    """Item (c): n_cal x 1024 shots and its conversion to deployment requests at B = 256, per seed and averaged."""
    seeds = sorted(rows)
    per_seed, conv = [], []
    for s in seeds:
        n_cal = int(rows[s]["n_cal"])
        d = rows[s]["procedures"][proc]["by_budget"].get(str(CAL_BUDGET))
        rec = {"seed": s, "n_cal": n_cal, "calibration_record_shots": n_cal * MMAX,
               "test_shots_B256_deployed": None if d is None else float(d["test_cost"]),
               "deployment_request_equivalent": None}
        if d is not None:
            rec["deployment_request_equivalent"] = n_cal * MMAX / float(d["test_cost"])
            conv.append(rec["deployment_request_equivalent"])
        per_seed.append(rec)
    n_cals = sorted({r["n_cal"] for r in per_seed})
    return {"definition": "n_cal x 1024 shots (one 1024-shot record per calibration input shared by all configurations; a "
                          "'would suffice' count, the experiment drew a fresh stream per policy); per seed divided by the mean "
                          "test shots of that seed's B = 256 deployed configuration; mean of the per-seed values",
            "per_seed_unit": "deployment requests",
            "n_cal_values": n_cals, "calibration_record_shots_values": [n * MMAX for n in n_cals],
            "n_seeds_converted": len(conv), "seeds_without_B256_deployment": [r["seed"] for r in per_seed
                                                                               if r["deployment_request_equivalent"] is None],
            "request_equivalent": ({"mean": float(np.mean(conv)), **describe(conv)} if conv else None),
            "per_seed": per_seed}


def procedure_summary(rows: dict, proc: str) -> dict:
    return {"by_budget": {str(B): budget_block(rows, proc, B) for B in BUDGETS},
            "calibration_cost": calibration_cost_block(rows, proc)}


# ------------------------------------------------------------------------------------- inputs and checks
def load_stored(rd: Path, tag: str, seeds: list):
    paths = {"s8": rd / f"cc_s8_fs_levels_{tag}.json", "a1": rd / f"cc_a1_fixed_sequence_{tag}.json"}
    out = {}
    for k, pth in paths.items():
        if not pth.exists():
            raise SystemExit(f"REFUSED: stored input {pth} is missing")
        rows = {int(r["seed"]): r for r in json.loads(pth.read_text(encoding="utf-8"))["per_seed"]}
        if sorted(rows) != seeds:
            raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {pth.name} differ from the plan {seeds}")
        out[k] = rows
    return paths, out


def stored_checks(stored: dict, seeds: list) -> dict:
    """Stop (no output) when a stored sanity condition fails. Returns the record written under regression."""
    n_dep = 0
    for s in seeds:
        s8r, a1r = stored["s8"][s], stored["a1"][s]
        if s8r["n_cal"] != a1r["n_cal"]:
            raise SystemExit(f"STORED CHECK FAILED seed {s}: n_cal {s8r['n_cal']} (S8) vs {a1r['n_cal']} (A1)")
        if abs(float(s8r["alpha"]) - float(a1r["alpha"])) > TOL:
            raise SystemExit(f"STORED CHECK FAILED seed {s}: alpha differs between S8 and A1")
        for name, spec in PROCS.items():
            proc = stored[spec["file"]][s]["procedures"][spec["proc"]]
            if abs(float(proc["level"]) - A1.DELTA_FWER / spec["divisor"]) > 1e-15:
                raise SystemExit(f"STORED CHECK FAILED seed {s} {name}: stored level {proc['level']} is not delta/{spec['divisor']}")
            for B in BUDGETS:
                d = proc["by_budget"].get(str(B))
                if d is not None:
                    check_deployment(d, B, f"seed {s} {name}")
                    n_dep += 1
    return {"checks": ["stored level of fs_d54 = delta/54 and of primary = delta/18",
                       "S8 and A1 agree on n_cal and alpha for every seed",
                       "deployed calibration shots <= B (selection rule)",
                       "fixed policy: calibration and test shots both equal M; ladder: shots <= 1024"],
            "n_deployments_checked": n_dep, "tolerance": TOL, "pass": True}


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
    ap = argparse.ArgumentParser(description="S22: cost table of the deployed configurations (stored values only)")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="stored S8 / A1 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--checks-only", action="store_true", help="stored sanity checks only; nothing is tabulated or written")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    out_path = od / f"cc_s22_cost_table_{tag}.json"
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    seeds = TAG_SEEDS[tag]
    t0 = time.time()
    paths, stored = load_stored(rd, tag, seeds)
    reg = {"stored_values_sane": stored_checks(stored, seeds)}
    print(f"S22 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | PASS stored checks "
          f"({reg['stored_values_sane']['n_deployments_checked']} deployments) | "
          f"{'CHECKS ONLY' if a.checks_only else 'full run'}", flush=True)
    if a.checks_only:
        print("checks only: no output written")
        return None
    summary = {name: {"label": spec["label"], "stored_source": f"{paths[spec['file']].name} per_seed[].procedures.{spec['proc']}",
                      **procedure_summary(stored[spec["file"]], spec["proc"])} for name, spec in PROCS.items()}
    fz1 = S17.frozen_state()
    if not all(v_["match"] for v_ in fz1.values()):
        raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                         + ", ".join(k for k, v_ in fz1.items() if not v_["match"]))
    reg["frozen_files_sha256"] = {"before": fz0, "after": fz1,
                                  "all_equal_D21_before_and_after": bool(all(v_["match"] for v_ in fz0.values())
                                                                         and all(v_["match"] for v_ in fz1.values()))}
    mh = S17.module_hashes()
    mh["sha256"][Path(__file__).name] = S17.sha256_file(Path(__file__))
    out = {"config": {"tag": tag, "plan": PLAN, "audit": AUDIT, "seeds": seeds, "budgets": BUDGETS,
                      "main_procedure": "delta_over_3", "mmax": MMAX, "calibration_budget": CAL_BUDGET,
                      "no_new_draws": True,
                      "definitions": {
                          "max_excess_ratio": "max over seeds with test shots > B of (test shots / B - 1); null when no seed "
                                              "exceeds B",
                          "max_request_shots": "1024 for the ladder, M for the fixed policy of the deployed configuration",
                          "calibration_record_shots": "n_cal x 1024 (one 1024-shot record per calibration input shared by "
                                                      "all configurations); a 'would suffice' count",
                          "deployment_request_equivalent": "per seed: calibration_record_shots / test shots of the B = 256 "
                                                           "deployed configuration; summary = mean of the per-seed values",
                          "table_note": "the experiment drew a fresh shot stream per policy (default_rng(1000 + seed) for each "
                                        "policy), not one shared record; the budget constrains the calibration mean shots of "
                                        "the deployed configuration, not each request"}},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "command_line": [Path(sys.executable).name] + sys.argv,
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "modules": mh,
                          "plan_file_sha256": {"file": PLAN_FILE.name, "sha256": S17.sha256_file(PLAN_FILE),
                                               "expected_final": PLAN_SHA256_FINAL,
                                               "match": bool(S17.sha256_file(PLAN_FILE) == PLAN_SHA256_FINAL)},
                          "stored_file_sha256": {p.name: S17.sha256_file(p) for p in paths.values()},
                          "elapsed_sec": round(time.time() - t0, 2)},
           "regression": reg, "summary": summary}
    write_exclusive(out_path, out)
    main_s = summary["delta_over_3"]
    for B in BUDGETS:
        b = main_s["by_budget"][str(B)]
        print(f"  B={B:>4} deployed {b['n_deployed']:>2} cal {b['mean_cal_shots']:.1f} test {b['mean_test_shots']:.1f} "
              f"above B {b['n_test_shots_above_B']} max excess {b['max_excess_ratio']} ladder {b['n_ladder_deployed']}")
    c = main_s["calibration_cost"]
    print(f"  calibration record {c['calibration_record_shots_values']} shots; request equivalent "
          f"{c['request_equivalent']}")
    print(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
