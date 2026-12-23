# -*- coding: utf-8 -*-
"""S20 - matched-cost gain with a comparator chosen on the calibration split (descriptive, plan reading rule applies).

Plan:  docs/03_protocols/06_audit_response_plan_v14.md section 2.1 (S20, required change R1)
Audit: docs/05_review/24_fable_audit_plan_v14.md sections 2 and 11 (S20 part)

Motivation. `cc_s11_fine_fixed.gains` picks, inside the pool of separately certified fixed budgets, the budget whose TEST
coverage is largest. A deployment cannot look at the test split, so that comparator favours the fixed side. S20 repeats the
three gain definitions with a comparator chosen on the calibration split.

Definition (plan 2.1 after R1), per seed, for each of g_fine, g_cal, g_match:
  pool       the stored `gains.<def>.pool` of the S11 / S19 record (the pool is read, never rebuilt from test values);
             members' `cal_accepted` and `test_cov` come from `fixed9` and, for M*, from `M_star_record`
             (a budget M* equal to one of the nine is one pool member and is counted once: the pool is a set of integers);
  comparator the pool member with the largest `cal_accepted` (calibration acceptance count); ties -> the smallest M;
  g^cal      ladder certified:      ladder test coverage - test coverage of that comparator;
                                    empty pool -> comparison coverage 0 (g^cal = g, as in S11);
             ladder NOT certified:  pool = every certified budget of the nine (as stored); the value
                                    -(test coverage of the comparator with the largest `cal_accepted`, ties -> smaller M)
                                    is used for all three definitions (0 if no budget of the nine is certified).
Property known in advance: the test coverage of the comparator cannot exceed the largest test coverage in the pool, so
g^cal >= g for every seed and cell. The run stops without output if g^cal < g anywhere (floating-point subtraction is
monotone, so the comparison is exact, no tolerance).

Inputs (stored only, no shot draws):
  results/cc_s11_fine_fixed_<tag>.json              (real tasks; tag registration in TAG_SEEDS)
  results/cc_s19_mixture_matched_<tag>.json         (--mixture; both variants, seven h; tags in MIXTURE_TAGS)

Regression (stops without output on any difference, tolerance 1e-12): the test-selected g_fine, g_cal, g_match are
recomputed from the stored records with `cc_s11_fine_fixed.gains` (imported) and compared with the stored
`gains.<def>.g`, `.comparator`, `.comparator_cov`, `.pool`; the test-selected per-tag (per-cell) summary recomputed with
`cc_s11_fine_fixed.summarise` is compared with the stored summary (mean, interval, positive count).

Report per tag (and per mixture cell, same values): mean, two-sided 95% t interval (`cc_s6_early_deferral.t_interval`),
number of seeds with a positive gain, number of seeds whose calibration-selected comparator equals the test-selected one
(an empty pool on both sides counts as equal), interval class ("above zero" / "contains zero" / "below zero"), next to the same
statistics of the test-selected value. Reading rule of plan 2.1: above zero -> gain exists, contains zero -> not
distinguishable, below zero -> the fixed budget is higher.

Usage:  python scripts/20_analysis/cc_s20_cal_selected_comparator.py --tag q12_ts [--mixture] [--checks-only]
A third-dataset tag is added by a runner through TAG_SEEDS (and, if a mixture file exists, MIXTURE_TAGS) before main().
Refuses to overwrite its output. CPU only, stored values only.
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
import cc_s11_fine_fixed as S11                        # noqa: E402
import cc_s17_frontier_gap as S17                      # noqa: E402  (frozen_state, module_hashes, sha256_file, TOL)
from cc_s6_early_deferral import describe, t_interval  # noqa: E402  (frozen)

PLAN = "docs/03_protocols/06_audit_response_plan_v14.md section 2.1 (S20, R1)"
AUDIT = "docs/05_review/24_fable_audit_plan_v14.md sections 2 and 11"
PLAN_FILE = ROOT / "docs" / "03_protocols" / "06_audit_response_plan_v14.md"
PLAN_SHA256_FINAL = "bf9086b340f24971d1a17ad3c22854952034e120c660aeb65af67ca68aa87eaf"   # after the second audit
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
MIXTURE_TAGS = ["q12_ts", "sb_ts"]
DEFS = tuple(S11.DEFS)                                  # ("g_fine", "g_cal", "g_match")
TOL = S17.TOL
CLASS_NAME = {"above": "above zero", "contains_0": "contains zero", "below": "below zero"}
READING_RULE = {"above": "gain exists (이득이 있다)", "contains_0": "not distinguishable (구별되지 않는다)",
                "below": "the fixed budget is higher (고정 예산이 높다)"}


# ------------------------------------------------------------------------------------- the definition
def _pool_records(row: dict, pool) -> dict:
    """{M: record} of the pool members. fixed9 holds the nine budgets; M* comes from M_star_record. Raises on a gap."""
    fixed9 = {int(M): v for M, v in row["fixed9"].items()}
    star_m = row.get("M_star")
    out = {}
    for M in pool:
        M = int(M)
        if M in fixed9:
            rec = fixed9[M]
            star = row.get("M_star_record")
            if star_m is not None and M == int(star_m) and star is not None and star != rec:
                raise SystemExit(f"seed {row['seed']}: M*={M} record differs from the same budget in the nine")
        elif star_m is not None and M == int(star_m) and row.get("M_star_record") is not None:
            rec = row["M_star_record"]
        else:
            raise SystemExit(f"seed {row['seed']}: pool member M={M} has no stored record (not in fixed9, not M*)")
        if not rec.get("certified"):
            raise SystemExit(f"seed {row['seed']}: pool member M={M} is not certified")
        if "cal_accepted" not in rec or "test_cov" not in rec:
            raise SystemExit(f"seed {row['seed']}: pool member M={M} lacks cal_accepted or test_cov")
        out[M] = rec
    return out


def select_by_cal(recs: dict):
    """(comparator M, tied M list) of {M: record}: largest cal_accepted, ties -> the smallest M; empty -> (None, [])."""
    if not recs:
        return None, []
    top = max(int(r["cal_accepted"]) for r in recs.values())
    tied = sorted(M for M, r in recs.items() if int(r["cal_accepted"]) == top)
    return tied[0], tied


def cal_selected_row(row: dict) -> dict:
    """The S20 quantities of one stored seed row (an S11 / S19 per-seed record): one block per definition."""
    lad = row["ladder"]
    out = {}
    for name in DEFS:
        stored = row["gains"][name]
        pool = [int(M) for M in stored["pool"]]
        recs = _pool_records(row, pool)
        comp, tied = select_by_cal(recs)
        comp_cov = float(recs[comp]["test_cov"]) if comp is not None else None
        if lad["certified"]:
            g_cal = float(lad["test_cov"]) - (comp_cov if comp_cov is not None else 0.0)
        else:
            g_cal = 0.0 if (comp_cov is None or comp_cov == 0) else -float(comp_cov)
        g_test = float(stored["g"])
        if g_cal < g_test:                                         # exact: float subtraction is monotone
            raise SystemExit(f"STOP (no output written): g^cal {g_cal!r} < g {g_test!r} at seed {row['seed']}, {name} "
                             f"(the plan states g^cal >= g for every seed)")
        out[name] = {"pool": pool, "g_test_selected": g_test, "comparator_test_selected": stored["comparator"],
                     "comparator_cov_test_selected": stored["comparator_cov"],
                     "comparator_cal_selected": comp, "comparator_cal_selected_cal_accepted":
                         (int(recs[comp]["cal_accepted"]) if comp is not None else None),
                     "comparator_cal_selected_test_cov": comp_cov, "cal_accepted_ties": tied if len(tied) > 1 else [],
                     "g_cal_selected": g_cal,
                     "same_comparator": bool(comp == stored["comparator"])}
    return out


# ------------------------------------------------------------------------------------- regression
def recompute_test_selected(row: dict) -> dict:
    """The stored test-selected gains recomputed by `cc_s11_fine_fixed.gains` from the stored records."""
    fixed9 = {int(M): v for M, v in row["fixed9"].items()}
    return S11.gains(row["ladder"], row["c_s_ladder_cal_shots"], fixed9, row["M_star_record"], row["M_star"])


def check_row(row: dict, where: str) -> float:
    """Recomputed test-selected g, comparator, comparator_cov, pool == stored (1e-12); returns the largest numeric diff."""
    mine = recompute_test_selected(row)
    mx = 0.0
    for name in DEFS:
        a, b = mine[name], row["gains"][name]
        for key in ("g", "comparator_cov"):
            if (a[key] is None) != (b[key] is None):
                raise SystemExit(f"REGRESSION FAILED (no output written): {where} seed {row['seed']} {name}.{key}: "
                                 f"{a[key]!r} vs stored {b[key]!r}")
            if a[key] is not None:
                dif = abs(float(a[key]) - float(b[key]))
                mx = max(mx, dif)
                if dif > TOL:
                    raise SystemExit(f"REGRESSION FAILED (no output written): {where} seed {row['seed']} {name}.{key}: "
                                     f"{a[key]!r} vs stored {b[key]!r} (diff {dif:.3e})")
        if a["comparator"] != b["comparator"] or [int(x) for x in a["pool"]] != [int(x) for x in b["pool"]]:
            raise SystemExit(f"REGRESSION FAILED (no output written): {where} seed {row['seed']} {name}: comparator or pool "
                             f"{a['comparator']!r}/{a['pool']!r} vs stored {b['comparator']!r}/{b['pool']!r}")
    return mx


def check_summary(rows: list, stored_summary: dict, where: str) -> float:
    """`cc_s11_fine_fixed.summarise(rows)` gain statistics == the stored summary (mean, interval, positive count)."""
    mine = S11.summarise(rows)
    mx = 0.0
    for name in ("g5",) + DEFS:
        a, b = mine["gain"][name], stored_summary["gain"][name]
        for key in ("mean", "sd"):
            mx = max(mx, abs(float(a[key]) - float(b[key])))
        for i in (0, 1):
            mx = max(mx, abs(float(a["ci95_t"][i]) - float(b["ci95_t"][i])))
        if a["n_positive"] != b["n_positive"] or a["interval_side"] != b["interval_side"]:
            raise SystemExit(f"REGRESSION FAILED (no output written): {where} {name} n_positive or interval side "
                             f"{a['n_positive']}/{a['interval_side']} vs stored {b['n_positive']}/{b['interval_side']}")
    if mx > TOL:
        raise SystemExit(f"REGRESSION FAILED (no output written): {where} recomputed summary differs from the stored one "
                         f"(max diff {mx:.3e})")
    return mx


# ------------------------------------------------------------------------------------- summary
def gain_stats(values) -> dict:
    ti = t_interval(values)
    side = S11.interval_side(ti["ci95_t"])
    return {**ti, **describe(values), "n_positive": int(sum(x > 0 for x in values)), "interval_side": side,
            "interval_class": CLASS_NAME[side] if side else None}


def summarise_cell(rows: list, blocks: list) -> dict:
    """Per-definition statistics of the calibration-selected and the test-selected value over the seeds of one cell."""
    n = len(rows)
    out = {"n_seeds": n, "n_ladder_certified": int(sum(r["ladder"]["certified"] for r in rows)),
           "n_ladder_not_certified": int(sum(not r["ladder"]["certified"] for r in rows))}
    for name in DEFS:
        g_cal = [b[name]["g_cal_selected"] for b in blocks]
        g_tst = [b[name]["g_test_selected"] for b in blocks]
        cal, tst = gain_stats(g_cal), gain_stats(g_tst)
        same = int(sum(b[name]["same_comparator"] for b in blocks))
        out[name] = {
            "cal_selected": cal, "test_selected": tst,
            "n_same_comparator": same, "n_different_comparator": n - same,
            "n_empty_pool": int(sum(not b[name]["pool"] for b in blocks)),
            "n_g_cal_greater_than_g": int(sum(a > b for a, b in zip(g_cal, g_tst))),
            "n_cal_accepted_ties": int(sum(bool(b[name]["cal_accepted_ties"]) for b in blocks)),
            "class_cal_selected": cal["interval_class"], "class_test_selected": tst["interval_class"],
            "class_differs_from_test_selected": bool(cal["interval_side"] != tst["interval_side"]),
            "reading_rule_branch_cal_selected": READING_RULE.get(cal["interval_side"]),
            "reading_rule_branch_test_selected": READING_RULE.get(tst["interval_side"])}
    return out


# ------------------------------------------------------------------------------------- inputs
def load_real(tag: str, rd: Path):
    path = rd / f"cc_s11_fine_fixed_{tag}.json"
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    d = json.loads(path.read_text(encoding="utf-8"))
    seeds = TAG_SEEDS[tag]
    if list(d["config"]["seeds"]) != seeds or [int(r["seed"]) for r in d["per_seed"]] != seeds:
        raise SystemExit(f"REFUSED: seeds of {path.name} differ from the plan {seeds}")
    return path, d


def load_mixture(tag: str, rd: Path):
    path = rd / f"cc_s19_mixture_matched_{tag}.json"
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    d = json.loads(path.read_text(encoding="utf-8"))
    seeds = TAG_SEEDS[tag]
    variants, hs = list(d["config"]["variants"]), [str(h) for h in d["config"]["h"]]
    if list(d["config"]["seeds"]) != seeds:
        raise SystemExit(f"REFUSED: seeds of {path.name} differ from the plan {seeds}")
    for v in variants:
        for h in hs:
            if [int(r["seed"]) for r in d["per_seed"][v][h]] != seeds:
                raise SystemExit(f"REFUSED: seeds of {path.name} cell {v}/{h} differ from the plan {seeds}")
    return path, d, variants, hs


def write_exclusive(path: Path, obj) -> None:
    text = json.dumps(obj, indent=1, allow_nan=False)            # serialise first: a failure leaves no file
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        raise SystemExit(f"REFUSED: output {path} already exists")


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S20: matched-cost gain with a comparator chosen on the calibration split")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--mixture", action="store_true",
                    help="use cc_s19_mixture_matched_<tag>.json (both variants, seven h) instead of the S11 file")
    ap.add_argument("--results-dir", default=str(RESULTS), help="stored S11 / S19 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression checks only; no S20 quantity is computed, no output is written")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    if a.mixture and tag not in MIXTURE_TAGS:
        raise SystemExit(f"REFUSED: no mixture file is registered for tag {tag} (MIXTURE_TAGS {MIXTURE_TAGS})")
    out_path = od / (f"cc_s20_cal_selected_mixture_{tag}.json" if a.mixture else f"cc_s20_cal_selected_{tag}.json")
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    t0 = time.time()
    if a.mixture:
        in_path, d, variants, hs = load_mixture(tag, rd)
        cells = {(v, h): d["per_seed"][v][h] for v in variants for h in hs}
        stored_sum = {(v, h): d["per_h"][v][h]["summary"] for v in variants for h in hs}
    else:
        in_path, d = load_real(tag, rd)
        cells = {("-", "-"): d["per_seed"]}
        stored_sum = {("-", "-"): d["summary"]}
    print(f"S20 [{tag}{' mixture' if a.mixture else ''}] cells {len(cells)} | "
          f"{'CHECKS ONLY' if a.checks_only else 'full run'}", flush=True)
    mx_row, mx_sum, n_rows = 0.0, 0.0, 0
    for (v, h), rows in cells.items():
        where = f"{tag} {v}/{h}" if a.mixture else tag
        for r in rows:
            mx_row = max(mx_row, check_row(r, where))
            n_rows += 1
        mx_sum = max(mx_sum, check_summary(rows, stored_sum[(v, h)], where))
    regression = {"test_selected_g_comparator_pool_recomputed_equal_stored": {
                      "compared": "cc_s11_fine_fixed.gains on the stored records vs stored gains.<def>.g / comparator / "
                                  "comparator_cov / pool, definitions g_fine, g_cal, g_match",
                      "n_cells": len(cells), "n_seed_rows": n_rows, "max_abs_diff": mx_row, "tolerance": TOL, "pass": True},
                  "test_selected_summary_recomputed_equal_stored": {
                      "compared": "cc_s11_fine_fixed.summarise(rows) gain statistics (mean, sd, interval, n_positive, side) "
                                  "vs the stored summary of the same cell", "max_abs_diff": mx_sum, "tolerance": TOL,
                      "pass": True}}
    print(f"  PASS regression: {n_rows} seed rows, max diff {mx_row:.1e} (g, comparator_cov), summary {mx_sum:.1e}", flush=True)
    if a.checks_only:
        print(f"checks only: all regression checks pass ({time.time() - t0:.1f}s); no output written")
        return None

    per_seed, summaries = {}, {}
    n_checked = 0
    for (v, h), rows in cells.items():
        blocks = []
        for r in rows:
            blocks.append(cal_selected_row(r))                 # raises (no output) when g^cal < g
            n_checked += len(DEFS)
        per_seed[(v, h)] = [{"seed": int(r["seed"]), "ladder_certified": bool(r["ladder"]["certified"]),
                             "c_s_ladder_cal_shots": r["c_s_ladder_cal_shots"], "M_star": r["M_star"], **b_}
                            for r, b_ in zip(rows, blocks)]
        summaries[(v, h)] = summarise_cell(rows, blocks)
    regression["runtime_assertion_g_cal_ge_g"] = {
        "checked": f"g^cal >= g for every seed, definition and cell ({n_checked} values), exact comparison",
        "n_checked": n_checked, "pass": True}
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
    config = {"tag": tag, "mixture": bool(a.mixture), "plan": PLAN, "audit": AUDIT, "seeds": TAG_SEEDS[tag],
              "definitions": {
                  "pool": "stored gains.<def>.pool (S11 / S19); members' cal_accepted and test_cov from fixed9 and M_star_record",
                  "comparator_cal_selected": "pool member with the largest cal_accepted; ties -> the smallest M; empty pool -> "
                                             "comparison coverage 0",
                  "g_cal_selected": "ladder certified: ladder test_cov - comparator test_cov (empty pool: g^cal = g); ladder "
                                    "not certified: -(test_cov of the comparator with the largest cal_accepted among the "
                                    "certified budgets of the nine, ties -> smaller M), 0 if none is certified, the same for "
                                    "all three definitions",
                  "M_star_equal_to_one_of_nine": "counted once (the pool is a set of integers)",
                  "property": "g_cal_selected >= g_test_selected for every seed and cell (run stops otherwise)",
                  "same_comparator": "calibration-selected comparator M == test-selected comparator M (both None counts "
                                     "as equal)",
                  "interval": "two-sided 95% t interval over all seeds of the cell (cc_s6_early_deferral.t_interval)",
                  "interval_class": CLASS_NAME, "reading_rule": READING_RULE,
                  "caveats": ["the pool still holds several families chosen among without a correction for that choice, "
                              "which favours the fixed side",
                              "g_fine pool is set by the ladder's mean TEST shots; g_cal and g_match pools are set by the "
                              "calibration shots only"]}}
    if a.mixture:
        config["variants"] = variants
        config["h"] = [float(h) for h in hs]
    out = {"config": config,
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "command_line": [Path(sys.executable).name] + sys.argv,
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "modules": mh,
                          "plan_file_sha256": {"file": PLAN_FILE.name, "sha256": S17.sha256_file(PLAN_FILE),
                                               "expected_final": PLAN_SHA256_FINAL,
                                               "match": bool(S17.sha256_file(PLAN_FILE) == PLAN_SHA256_FINAL)},
                          "input_file_sha256": {in_path.name: S17.sha256_file(in_path)},
                          "elapsed_sec": round(time.time() - t0, 2)},
           "regression": regression}
    if a.mixture:
        out["per_cell"] = {v: {h: summaries[(v, h)] for h in hs} for v in variants}
        out["per_seed"] = {v: {h: per_seed[(v, h)] for h in hs} for v in variants}
        out["class_differs_cells"] = {name: [f"{v}/h={h}" for v in variants for h in hs
                                             if summaries[(v, h)][name]["class_differs_from_test_selected"]]
                                      for name in DEFS}
    else:
        out["summary"] = summaries[("-", "-")]
        out["per_seed"] = per_seed[("-", "-")]
    write_exclusive(out_path, out)
    if not a.mixture:
        n = out["summary"]["n_seeds"]
        for name in DEFS:
            blk = out["summary"][name]
            ci = blk["cal_selected"]["ci95_t"]
            print(f"  {name:<8} cal-selected mean {blk['cal_selected']['mean']:+.4f} CI [{ci[0]:+.4f}, {ci[1]:+.4f}] "
                  f"positive {blk['cal_selected']['n_positive']}/{n} | same comparator {blk['n_same_comparator']}/{n} | "
                  f"{blk['class_cal_selected']}")
    else:
        for name in DEFS:
            print(f"  {name:<8} cells whose class differs from the test-selected one: {out['class_differs_cells'][name]}")
    print(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
