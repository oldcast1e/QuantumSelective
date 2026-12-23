# -*- coding: utf-8 -*-
"""S3 summary - pre-registered results C1, C2, C3 from the A1 result files of one or more tags.

Plan: docs/03_protocols/06_audit_response_plan_v08.md, section 3.3 (S3), with the plan-audit
additions. Input: results/cc_a1_fixed_sequence_<tag>.json for every tag in --tags (the A1 script
`cc_a1_fixed_sequence.py --mode main --tag <tag>` writes it; its `primary` procedure is the chainwise
fixed-sequence test). No model is trained and no random number is drawn here.

Per tag:
  C1  certified seeds under fixed-sequence testing and under Bonferroni, and whether
      fixed-sequence >= Bonferroni.
  C2  for every budget B in the grid: over the seeds deployed under BOTH procedures at that budget,
      d_s = procedures.primary.by_budget[B].test_cov - procedures.bonferroni.by_budget[B].test_cov;
      mean of d_s and the two-sided 95% t interval (n-1 degrees of freedom). If n < 3 or the sample
      standard deviation is 0, C2 is "not satisfied" at that budget. Only B = 256 enters the rule
      (the rule value is "the lower end of the interval is above 0").
  C3  deployments whose TEST selective risk exceeds that seed's alpha, per procedure and budget
      (descriptive). Cross-check with A1's own `held` flag is reported (a seed that accepts nothing
      on the test split has no risk and is not counted as a violation).

The script refuses to overwrite --out. The summary file of the confirmation tags is produced by the
coordinator with --out results/cc_s3_confirm_summary_<label>.json; run the check on the existing
tags with --out in a temporary folder.

Usage:
  python scripts/20_analysis/cc_s3_confirm_summary.py --tags q12 sb --out <path>.json
CPU only; numpy / scipy only.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import t as _t

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

RULE_BUDGET = 256
CI_LEVEL = 0.95
PROCS = ("primary", "bonferroni")          # A1 names; `primary` = chainwise fixed-sequence testing


def _refuse_existing(path: Path):
    if path.exists():
        raise SystemExit(f"REFUSED: output {path} already exists (results are never overwritten)")


def c2_for_budget(deltas):
    """Mean and two-sided 95% t interval of paired differences; 'not satisfied' if n < 3 or sd = 0."""
    d = np.asarray(deltas, dtype=float)
    n = int(d.size)
    out = {"n": n, "mean": float(d.mean()) if n else None, "sd": None, "ci_low": None, "ci_high": None,
           "t_crit": None, "status": None, "ci_lower_above_0": False}
    if n >= 2:
        out["sd"] = float(d.std(ddof=1))
    if n < 3:
        out["status"] = "not satisfied (n < 3)"
        return out
    if out["sd"] == 0.0:
        out["status"] = "not satisfied (standard deviation 0)"
        return out
    tc = float(_t.ppf(0.5 + CI_LEVEL / 2.0, n - 1))
    half = tc * out["sd"] / math.sqrt(n)
    out.update({"t_crit": tc, "ci_low": out["mean"] - half, "ci_high": out["mean"] + half,
                "status": "computed"})
    out["ci_lower_above_0"] = bool(out["ci_low"] > 0.0)
    return out


def summarise_tag(tag: str, a1: dict) -> dict:
    per_seed = a1["per_seed"]
    budgets = [int(b) for b in a1["config"]["budgets"]]
    n_seeds = len(per_seed)

    cert = {}
    for p in PROCS:
        cert[p] = int(sum(r["procedures"][p]["n_certified"] > 0 for r in per_seed))
        stored = a1["summary"][p]["certified_seeds"]
        if cert[p] != stored:                      # internal consistency of the input file
            raise SystemExit(f"[{tag}] certified seeds of {p}: recomputed {cert[p]} != stored summary {stored}")
    not_cert = {p: [int(r["seed"]) for r in per_seed if r["procedures"][p]["n_certified"] == 0] for p in PROCS}
    c1 = {"n_seeds": n_seeds,
          "certified_seeds_fixed_sequence": cert["primary"], "certified_seeds_bonferroni": cert["bonferroni"],
          "uncertified_seeds_fixed_sequence": not_cert["primary"],
          "uncertified_seeds_bonferroni": not_cert["bonferroni"],
          "fixed_sequence_at_least_bonferroni": bool(cert["primary"] >= cert["bonferroni"])}

    c2, c3 = {}, {}
    for B in budgets:
        deltas, seeds = [], []
        dep = {p: 0 for p in PROCS}
        viol = {p: [] for p in PROCS}
        held_false = {p: 0 for p in PROCS}
        for r in per_seed:
            sel = {p: r["procedures"][p]["by_budget"].get(str(B)) for p in PROCS}
            for p in PROCS:
                x = sel[p]
                if x is None:
                    continue
                dep[p] += 1
                held_false[p] += int(not x["held"])
                if x["test_risk"] is not None and x["test_risk"] > r["alpha"]:
                    viol[p].append(int(r["seed"]))
            if sel["primary"] is not None and sel["bonferroni"] is not None:
                deltas.append(sel["primary"]["test_cov"] - sel["bonferroni"]["test_cov"])
                seeds.append(int(r["seed"]))
        c2[str(B)] = c2_for_budget(deltas)
        c2[str(B)]["seeds"] = seeds
        c3[str(B)] = {p: {"deployed": dep[p], "test_risk_above_alpha": len(viol[p]),
                          "seeds_above_alpha": viol[p], "a1_held_false": held_false[p]} for p in PROCS}
    rule = c2.get(str(RULE_BUDGET))
    c2_ok = bool(rule is not None and rule["status"] == "computed" and rule["ci_lower_above_0"])
    return {"tag": tag, "source": f"results/cc_a1_fixed_sequence_{tag}.json", "n_seeds": n_seeds,
            "c1": c1, "c2_by_budget": c2, "c3_by_budget": c3,
            "rule": {"budget": RULE_BUDGET,
                     "c1_holds": c1["fixed_sequence_at_least_bonferroni"],
                     "c2_lower_end_above_0": c2_ok,
                     "c2_value": None if rule is None else {k: rule[k] for k in ("n", "mean", "ci_low", "ci_high")},
                     "rule_holds": bool(c1["fixed_sequence_at_least_bonferroni"] and c2_ok)}}


def main():
    ap = argparse.ArgumentParser(description="S3 summary: C1, C2, C3 from the A1 result files")
    ap.add_argument("--tags", nargs="+", required=True, help="tags whose cc_a1_fixed_sequence_<tag>.json are read")
    ap.add_argument("--out", required=True, help="output JSON path (refused if it exists)")
    ap.add_argument("--results-dir", default=str(RESULTS))
    a = ap.parse_args()

    out_path = Path(a.out)
    _refuse_existing(out_path)
    tags = {}
    for tag in a.tags:
        f = Path(a.results_dir) / f"cc_a1_fixed_sequence_{tag}.json"
        if not f.exists():
            raise SystemExit(f"missing A1 result for tag {tag}: {f}")
        tags[tag] = summarise_tag(tag, json.loads(f.read_text(encoding="utf-8")))

    for tag, s in tags.items():
        c1, r = s["c1"], s["c2_by_budget"].get(str(RULE_BUDGET))
        print(f"[{tag}] seeds {s['n_seeds']}  C1: fixed-sequence {c1['certified_seeds_fixed_sequence']}"
              f" / Bonferroni {c1['certified_seeds_bonferroni']} -> fixed-sequence >= Bonferroni: "
              f"{c1['fixed_sequence_at_least_bonferroni']}")
        for B, c in s["c2_by_budget"].items():
            if c["status"] == "computed":
                print(f"   C2 B={B:>4}: n={c['n']:>2}  mean {c['mean']:+.4f}  95% t interval "
                      f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]  lower end above 0: {c['ci_lower_above_0']}"
                      + ("   <-- rule budget" if int(B) == RULE_BUDGET else ""))
            else:
                print(f"   C2 B={B:>4}: n={c['n']:>2}  {c['status']}")
        for B, c in s["c3_by_budget"].items():
            print(f"   C3 B={B:>4}: test risk above alpha  fixed-sequence {c['primary']['test_risk_above_alpha']}/"
                  f"{c['primary']['deployed']}  Bonferroni {c['bonferroni']['test_risk_above_alpha']}/"
                  f"{c['bonferroni']['deployed']}   (A1 held=False: {c['primary']['a1_held_false']}, "
                  f"{c['bonferroni']['a1_held_false']})")
        print(f"   rule at B={RULE_BUDGET}: C1 {s['rule']['c1_holds']}, C2 lower end above 0 "
              f"{s['rule']['c2_lower_end_above_0']} -> {s['rule']['rule_holds']}")

    out = {"config": {"tags": a.tags, "rule_budget": RULE_BUDGET, "ci": "two-sided 95% t interval, n-1 degrees of freedom",
                      "c2_condition": "n < 3 or sd = 0 -> not satisfied",
                      "primary_is": "chainwise fixed-sequence testing (A1 'primary')",
                      "plan": "docs/03_protocols/06_audit_response_plan_v08.md section 3.3",
                      "note": "rule_holds is per listed tag; the S3 decision pairs one tag per dataset and is taken "
                              "once, after all confirmation seeds have finished (plan section 1)"},
           "provenance": {"script": "scripts/20_analysis/cc_s3_confirm_summary.py",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
           "tags": tags,
           "rule_holds_for_every_listed_tag": bool(all(s["rule"]["rule_holds"] for s in tags.values()))}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    sys.exit(main())
