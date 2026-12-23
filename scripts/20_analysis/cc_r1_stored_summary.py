# -*- coding: utf-8 -*-
"""R1 of plan v11 (docs/03_protocols/06_audit_response_plan_v11.md, section 3.7): report of stored results.

No new computation. Two summaries are read from results that already exist:

  (a) the fixed-sequence procedure whose per-chain order is derived from the development split
      (``dev_order`` in results/cc_a1_fixed_sequence_<tag>.json), next to the primary procedure
      (thresholds in decreasing order) and Bonferroni, per budget;
  (b) the ladder whose per-stage Clopper-Pearson intervals are replaced by a time-uniform confidence
      sequence (results/cc_a5_theory_checks_ts.json, block ``cs``), next to the CP ladder, on the
      ladder-only grid (L = 60, Bonferroni).

Usage
  python scripts/20_analysis/cc_r1_stored_summary.py
Writes results/cc_r1_stored_summary.json and refuses to overwrite it. CPU only, read only.
"""
from __future__ import annotations

import hashlib
import io
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = RESULTS / "cc_r1_stored_summary.json"
TAGS = ["q12_ts", "sb_ts", "q12_ts_cf", "sb_ts_cf"]
BUDGETS = ["64", "128", "256", "512", "1024"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def t_interval(x: list[float]) -> dict:
    x = np.asarray(x, float)
    n = int(x.size)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    m = float(x.mean())
    if n < 3 or float(x.std(ddof=1)) == 0.0:
        return {"n": n, "mean": m, "lo": None, "hi": None}
    h = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n))
    return {"n": n, "mean": m, "lo": m - h, "hi": m + h}


def dev_order_block(tag: str, used: dict) -> dict:
    p = RESULTS / f"cc_a1_fixed_sequence_{tag}.json"
    used[p.name] = sha(p)
    a1 = json.load(io.open(p, encoding="utf-8"))
    ps = a1["per_seed"]
    out = {"n_seeds": len(ps), "certified_seeds": {}, "by_budget": {}}
    for proc in ("primary", "bonferroni", "dev_order"):
        out["certified_seeds"][proc] = sum(1 for s in ps if s["procedures"][proc]["n_certified"] > 0)
    for B in BUDGETS:
        row = {}
        dep = {}
        for proc in ("primary", "bonferroni", "dev_order"):
            d = {s["seed"]: s["procedures"][proc]["by_budget"].get(B) for s in ps}
            d = {k: v for k, v in d.items() if v is not None and v.get("test_cov") is not None}
            dep[proc] = d
            alpha = {s["seed"]: s["alpha"] for s in ps}
            row[proc] = {
                "deployed_seeds": len(d),
                "mean_test_cov": float(np.mean([v["test_cov"] for v in d.values()])) if d else None,
                "mean_test_risk": float(np.mean([v["test_risk"] for v in d.values()])) if d else None,
                "seeds_above_target": sorted(k for k, v in d.items() if v["test_risk"] > alpha[k]),
            }
        for a, b in (("dev_order", "primary"), ("dev_order", "bonferroni"), ("primary", "bonferroni")):
            common = sorted(set(dep[a]) & set(dep[b]))
            diffs = [dep[a][s]["test_cov"] - dep[b][s]["test_cov"] for s in common]
            r = t_interval(diffs)
            r["positive"] = int(sum(1 for x in diffs if x > 1e-12))
            r["negative"] = int(sum(1 for x in diffs if x < -1e-12))
            row[f"paired_{a}_minus_{b}"] = r
        out["by_budget"][B] = row
    return out


def cs_block(used: dict) -> dict:
    p = RESULTS / "cc_a5_theory_checks_ts.json"
    used[p.name] = sha(p)
    cs = json.load(io.open(p, encoding="utf-8"))["cs"]
    out = {"source": cs["source"], "settings": {k: cs["settings"][k] for k in ("alpha", "tstar_main", "tstar_all", "ltt", "adoption_rule")},
           "adoption": cs["adoption"], "validity_all_pass": cs["validity_all_pass"], "ladder_summary": {}}
    for tag, blk in cs["ladder"].items():
        out["ladder_summary"][tag] = blk["summary"]
    return out


def main() -> None:
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    used: dict = {}
    res = {
        "script": "scripts/20_analysis/cc_r1_stored_summary.py",
        "plan": "docs/03_protocols/06_audit_response_plan_v11.md, section 3.7 (R1): stored results, no new computation",
        "dev_order": {tag: dev_order_block(tag, used) for tag in TAGS},
        "confidence_sequence_ladder": cs_block(used),
        "provenance": {"python": platform.python_version(), "numpy": np.__version__,
                       "created": time.strftime("%Y-%m-%d %H:%M:%S"), "script_sha256": sha(Path(__file__).resolve()),
                       "sources_sha256": used},
    }
    io.open(OUT, "w", encoding="utf-8").write(json.dumps(res, indent=1, ensure_ascii=False))
    print("written", OUT)
    for tag in TAGS:
        b = res["dev_order"][tag]
        print(tag, "certified seeds", b["certified_seeds"])
        for B in BUDGETS:
            r = b["by_budget"][B]
            d = r["paired_dev_order_minus_primary"]
            lo = "na" if d["lo"] is None else f"{d['lo']:+.4f}"
            hi = "na" if d["hi"] is None else f"{d['hi']:+.4f}"
            print(f"  B={B:<4} dep primary {r['primary']['deployed_seeds']} dev {r['dev_order']['deployed_seeds']}"
                  f" | dev-primary {d['mean']:+.4f} [{lo}, {hi}] n={d['n']} (+{d['positive']}/-{d['negative']})"
                  f" | above target dev {len(r['dev_order']['seeds_above_target'])} primary {len(r['primary']['seeds_above_target'])}")
    c = res["confidence_sequence_ladder"]
    for tag, crit in c["adoption"]["criteria"].items():
        print(tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in crit.items()})
    for tag, summ in c["ladder_summary"].items():
        for name, s in summ.items():
            print(" ", tag, name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if not isinstance(v, (list, dict))})


if __name__ == "__main__":
    main()
