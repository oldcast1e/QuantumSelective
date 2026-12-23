# -*- coding: utf-8 -*-
"""Markdown tables of the S35 results (re-partition and design-validity simulation) for the evidence document.

Reads results/cc_s35_resplit_<tag>.json and results/cc_s35_design_validity_<tag>.json and prints tables to stdout.
Nothing is written. Usage: python scripts/20_analysis/cc_s35_doc.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RD = ROOT / "results"
NAME = {"q12_ts": "Credit Card", "sb_ts": "Spambase", "mg_ts": "MAGIC", "q12_ts_cf": "Credit Card (new seeds)",
        "sb_ts_cf": "Spambase (new seeds)"}
BUDGETS = ["64", "128", "256", "512", "1024"]
LEVELS = ["delta/360", "delta/54", "delta/18", "0.05"]
out = sys.stdout.buffer


def w(s=""):
    out.write((s + "\n").encode("utf-8"))


def ci(d, k=4):
    return f"[{d['ci95_t'][0]:+.{k}f}, {d['ci95_t'][1]:+.{k}f}]"


def load(kind, tag):
    p = RD / f"cc_s35_{kind}_{tag}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ---------------------------------------------------------------- S35a
w("## S35a: re-partition")
for design in ("bin", "srs"):
    w(f"\n### design {design}\n")
    w("| tag | B | stored cov fs_d54 | re-draw avg cov fs_d54 | diff (avg - stored) 95% CI | gain fs_d54 - bonf, r=0, 95% CI | "
      "gain, re-draw avg | undeployed | risk>alpha (reweighted) of cases |")
    w("|---|---|---|---|---|---|---|---|---|")
    for tag in NAME:
        d = load("resplit", tag)
        if d is None:
            continue
        for B in BUDGETS:
            b = d["summary"]["designs"][design]["by_budget"][B]
            i1 = b["item1_r0"]
            i2 = b["item2_redraw_average"]["procedures"]["fs_d54"]
            g2 = b["item2_redraw_average"]["gain_minus_bonf_d360"]["fs_d54"]
            i3 = b["item3_redraw_range_and_counts"]["procedures"]["fs_d54"]
            g1 = i1["paired_minus_bonf_d360"]["fs_d54"]["raw"]
            dd = i2["difference_redraw_average_minus_stored"]
            w(f"| {NAME[tag]} | {B} | {i2['stored_split']['mean']:.4f} | {i2['seed_mean_of_redraw_average']['mean']:.4f} | "
              f"{dd['mean']:+.4f} {ci(dd)} | {g1['mean']:+.4f} {ci(g1)} | "
              f"{g2['seed_mean_of_redraw_average']['mean']:+.4f} {ci(g2['seed_mean_of_redraw_average'])} | "
              f"{i3['n_undeployed']}/{i3['n_cases']} | {i3['n_test_risk_above_alpha']} "
              f"({i3['n_test_risk_above_alpha_reweighted']}) |")
w("\n### calibration class-1 count (design bin) and Q3\n")
w("| tag | stored class-1 count | re-drawn min | max | mean | Q3 (i) | (ii) | (iii) | applies |")
w("|---|---|---|---|---|---|---|---|---|")
for tag in NAME:
    d = load("resplit", tag)
    if d is None:
        continue
    c = d["summary"]["designs"]["bin"]["item4_calibration_class1_count"]
    q = d["summary"]["q3"]
    hold = {}
    for k, v in q.items():
        if isinstance(v, dict) and "holds" in v:
            hold[k.split("_")[0]] = v["holds"]
    w(f"| {NAME[tag]} | {c['stored_split_n_cal_class1']['min']} | {c['min']} | {c['max']} | {c['mean']:.1f} | "
      f"{hold.get('i')} | {hold.get('ii')} | {hold.get('iii')} | {q.get('applies_to_reading_rule', '')} |")

# ---------------------------------------------------------------- S35b
w("\n## S35b: design validity")
for tag in ("q12_ts", "sb_ts", "mg_ts"):
    d = load("design_validity", tag)
    if d is None:
        w(f"\n### {NAME[tag]}: not available yet")
        continue
    s = d["summary"]
    w(f"\n### {NAME[tag]} (K = {s['K']}, seeds {s['n_seeds']})\n")
    w("M1, pooled boundary rejection frequency / t (reference / t; standard error / t)\n")
    w("| band | design | " + " | ".join(LEVELS) + " |")
    w("|---|---|" + "---|" * len(LEVELS))
    tv = {"delta/360": 0.1 / 360, "delta/54": 0.1 / 54, "delta/18": 0.1 / 18, "0.05": 0.05}
    for band in ("acc_ge_0.05", "acc_lt_0.05"):
        for des in ("iid", "strat_wr", "strat", "srs"):
            cells = []
            for lv in LEVELS:
                c = s["M1"][des][lv][band]
                if c["status"] != "computed":
                    cells.append("none")
                else:
                    t = tv[lv]
                    cells.append(f"{c['pooled_frequency'] / t:.3f} ({c['pooled_reference'] / t:.3f}; {c['se'] / t:.3f}), "
                                 f"n={c['n_configurations']}")
            w(f"| {band} | {des} | " + " | ".join(cells) + " |")
    w("\nM2, family-wise error frequency: mean over seeds (largest seed value; largest Clopper-Pearson lower bound)\n")
    w("| design | fs_d18 (nominal 0.1) | fs_d54 (0.0333) | bonf_d360 (0.1) | positive control: mean, seeds flagged |")
    w("|---|---|---|---|---|")
    for des in ("iid", "strat_wr", "strat", "srs"):
        m = s["M2"][des]
        cells = [f"{m[p]['mean_fwer_frequency']:.4f} ({m[p]['max_fwer_frequency']:.4f}; {m[p]['max_cp_lower_q2']:.4f})"
                 for p in ("fs_d18", "fs_d54", "bonf_d360")]
        pc = m["positive_control_uncorrected"]
        flagged = pc.get("n_seeds_flagged", pc.get("n_flagged", "?"))
        w(f"| {des} | " + " | ".join(cells) + f" | {pc['mean_fwer_frequency']:.4f}, {flagged} |")
    w("\nM3, cost test: pooled boundary rejection frequency / t\n")
    lv3 = list(s["M3"]["iid"].keys())
    w("| design | " + " | ".join(lv3) + " |")
    w("|---|" + "---|" * len(lv3))
    for des in ("iid", "strat_wr", "strat", "srs"):
        cells = []
        for lv in lv3:
            c = s["M3"][des][lv]
            cells.append("none" if c["status"] != "computed" else
                         f"{c['pooled_frequency'] / c['pooled_reference']:.3f} (n={c['n_configurations']})")
        w(f"| {des} | " + " | ".join(cells) + " |")
    r = s["readings"]
    w("\nreadings: " + ", ".join(f"{k} holds={v.get('holds')}" for k, v in r.items() if isinstance(v, dict)))
    na = s.get("M1_normal_approximation_strat_wr")
    if na:
        w("normal approximation for strat_wr (keys): " + json.dumps(na)[:500])
