# -*- coding: utf-8 -*-
"""Gain-summary table of the main text (plan v14, section 4.1): one row per comparison, one column per task.

Stored results only; every number is rounded once from the stored value. Rows:
  1  certified coverage, fixed-sequence testing at delta/3 against Bonferroni at delta, B = 256
       results/cc_s8_fs_levels_<tag>.json summary.paired_vs_bonf_d360.fs_d54["256"]
  2  shots for equal coverage at the threshold deployed for the ladder: expected ladder shots against the
     smallest fixed budget that reaches the ladder's exact coverage
       results/cc_s18_equal_coverage_shots_<tag>.json summary.B.mean, summary.M_eq.mean
  3  mean shots of the betting confidence sequence (family Q4b, after Voracek 2024) relative to the five-stage
     ladder on the same shot record (comparison grid)
       results/cc_s23_sequential_baselines_<tag>.json summary.paired_vs_Q0p.Q4b.relative_shot_change_both_certified
  4  mean shots of the constant-level early-deferral variant relative to the ladder (fresh seeds for the two
     development tasks; the task's own seeds for a third dataset)
       results/cc_s6_early_deferral_<tag>.json summary.q1.r  (or results/cc_s24_verdict_<tag>.json)
  5  certified coverage of the trainable-scale classifier against its control, own targets, B = 256,
     fixed-sequence testing at the nominal level (value (i))
       results/cc_s13_common_target_<ctl>_vs_<tag>.json summary.paired_main_minus_first.own.fs_d18["256"]
  6  share of early-stopped decisions that differ from the infinite-shot decision: CP ladder against AS-VQC
       results/cc_a4_baselines_<tag>.json summary[...].disagree_early.mean
  7  certified coverage at matched cost, ladder against the fixed budget selected on the calibration split
       results/cc_s20_cal_selected_<tag>.json summary.g_match.cal_selected

A dagger marks a difference whose 95% t interval contains zero; the script asserts that every unmarked
difference has an interval that excludes zero.

Usage:
  python scripts/40_submission/tnnls_tab_gain_summary.py [--third mg_ts --third-ctl mg_ctl --third-name MAGIC]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
ASSET_DIR = Path(os.environ.get(
    "AIMLAB_TNNLS_ASSET_DIR",
    str(ROOT.parents[1] / "publications" / "TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_" / "work_assets_ts" / "tables")))

TASKS = [  # (column name, main tag, tag for the early-deferral row, control tag)
    ("Credit card", "q12_ts", "q12_ts_cf", "q12_ctl"),
    ("Spambase", "sb_ts", "sb_ts_cf", "sb_ctl"),
]


def load(name: str):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ci(d: dict):
    if "ci95_t" in d:
        return float(d["ci95_t"][0]), float(d["ci95_t"][1])
    return float(d["ci_low"]), float(d["ci_high"])


def excl0(lo: float, hi: float) -> bool:
    return lo > 0 or hi < 0


def collect(tag: str, tag_def: str, ctl: str | None) -> dict:
    out = {}
    s8 = load(f"cc_s8_fs_levels_{tag}.json")
    g = s8["summary"]["paired_vs_bonf_d360"]["fs_d54"]["256"]
    out["r1"] = dict(mean=g["mean"], ci=ci(g), n=g["n"])
    s18 = load(f"cc_s18_equal_coverage_shots_{tag}.json")["summary"]
    out["r2"] = dict(B=s18["B"]["mean"], Meq=s18["M_eq"]["mean"], r=s18["r"]["mean"], ci=ci(s18["r"]))
    s23 = load(f"cc_s23_sequential_baselines_{tag}.json")
    if s23 is not None:
        p = s23["summary"]["paired_vs_Q0p"]["Q4b"]
        out["r3"] = dict(mean=p["relative_shot_change_both_certified"]["mean"],
                         ci=ci(p["relative_shot_change_both_certified"]),
                         cov=p["coverage_difference_all_seeds"]["mean"], cov_ci=ci(p["coverage_difference_all_seeds"]))
    s6 = load(f"cc_s6_early_deferral_{tag_def}.json")
    if s6 is not None:
        q = s6["summary"]["q1"]
        out["r4"] = dict(mean=q["r"]["mean"], ci=ci(q["r"]), d=q["c"]["mean"], d_ci=ci(q["c"]), n=s6["summary"]["n_seeds"])
    if ctl:
        s13 = load(f"cc_s13_common_target_{ctl}_vs_{tag}.json")
        if s13 is not None:
            v = s13["summary"]["paired_main_minus_first"]["own"]["fs_d18"]["256"]["i_all_seeds_zero_if_undeployed"]
            out["r5"] = dict(mean=v["mean"], ci=ci(v))
    a4 = load(f"cc_a4_baselines_{tag}.json")
    if a4 is not None:
        sm = a4["summary"]
        out["r6"] = dict(cp=sm["CP-ladder-res (dshot=0.05, stages=AS-VQC)"]["disagree_early"]["mean"],
                         asvqc=sm["AS-VQC-95 (tau=0.5)"]["disagree_early"]["mean"])
    s20 = load(f"cc_s20_cal_selected_{tag}.json")
    if s20 is not None:
        c = s20["summary"]["g_match"]["cal_selected"]
        out["r7"] = dict(mean=c["mean"], ci=ci(c))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--third", default=None, help="tag of a third task, e.g. mg_ts")
    ap.add_argument("--third-ctl", default=None)
    ap.add_argument("--third-name", default="MAGIC")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    tasks = list(TASKS)
    if a.third:
        tasks.append((a.third_name, a.third, a.third, a.third_ctl))
    vals = [collect(t[1], t[2], t[3]) for t in tasks]
    dag = r"$^{\dagger}$"

    def diff(v, key, fmt, scale=1.0, sub="mean", cik="ci"):
        if key not in v:
            return "--"
        lo, hi = v[key][cik]
        s = fmt.format(v[key][sub] * scale)
        return s + ("" if excl0(lo, hi) else dag)

    rows = []
    rows.append(("Certified coverage, fixed-sequence testing vs.\\ Bonferroni",
                 [diff(v, "r1", "${:+.3f}$") for v in vals]))
    rows.append(("Shots at equal coverage, ladder vs.\\ fixed read$^{a}$",
                 [f"{v['r2']['B']:.0f} / {v['r2']['Meq']:.0f}" for v in vals]))
    rows.append(("Shots, betting confidence sequence vs.\\ ladder$^{b}$",
                 [diff(v, "r3", "${:+.1f}\\%$", 100.0) for v in vals]))
    rows.append(("Shots, early deferral vs.\\ ladder$^{c}$",
                 [("--" if "r4" not in v else "${:+.1f}\\%$".format(-100.0 * v["r4"]["mean"])
                   + ("" if excl0(*v["r4"]["ci"]) else dag)) for v in vals]))
    rows.append(("Disagreement with the infinite-shot decision, CP ladder vs.\\ AS-VQC$^{d}$",
                 [("--" if "r6" not in v else f"{v['r6']['cp']:.4f} / {v['r6']['asvqc']:.4f}") for v in vals]))
    rows.append(("Certified coverage, trainable scale vs.\\ control$^{e}$",
                 [diff(v, "r5", "${:+.3f}$") for v in vals]))
    # w1.1: three groups of rows, separated by a rule and named in the caption: the certification procedure (row 0),
    # the measurement policies under the conditions of the notes (rows 1 to 4), the classifier design (row 5)
    GROUP_STARTS = (1, 5)

    # checks on the two development tasks: the numbers quoted in the text
    q, s = vals[0], vals[1]
    assert f"{q['r1']['mean']:.3f}" == "0.012" and f"{s['r1']['mean']:.3f}" == "0.027"
    assert (f"{q['r2']['B']:.0f}", f"{q['r2']['Meq']:.0f}", f"{s['r2']['B']:.0f}", f"{s['r2']['Meq']:.0f}") == ("265", "697", "247", "668")
    assert excl0(*q["r1"]["ci"]) and excl0(*s["r1"]["ci"])
    assert q["r2"]["ci"][1] < 0.5 and s["r2"]["ci"][1] < 0.5
    for v in vals:
        if "r3" in v:
            assert v["r3"]["cov_ci"][0] > -0.005, "coverage difference of Q4b"
    assert f"{100 * q['r4']['mean']:.1f}" == "15.5" and f"{100 * s['r4']['mean']:.1f}" == "16.9"

    any_dagger = any(dag in c for _, cells in rows for c in cells)
    NOTE_TAIL = (r"$^{\dagger}$The $95\%$ interval contains zero; all other intervals exclude zero." if any_dagger
                 else r"The $95\%$ intervals of all differences in the table exclude zero.")
    n = len(tasks)
    w = "0.45" if n == 2 else "0.33"
    cols = " ".join(["c"] * n)
    lines = [
        "% Auto-generated by scripts/40_submission/tnnls_tab_gain_summary.py; edit the script, not this file.",
        "% sources: see the docstring of the script (S8, S18, S23, S6, S13, A4, S20 result files).",
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Measured gains of the certified measurement policies against their comparators (means over seeds; "
        r"B = 256 where a budget applies). Top: the certification procedure on the joint grid. Middle: measurement "
        r"policies under the conditions of the notes. Bottom: classifier design.}",
        r"\label{tab:gains}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{" + w + r"\linewidth} " + cols + r"@{}}",
        r"\toprule",
        "Gain and comparator & " + " & ".join(t[0] for t in tasks) + r" \\",
        r"\midrule",
    ]
    for i, (lab, cells) in enumerate(rows):
        if i in GROUP_STARTS:
            lines.append(r"\midrule")
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}",
        r"\begin{minipage}{\linewidth}\raggedright\footnotesize",
        r"$^{a}$At the threshold deployed for the ladder, before each policy is certified at its own threshold. "
        r"$^{b}$Comparison grid, main seeds; confidence sequence after~\cite{voracek2024smoothing}. "
        + (r"$^{c}$Comparison grid; fresh seeds on the first two tasks. " if a.third else r"$^{c}$Comparison grid, fresh seeds. ")
        + r"$^{d}$Early-stopped decisions on identical streams. "
        r"$^{e}$Own targets, nominal level. "
        + NOTE_TAIL,
        r"\end{minipage}",
        r"\end{table}",
        "",
    ]
    out = Path(a.out) if a.out else ASSET_DIR / "tab_gain_summary.tex"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("wrote", out)
    for t, v in zip(tasks, vals):
        print(t[0])
        for k in sorted(v):
            print("   ", k, {a_: (round(b_, 5) if isinstance(b_, float) else tuple(round(x, 5) for x in b_) if isinstance(b_, tuple) else b_)
                             for a_, b_ in v[k].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
