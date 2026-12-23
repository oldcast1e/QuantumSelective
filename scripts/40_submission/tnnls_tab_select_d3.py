# -*- coding: utf-8 -*-
"""Table II of the main text at the selection-covering level (plan v14, section 4.1; review comment 1).

Certified deployment on the joint grid under fixed-sequence testing run at delta/3 (delta/54 per chain,
`fs_d54` of results/cc_s8_fs_levels_<tag>.json): mean test coverage, test selective risk, mean target, seeds
above target, mean test shots, same-seed coverage gain over Bonferroni at delta (`bonf_d360`), and, as a
secondary column, the gain of the nominal-level run (`fs_d18`). Every number is read from the stored result
files and rounded once.

Checks (the script stops if one fails):
  * the nominal-level gain column equals the "Gain" column of the existing compact table
    (work_assets_ts/tables/tab_select_compact.tex) for every task and budget;
  * every seed is certified and deployed at every budget under fs_d54, fs_d18 and bonf_d360;
  * the B = 256 gains at delta/3 round to the values quoted in the main text (0.012 and 0.027).

Usage:
  python scripts/40_submission/tnnls_tab_select_d3.py [--out <tex file>] [--tags q12_ts sb_ts] [--names ...]
  python scripts/40_submission/tnnls_tab_select_d3.py --tags q12_ts sb_ts mg_ts --main-budgets 64 256 1024
    (w1.5: main-text variant tab_select_d3_main.tex with three budgets and a short caption; the table with
     all five budgets, tab_select_d3.tex, is input by the supplementary material)
The output folder defaults to env AIMLAB_TNNLS_ASSET_DIR (default: the manuscript's work_assets_ts/tables).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
ASSET_DIR = Path(os.environ.get(
    "AIMLAB_TNNLS_ASSET_DIR",
    str(ROOT.parents[1] / "publications" / "TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_" / "work_assets_ts" / "tables")))
BUDGETS = ["64", "128", "256", "512", "1024"]
NAMES = {"q12_ts": "Credit card", "sb_ts": "Spambase", "mg_ts": "MAGIC", "ht_ts": "HTRU2"}
QUOTED_256 = {"q12_ts": "0.012", "sb_ts": "0.027"}


def load(tag: str) -> dict:
    return json.loads((RESULTS / f"cc_s8_fs_levels_{tag}.json").read_text(encoding="utf-8"))


def rows_for(tag: str) -> list[dict]:
    d = load(tag)
    s = d["summary"]
    n = s["n_seeds"]
    alphas = [r["alpha"] for r in d["per_seed"]]
    abar = sum(alphas) / len(alphas)
    out = []
    for B in BUDGETS:
        for proc in ("fs_d54", "fs_d18", "bonf_d360"):
            p = s["procedures"][proc]
            assert p["certified_seeds"] == n, (tag, proc, "certified", p["certified_seeds"])
            assert p["by_budget"][B]["deployed_seeds"] == n, (tag, proc, B, "deployed")
        b = s["procedures"]["fs_d54"]["by_budget"][B]
        g3 = s["paired_vs_bonf_d360"]["fs_d54"][B]
        g1 = s["paired_vs_bonf_d360"]["fs_d18"][B]
        assert g3["n"] == n and g1["n"] == n
        out.append({"B": B, "cov": b["mean_test_cov"], "risk": b["mean_test_risk"], "abar": abar,
                    "above": b["test_risk_above_alpha"], "shots": b["mean_test_cost"],
                    "gain3": g3["mean"], "gain3_lo": g3["ci_low"], "gain3_hi": g3["ci_high"], "gain1": g1["mean"]})
    return out


def old_gains(tag_name: str) -> dict:
    """'Gain' column of the existing nominal-level compact table, per budget, for one task block."""
    txt = (ASSET_DIR / "tab_select_compact.tex").read_text(encoding="utf-8")
    blk = txt.split(r"\textit{" + tag_name + "}")[1]
    blk = blk.split(r"\multicolumn{7}{l}")[0]
    out = {}
    for m in re.finditer(r"^(\d+) & [\d.]+ & [\d.]+ & [\d.]+ & \d+ & [\d.]+ & \$([+-][\d.]+)\$", blk, flags=re.M):
        out[m.group(1)] = m.group(2)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["q12_ts", "sb_ts"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--main-budgets", nargs="+", default=None,
                    help="write the main-text variant (tab_select_d3_main.tex): these budgets only and a short "
                         "caption; every check still runs on all five budgets")
    a = ap.parse_args(argv)
    main_variant = a.main_budgets is not None
    if main_variant:
        assert all(b in BUDGETS for b in a.main_budgets) and "256" in a.main_budgets, a.main_budgets
    shown = a.main_budgets if main_variant else BUDGETS
    default_name = "tab_select_d3_main.tex" if main_variant else "tab_select_d3.tex"
    out = Path(a.out) if a.out else ASSET_DIR / default_name
    if main_variant:
        # Main-text variant (w1.5): the 9-page limit leaves room for three budgets; the table with all five
        # budgets (tab_select_d3.tex, label tab:select in the supplement) is in the supplementary material.
        caption = (
            r"\caption{Certified deployment on the joint grid under fixed-sequence testing at $\delta/3$: mean test "
            r"coverage, test selective risk, target $\bar\alpha$, and test shots over the $20$ main seeds, and the "
            r"number of seeds above their target (``${>}\alpha$''). "
            r"``Gain'', ``Nom.'': same-seed coverage gain over Bonferroni at $\delta$ of fixed-sequence testing "
            r"at $\delta/3$ and at the nominal level $\delta$. All five budgets $B$: supplementary material.}")
    else:
        caption = (
            r"\caption{Certified deployment on the joint grid ($L{=}360$) under fixed-sequence testing at one third of the "
            r"error level ($\delta/3$, which covers the choice among the three procedures considered): mean test coverage, "
            r"test selective risk, target $\bar\alpha$, and test shots over the $20$ seeds, all of which deploy at every "
            r"budget; ``${>}\alpha$'' counts seeds whose test risk exceeds their target. ``Gain'' is the mean same-seed "
            r"coverage gain over Bonferroni at level $\delta$, and ``Nom.'' the same gain when fixed-sequence testing is run "
            r"at the nominal level $\delta$. $B$ bounds the mean shots per instance on the calibration split and is not a "
            r"cap per input.}")
    lines = [
        "% Auto-generated by scripts/40_submission/tnnls_tab_select_d3.py; edit the script, not this file.",
        "% sources: results/cc_s8_fs_levels_<tag>.json summary.procedures.fs_d54.by_budget, "
        "summary.paired_vs_bonf_d360.{fs_d54,fs_d18}, per_seed[].alpha",
        r"\begin{table}[!t]",
        r"\centering",
        caption,
        r"\label{tab:select}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{r c c c c c c c}",
        r"\toprule",
        r"$B$ & Cov. & Risk & $\bar\alpha$ & ${>}\alpha$ & Shots & Gain & Nom. \\",
    ]
    report = {}
    for tag in a.tags:
        rows = rows_for(tag)
        name = NAMES[tag]
        if name in ("Credit card", "Spambase"):
            og = old_gains(name)
            for r in rows:
                new = f"{r['gain1']:+.3f}"
                assert og[r["B"]] == new, (tag, r["B"], og[r["B"]], new)
        if tag in QUOTED_256:
            r256 = [r for r in rows if r["B"] == "256"][0]
            assert f"{r256['gain3']:.3f}" == QUOTED_256[tag], (tag, r256["gain3"])
        # main-text variant: the task name sits directly above its rows, as in the baseline table of the main text
        lines += [r"\midrule", r"\multicolumn{8}{l}{\textit{" + name + r"}} \\"] + ([] if main_variant else [r"\midrule"])
        for r in rows:
            if r["B"] not in shown:
                continue
            lines.append(f"{r['B']} & {r['cov']:.3f} & {r['risk']:.3f} & {r['abar']:.3f} & {r['above']} & "
                         f"{r['shots']:.1f} & ${r['gain3']:+.3f}$ & ${r['gain1']:+.3f}$ \\\\")
        report[tag] = {"gain3_range": (min(r["gain3"] for r in rows), max(r["gain3"] for r in rows)),
                       "gain1_range": (min(r["gain1"] for r in rows), max(r["gain1"] for r in rows)),
                       "above_total": sum(r["above"] for r in rows),
                       "rows": rows}
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("wrote", out)
    for tag, rep in report.items():
        print(tag, "| delta/3 gain range %.4f .. %.4f" % rep["gain3_range"], "| nominal gain range %.4f .. %.4f" % rep["gain1_range"],
              "| seed-budget pairs above target:", rep["above_total"])
        for r in rep["rows"]:
            print("   B=%s cov %.4f risk %.4f abar %.4f above %d shots %.1f gain3 %+.4f [%+.4f, %+.4f] nominal %+.4f" % (
                r["B"], r["cov"], r["risk"], r["abar"], r["above"], r["shots"], r["gain3"], r["gain3_lo"], r["gain3_hi"], r["gain1"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
