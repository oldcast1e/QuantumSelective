# -*- coding: utf-8 -*-
"""Main-text result figure (plan v12, section 3): stored results only, no new computation.

Four panels in one double-column figure:
  (a), (b)  same-seed gain in certified test coverage of fixed-sequence testing over Bonferroni at level delta,
            against the budget B, on the joint grid, credit card and Spambase: fixed-sequence testing at the
            nominal level (delta/18 per chain) and at one third of the level (delta/54 per chain, the run that
            covers a choice among the three recorded procedures). Filled markers with lines are the main seeds,
            open markers the fresh seeds. Values and 95% t intervals of the paired differences are read from
            summary.paired_vs_bonf_d360 of results/cc_s8_fs_levels_<tag>.json (S8 of plan v11).
  (c), (d)  certified test coverage against mean test shots for the policy families certified separately on
            the comparison grid, fresh seeds (the seed set plan v11, section 1, fixed for the main-text figure):
            fixed budgets (S11; line with a band of 95% t intervals over seeds), the CP ladder of the paper,
            the constant-level early-deferral variant (stored S6 result), the validation-quantile ladder and
            the CP ladder on the same four stages (S10). Ladder markers carry the 95% t interval of their mean
            shots; they share the seeds, and their same-seed coverage differences are in the text.

Every plotted mean is checked against the summary stored in the result file (collect() of
tnnls_fig_r2_coverage_cost.py for panels c and d).

Usage: python scripts/30_figures/tnnls_fig2_main.py [--out FILE.pdf]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MultipleLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tnnls_fig_r2_coverage_cost as cc  # noqa: E402  (collect() for the family panels, same checks)

ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
DEFAULT_OUT = (ROOT.parents[1] / "publications" / "TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_"
               / "Figure" / "fig2_results.pdf")
BUDGETS = [64, 128, 256, 512, 1024]
GAINS = [("fs_d18", "Level $\\delta$"), ("fs_d54", "Level $\\delta/3$")]
BLUE, LIGHT, GRAY, GREEN, PURPLE = "#1f4e9c", "#6a9bd8", "#6b6b6b", "#1b7837", "#7b3294"
GSTYLE = {"fs_d18": dict(color=BLUE, ls="-", marker="o"), "fs_d54": dict(color=LIGHT, ls="--", marker="s")}
SHOWN_FIXED = [64, 96, 128, 192, 256, 384, 512, 768, 1024]  # all nine fixed budgets of S11 (audit 18, R1)
assert SHOWN_FIXED == cc.FIXED


def s8_gain(tag: str) -> dict:
    d = json.loads((RESULTS / f"cc_s8_fs_levels_{tag}.json").read_text(encoding="utf-8"))
    out = {}
    for proc, _ in GAINS:
        rows = [d["summary"]["paired_vs_bonf_d360"][proc][str(B)] for B in BUDGETS]
        assert all(r["n"] == d["summary"]["n_seeds"] for r in rows), (tag, proc)   # every seed deploys under both
        out[proc] = {"mean": [r["mean"] for r in rows], "lo": [r["ci_low"] for r in rows],
                     "hi": [r["ci_high"] for r in rows]}
    return out


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.2,
    })


def panel_gain(ax, main: dict, fresh: dict, title: str) -> None:
    x = np.arange(len(BUDGETS), dtype=float)
    off = {"fs_d18": -0.09, "fs_d54": 0.09}
    ax.axhline(0.0, color="#555555", lw=0.7, ls=":", zorder=1)
    for proc, _ in GAINS:
        st = GSTYLE[proc]
        for src, dx, filled in ((main, 0.0, True), (fresh, 0.22, False)):
            m = np.array(src[proc]["mean"])
            err = np.vstack([m - np.array(src[proc]["lo"]), np.array(src[proc]["hi"]) - m])
            ax.errorbar(x + off[proc] + dx, m, yerr=err, color=st["color"], ls=st["ls"] if filled else "none",
                        marker=st["marker"], ms=3.8, mfc=st["color"] if filled else "white", mec=st["color"],
                        mew=0.9, elinewidth=0.7, capsize=1.8, capthick=0.7, zorder=3 if filled else 2)
    ax.set_xticks(x + 0.11)
    ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.set_xlim(-0.42, len(BUDGETS) - 0.42)
    ax.set_ylim(-0.004, 0.066)
    ax.set_yticks([0.0, 0.02, 0.04, 0.06])
    ax.set_xlabel("Budget $B$ (mean shots)")
    ax.grid(True, axis="y", color="#d3d3d3", ls=":", lw=0.5)
    ax.set_axisbelow(True)
    ax.text(0.97, 0.955, title, transform=ax.transAxes, ha="right", va="top", fontsize=8)


def matched_comparator(tag: str, fam: dict) -> tuple[float, float, float]:
    """Mean budget and mean test coverage of the per-seed comparator of g_match (S11): the certified fixed budget
    with the largest test coverage among those not above the ladder's mean calibration shots, the matched budget
    M* included. The ladder's mean coverage minus this value is the stored mean of g_match."""
    d = json.loads((RESULTS / f"cc_s11_fine_fixed_{tag}.json").read_text(encoding="utf-8"))
    assert d["summary"]["n_ladder_certified"] == d["summary"]["n_seeds"], tag
    bud = [ps["gains"]["g_match"]["comparator"] for ps in d["per_seed"]]
    cov = [ps["gains"]["g_match"]["comparator_cov"] for ps in d["per_seed"]]
    g = [ps["gains"]["g_match"]["g"] for ps in d["per_seed"]]
    assert abs(float(np.mean(g)) - d["summary"]["gain"]["g_match"]["mean"]) < 1e-9, tag
    assert abs((fam["CPM"]["stat_cov"]["mean"] - float(np.mean(cov))) - float(np.mean(g))) < 1e-9, tag
    return float(np.mean(bud)), float(np.mean(cov)), float(np.mean(g))


def panel_family(ax, fam: dict, title: str, comp: tuple[float, float, float]) -> None:
    xs = np.array([float(M) for M in SHOWN_FIXED])
    ys = np.array([fam[f"M{M}"]["stat_cov"]["mean"] for M in SHOWN_FIXED])
    hs = np.array([fam[f"M{M}"]["stat_cov"]["half"] for M in SHOWN_FIXED])
    ax.fill_between(xs, ys - hs, ys + hs, color=GRAY, alpha=0.14, lw=0, zorder=1)
    ax.plot(xs, ys, color=GRAY, ls="-", marker="o", ms=2.6, mfc=GRAY, mec=GRAY, zorder=2)
    spec = {"CP4": dict(color=BLUE, marker="D", mfc="white", ms=3.9), "CPM": dict(color=BLUE, marker="D", mfc=BLUE, ms=3.9),
            "VQ": dict(color=PURPLE, marker="x", mfc=PURPLE, ms=4.3, mew=1.3), "C": dict(color=GREEN, marker="v", mfc=GREEN, ms=4.1)}
    for key in ("CP4", "CPM", "C", "VQ"):   # the smallest marker last, on top of the one it is closest to
        st = spec[key]
        ax.errorbar([fam[key]["stat_shots"]["mean"]], [fam[key]["stat_cov"]["mean"]],
                    xerr=[fam[key]["stat_shots"]["half"]], color=st["color"], ls="none", marker=st["marker"],
                    ms=st["ms"], mfc=st["mfc"], mec=st["color"], mew=st.get("mew", 0.8), elinewidth=0.7, capsize=1.4, capthick=0.7,
                    zorder=4)
    ax.plot([comp[0]], [comp[1]], ls="none", marker="*", ms=6.0, mfc="white", mec="k", mew=0.8, zorder=5)
    ax.set_xscale("log", base=2)
    ax.set_xlim(56, 1170)
    ax.xaxis.set_major_locator(FixedLocator([64, 128, 256, 512, 1024]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
    ax.xaxis.set_minor_locator(FixedLocator([96, 192, 384, 768]))  # the other four fixed budgets
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Mean test shots")
    lo = float((ys - hs).min())
    hi = max(float((ys + hs).max()), comp[1])
    ax.set_ylim(lo - 0.004, hi + 0.014)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))  # the same two-decimal ticks in both panels
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(True, color="#d3d3d3", ls=":", lw=0.5)
    ax.set_axisbelow(True)
    ax.text(0.97, 0.955, title, transform=ax.transAxes, ha="right", va="top", fontsize=8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    style()
    g = {t: s8_gain(t) for t in ("q12_ts", "sb_ts", "q12_ts_cf", "sb_ts_cf")}
    fam = {t: cc.collect(t, with_c=True) for t in ("q12_ts_cf", "sb_ts_cf")}

    fig = plt.figure(figsize=(7.16, 1.62))
    gs = fig.add_gridspec(1, 5, width_ratios=[0.86, 0.86, 0.17, 1.14, 1.14], left=0.066, right=0.995, bottom=0.245, top=0.775,
                          wspace=0.30)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc, axd = fig.add_subplot(gs[0, 3]), fig.add_subplot(gs[0, 4])
    panel_gain(axa, g["q12_ts"], g["q12_ts_cf"], "(a) Credit card")
    panel_gain(axb, g["sb_ts"], g["sb_ts_cf"], "(b) Spambase")
    comp = {t: matched_comparator(t, fam[t]) for t in ("q12_ts_cf", "sb_ts_cf")}
    panel_family(axc, fam["q12_ts_cf"], "(c) Credit card", comp["q12_ts_cf"])
    panel_family(axd, fam["sb_ts_cf"], "(d) Spambase", comp["sb_ts_cf"])
    axa.set_ylabel("Coverage gain over Bonferroni")
    axb.set_yticklabels([])
    axc.set_ylabel("Certified test coverage")

    h1 = [Line2D([], [], color=GSTYLE[p]["color"], ls=GSTYLE[p]["ls"], marker=GSTYLE[p]["marker"], ms=3.8,
                 mfc=GSTYLE[p]["color"], mec=GSTYLE[p]["color"], label=lab) for p, lab in GAINS]
    h1.append(Line2D([], [], color="k", ls="none", marker="o", ms=3.8, mfc="white", mec="k", mew=0.9,
                     label="Fresh seeds"))
    h2 = [Line2D([], [], color=GRAY, ls="-", marker="o", ms=3.0, label="Fixed budgets"),
          Line2D([], [], color="k", ls="none", marker="*", ms=6.4, mfc="white", mec="k", mew=0.9,
                 label="Matched fixed (mean)"),
          Line2D([], [], color=BLUE, ls="none", marker="D", ms=4.6, mfc=BLUE, mec=BLUE, label="CP ladder"),
          Line2D([], [], color=BLUE, ls="none", marker="D", ms=4.6, mfc="white", mec=BLUE, mew=1.0,
                 label="CP ladder, 4 stages"),
          Line2D([], [], color=GREEN, ls="none", marker="v", ms=4.8, mfc=GREEN, mec=GREEN, label="Early deferral"),
          Line2D([], [], color=PURPLE, ls="none", marker="x", ms=4.6, mfc=PURPLE, mec=PURPLE, mew=1.3,
                 label="Validation quantile")]
    pa, pb, pc, pd = axa.get_position(), axb.get_position(), axc.get_position(), axd.get_position()
    fig.legend(handles=h1, loc="lower center", bbox_to_anchor=((pa.x0 + pb.x1) / 2, 0.795), ncol=3, frameon=False,
               columnspacing=1.0, handlelength=2.3, handletextpad=0.5, borderaxespad=0.0)
    fig.legend(handles=h2, loc="lower right", bbox_to_anchor=(pd.x1 + 0.004, 0.795), ncol=3, frameon=False,
               columnspacing=0.8, handlelength=1.3, handletextpad=0.35, borderaxespad=0.0, labelspacing=0.2)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("written", out)
    for t in ("q12_ts", "sb_ts", "q12_ts_cf", "sb_ts_cf"):
        print(t, {p: [round(v, 4) for v in g[t][p]["mean"]] for p, _ in GAINS},
              "| min lower end %.4f" % min(min(g[t][p]["lo"]) for p, _ in GAINS))
    for t in ("q12_ts_cf", "sb_ts_cf"):
        print(t, {k: (round(fam[t][k]["stat_shots"]["mean"], 1), round(fam[t][k]["stat_cov"]["mean"], 4))
                  for k in ("CPM", "C", "CP4", "VQ")},
              {f"M{M}": round(fam[t][f"M{M}"]["stat_cov"]["mean"], 4) for M in SHOWN_FIXED},
              "| matched comparator (budget, coverage, g_match): %.1f, %.4f, %+.4f" % comp[t])


if __name__ == "__main__":
    main()
