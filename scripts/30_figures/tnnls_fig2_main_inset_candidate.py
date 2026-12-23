# -*- coding: utf-8 -*-
"""CANDIDATE, not used by the manuscript: the main-text result figure with a zoom inset in panels (c), (d).

The final audit of w0.6b (docs/05_review/18_codex_final_audit_w06.md, section 11.6) passed the figure and
noted, as an optional improvement, that the ladder families sit close together once all nine fixed budgets are
shown. This script draws the same data with one inset per family panel that enlarges the region of the ladder
families. Every coordinate is the one of tnnls_fig2_main.py (its functions are imported, nothing is recomputed
here); the figure is 0.33 in taller. The manuscript keeps Figure/fig2_results.pdf until this candidate is chosen
and checked.

Usage: python scripts/30_figures/tnnls_fig2_main_inset_candidate.py [--out FILE.pdf]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator, MultipleLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tnnls_fig2_main as base  # noqa: E402

ROOT = HERE.parents[1]
DEFAULT_OUT = ROOT / "papers" / "candidates" / "fig2_results_inset.pdf"
SPEC = {"CP4": dict(color=base.BLUE, marker="D", mfc="white", ms=3.9),
        "CPM": dict(color=base.BLUE, marker="D", mfc=base.BLUE, ms=3.9),
        "VQ": dict(color=base.PURPLE, marker="x", mfc=base.PURPLE, ms=4.3, mew=1.3),
        "C": dict(color=base.GREEN, marker="v", mfc=base.GREEN, ms=4.1)}


def draw(ax, fam: dict, comp, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.array([float(M) for M in base.SHOWN_FIXED])
    ys = np.array([fam[f"M{M}"]["stat_cov"]["mean"] for M in base.SHOWN_FIXED])
    hs = np.array([fam[f"M{M}"]["stat_cov"]["half"] for M in base.SHOWN_FIXED])
    ax.fill_between(xs, ys - hs, ys + hs, color=base.GRAY, alpha=0.14, lw=0, zorder=1)
    ax.plot(xs, ys, color=base.GRAY, ls="-", marker="o", ms=2.6, mfc=base.GRAY, mec=base.GRAY, zorder=2)
    for key in ("CP4", "CPM", "C", "VQ"):
        st = SPEC[key]
        ax.errorbar([fam[key]["stat_shots"]["mean"]], [fam[key]["stat_cov"]["mean"]],
                    xerr=[fam[key]["stat_shots"]["half"]], color=st["color"], ls="none", marker=st["marker"],
                    ms=st["ms"] * scale, mfc=st["mfc"], mec=st["color"], mew=st.get("mew", 0.8), elinewidth=0.7,
                    capsize=1.4, capthick=0.7, zorder=4)
    ax.plot([comp[0]], [comp[1]], ls="none", marker="*", ms=6.0 * scale, mfc="white", mec="k", mew=0.8, zorder=5)
    return xs, ys, hs


def panel_gain(ax, main: dict, fresh: dict, title: str) -> None:
    """Same values as base.panel_gain; own vertical range per panel (zero included), wider offsets."""
    x = np.arange(len(base.BUDGETS), dtype=float)
    off = {"fs_d18": -0.17, "fs_d54": 0.05}
    ax.axhline(0.0, color="#555555", lw=0.7, ls=":", zorder=1)
    top = 0.0
    for proc, _ in base.GAINS:
        st = base.GSTYLE[proc]
        for src, dx, filled in ((main, 0.0, True), (fresh, 0.14, False)):
            m = np.array(src[proc]["mean"])
            lo, hi = np.array(src[proc]["lo"]), np.array(src[proc]["hi"])
            top = max(top, float(hi.max()))
            ax.errorbar(x + off[proc] + dx, m, yerr=np.vstack([m - lo, hi - m]), color=st["color"],
                        ls=st["ls"] if filled else "none", marker=st["marker"], ms=3.6,
                        mfc=st["color"] if filled else "white", mec=st["color"], mew=0.9, elinewidth=0.7,
                        capsize=1.6, capthick=0.7, zorder=3 if filled else 2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in base.BUDGETS])
    ax.set_xlim(-0.5, len(base.BUDGETS) - 0.5)
    ax.set_ylim(-0.003, top * 1.22)
    ax.yaxis.set_major_locator(MultipleLocator(0.01 if top < 0.045 else 0.02))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel("Budget $B$ (mean shots)")
    ax.grid(True, axis="y", color="#d3d3d3", ls=":", lw=0.5)
    ax.set_axisbelow(True)
    ax.text(0.97, 0.955, title, transform=ax.transAxes, ha="right", va="top", fontsize=8)


def panel_family(ax, fam: dict, title: str, comp) -> None:
    xs, ys, hs = draw(ax, fam, comp)
    ax.set_xscale("log", base=2)
    ax.set_xlim(56, 1170)
    ax.xaxis.set_major_locator(FixedLocator([64, 128, 256, 512, 1024]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
    ax.xaxis.set_minor_locator(FixedLocator([96, 192, 384, 768]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Mean test shots")
    lo = float((ys - hs).min())
    hi = max(float((ys + hs).max()), comp[1])
    span = hi - lo
    ax.set_ylim(lo - 0.004 - 0.70 * span, hi + 0.014)      # room for the inset below the band
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(True, color="#d3d3d3", ls=":", lw=0.5)
    ax.set_axisbelow(True)
    ax.text(0.97, 0.955, title, transform=ax.transAxes, ha="right", va="top", fontsize=8)

    px = [fam[k]["stat_shots"]["mean"] for k in SPEC] + [comp[0]]
    ph = [fam[k]["stat_shots"]["half"] for k in SPEC] + [0.0]
    py = [fam[k]["stat_cov"]["mean"] for k in SPEC] + [comp[1]]
    x0, x1 = min(p - h for p, h in zip(px, ph)) - 8, max(p + h for p, h in zip(px, ph)) + 8
    y0, y1 = min(py) - 0.0035, max(py) + 0.0035
    axi = ax.inset_axes([0.33, 0.125, 0.64, 0.30])
    draw(axi, fam, comp, scale=1.05)
    axi.set_xlim(x0, x1)
    axi.set_ylim(y0, y1)
    axi.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    axi.yaxis.set_major_locator(MaxNLocator(3))
    axi.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axi.tick_params(labelsize=6, length=1.8, width=0.4, pad=1.2)
    for sp in axi.spines.values():
        sp.set_linewidth(0.5)
    axi.set_facecolor("white")
    ax.indicate_inset_zoom(axi, edgecolor="#444444", alpha=1.0, lw=0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    base.style()
    g = {t: base.s8_gain(t) for t in ("q12_ts", "sb_ts", "q12_ts_cf", "sb_ts_cf")}
    fam = {t: base.cc.collect(t, with_c=True) for t in ("q12_ts_cf", "sb_ts_cf")}
    comp = {t: base.matched_comparator(t, fam[t]) for t in ("q12_ts_cf", "sb_ts_cf")}

    fig = plt.figure(figsize=(7.16, 1.84))
    gs = fig.add_gridspec(1, 5, width_ratios=[0.92, 0.92, 0.10, 1.08, 1.08], left=0.066, right=0.995,
                          bottom=0.217, top=0.802, wspace=0.36)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc, axd = fig.add_subplot(gs[0, 3]), fig.add_subplot(gs[0, 4])
    panel_gain(axa, g["q12_ts"], g["q12_ts_cf"], "(a) Credit card")
    panel_gain(axb, g["sb_ts"], g["sb_ts_cf"], "(b) Spambase")
    panel_family(axc, fam["q12_ts_cf"], "(c) Credit card", comp["q12_ts_cf"])
    panel_family(axd, fam["sb_ts_cf"], "(d) Spambase", comp["sb_ts_cf"])
    axa.set_ylabel("Coverage gain over Bonferroni")
    axc.set_ylabel("Certified test coverage")

    G = base.GSTYLE
    h1 = [Line2D([], [], color=G[p]["color"], ls=G[p]["ls"], marker=G[p]["marker"], ms=3.8, mfc=G[p]["color"],
                 mec=G[p]["color"], label=lab) for p, lab in base.GAINS]
    h1.append(Line2D([], [], color="k", ls="none", marker="o", ms=3.8, mfc="white", mec="k", mew=0.9,
                     label="Fresh seeds"))
    h2 = [Line2D([], [], color=base.GRAY, ls="-", marker="o", ms=3.0, label="Fixed budgets"),
          Line2D([], [], color="k", ls="none", marker="*", ms=6.4, mfc="white", mec="k", mew=0.9,
                 label="Matched fixed (mean)"),
          Line2D([], [], color=base.BLUE, ls="none", marker="D", ms=4.6, mfc=base.BLUE, mec=base.BLUE,
                 label="CP ladder"),
          Line2D([], [], color=base.BLUE, ls="none", marker="D", ms=4.6, mfc="white", mec=base.BLUE, mew=1.0,
                 label="CP ladder, 4 stages"),
          Line2D([], [], color=base.GREEN, ls="none", marker="v", ms=4.8, mfc=base.GREEN, mec=base.GREEN,
                 label="Early deferral"),
          Line2D([], [], color=base.PURPLE, ls="none", marker="x", ms=4.6, mfc=base.PURPLE, mec=base.PURPLE, mew=1.3,
                 label="Validation quantile")]
    pa, pb, pd = axa.get_position(), axb.get_position(), axd.get_position()
    fig.legend(handles=h1, loc="lower center", bbox_to_anchor=((pa.x0 + pb.x1) / 2, 0.82), ncol=3, frameon=False,
               columnspacing=1.0, handlelength=2.3, handletextpad=0.5, borderaxespad=0.0)
    fig.legend(handles=h2, loc="lower right", bbox_to_anchor=(pd.x1 + 0.004, 0.82), ncol=3, frameon=False,
               columnspacing=0.8, handlelength=1.3, handletextpad=0.35, borderaxespad=0.0, labelspacing=0.2)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("written", out)


if __name__ == "__main__":
    main()
