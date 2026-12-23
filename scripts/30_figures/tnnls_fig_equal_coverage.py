# -*- coding: utf-8 -*-
"""Equal-coverage figure for the main text (single column, two panels): stored results only.

Plan: docs/03_protocols/06_audit_response_plan_v14.md section 2.5 (S25) and 4.1 (new figure 3).

Reads ONLY
  results/cc_s25_fixed_curve_<tag>.json            exact coverage of the fixed read per seed at the ladder's deployed
                                                   (lambda, delta_shot), M = 32 ... 2048 (S25)
  results/cc_s18_equal_coverage_shots_<tag>.json   per-seed c_lad, B, M_eq of the same configurations (S18)
for the tags q12_ts (Credit Card) and sb_ts (Spambase), seeds 0..19.

Per panel: x = shots (log scale), y = exact coverage at the threshold deployed for the ladder, before each policy is certified at its
own threshold. Grey line with a band: mean of the per-seed exact fixed-read coverage with its two-sided 95% t band over the seeds.
Blue diamond: the CP ladder at (mean expected shots B, mean exact coverage c_lad) with horizontal and vertical 95% t bars over the
seeds. Dashed segment: from the ladder marker to (mean M_eq, mean ladder coverage), where M_eq is the smallest fixed budget whose
exact coverage reaches the ladder's (mean of the per-seed M_eq values, which can differ from the point where the mean curve meets
the mean ladder coverage). The two annotated numbers are the mean B and the mean M_eq, each rounded once from the stored value.

Assertions (a failure stops the script before anything is written): S25 and S18 agree on the seeds and on every per-seed lambda,
c_lad and B; the stored S18 means equal the means recomputed from the per-seed values; the annotated numbers equal the stored means
rounded once; the legend entries are "Fixed read" and "CP ladder".

Usage: python scripts/30_figures/tnnls_fig_equal_coverage.py [--out FILE.pdf] [--preview FILE.png]
--out defaults to <AIMLAB_TNNLS_FIG_DIR or the manuscript Figure folder>/fig3_equal_coverage.pdf; a file with another name is never
overwritten. The PNG preview goes to papers/candidates/ unless --preview says otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tnnls_fig2_main import BLUE, GRAY, style  # noqa: E402

ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
FIG_DIR = Path(os.environ.get(
    "AIMLAB_TNNLS_FIG_DIR",
    str(ROOT.parents[1] / "publications" / "TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_" / "Figure")))
OUT_NAME = "fig3_equal_coverage.pdf"
DEFAULT_PREVIEW = ROOT / "papers" / "candidates" / "fig3_equal_coverage_preview.png"
SIZE = (3.45, 1.6)
FONT = 7.0
TAGS = (("q12_ts", "(a) Credit card"), ("sb_ts", "(b) Spambase"))
SEEDS = list(range(20))
M_LIST = [32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
LEGEND_LABELS = ("Fixed read", "CP ladder")
TOL = 1e-9
ZOOM_YLIM = (-0.125, 0.045)     # shared window of the same-seed coverage difference; None restores the automatic range


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def t_stats(xs) -> tuple[float, float, float]:
    """(mean, lower, upper) of the two-sided 95% t interval over the entries."""
    from scipy.stats import t as tdist
    a = np.asarray(xs, float)
    m, n = float(a.mean()), a.size
    half = float(tdist.ppf(0.975, n - 1)) * float(a.std(ddof=1)) / math.sqrt(n)
    return m, m - half, m + half


def load(tag: str, rd: Path = RESULTS) -> dict:
    s25 = json.loads((rd / f"cc_s25_fixed_curve_{tag}.json").read_text(encoding="utf-8"))
    s18 = json.loads((rd / f"cc_s18_equal_coverage_shots_{tag}.json").read_text(encoding="utf-8"))
    check(s25["config"]["tag"] == tag and s18["config"]["tag"] == tag, f"{tag}: tag")
    check(s25["config"]["seeds"] == SEEDS and s18["config"]["seeds"] == SEEDS, f"{tag}: seeds")
    check(s25["config"]["M_list"] == M_LIST, f"{tag}: M list")
    r25, r18 = s25["per_seed"], s18["per_seed"]
    check([r["seed"] for r in r25] == SEEDS and [r["seed"] for r in r18] == SEEDS, f"{tag}: per-seed order")
    for a, b in zip(r25, r18):
        check(abs(a["lambda"] - b["lambda"]) <= TOL and abs(a["dshot"] - b["dshot"]) <= TOL, f"{tag}/{a['seed']}: configuration")
        check(abs(a["c_lad"] - b["c_lad"]) <= TOL and abs(a["B"] - b["B"]) <= TOL, f"{tag}/{a['seed']}: c_lad or B differs between S25 and S18")
    cov = np.array([[r["cov_fixed_by_M"][str(M)] for M in M_LIST] for r in r25], float)       # [seed, M]
    mean_curve, lo, hi = [], [], []
    for j, M in enumerate(M_LIST):
        m, l, h = t_stats(cov[:, j])
        st = s25["summary"]["per_M"][str(M)]
        check(abs(m - st["mean"]) < TOL and abs(l - st["ci95_t"][0]) < TOL and abs(h - st["ci95_t"][1]) < TOL,
              f"{tag}/M={M}: mean or t interval recomputed from the per-seed values differs from the stored one")
        mean_curve.append(m)
        lo.append(l)
        hi.append(h)
    B = [r["B"] for r in r18]
    c_lad = [r["c_lad"] for r in r18]
    m_eq = [r["M_eq"] for r in r18]
    check(all(r["reached"] for r in r18), f"{tag}: a seed did not reach the ladder coverage within the cap")
    mB, lB, hB = t_stats(B)
    mC, lC, hC = t_stats(c_lad)
    mM = float(np.mean(m_eq))
    # same-seed difference: fixed-read coverage minus the ladder's coverage of that seed
    pm, pl, ph = [], [], []
    for j in range(len(M_LIST)):
        m_, l_, h_ = t_stats(cov[:, j] - np.asarray(c_lad, float))
        pm.append(m_)
        pl.append(l_)
        ph.append(h_)
    sm = s18["summary"]
    check(abs(mB - sm["B"]["mean"]) < TOL, f"{tag}: mean B recomputed {mB} vs stored {sm['B']['mean']}")
    check(abs(mC - sm["c_lad_mean"]) < TOL, f"{tag}: mean c_lad recomputed {mC} vs stored {sm['c_lad_mean']}")
    check(abs(mM - sm["M_eq"]["mean"]) < TOL, f"{tag}: mean M_eq recomputed {mM} vs stored {sm['M_eq']['mean']}")
    return {"M": M_LIST, "mean": mean_curve, "lo": lo, "hi": hi, "pmean": pm, "plo": pl, "phi": ph,
            "B": (sm["B"]["mean"], lB, hB), "c_lad": (sm["c_lad_mean"], lC, hC), "M_eq_mean": sm["M_eq"]["mean"],
            "stored": {"B_mean": sm["B"]["mean"], "M_eq_mean": sm["M_eq"]["mean"], "c_lad_mean": sm["c_lad_mean"]}}


def annotation_strings(d: dict) -> tuple[str, str]:
    """(mean B, mean M_eq), each rounded once from the stored mean."""
    return f"{d['stored']['B_mean']:.0f}", f"{d['stored']['M_eq_mean']:.0f}"


def draw(data: dict, out: Path, preview: Path | None) -> dict:
    style()
    plt.rcParams.update({"font.size": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT - 0.5, "ytick.labelsize": FONT - 0.5,
                         "legend.fontsize": FONT - 0.5})
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True)
    fig.subplots_adjust(left=0.135, right=0.99, top=0.855, bottom=0.215, wspace=0.07)
    ymin = min(min(d["lo"]) for d in data.values())
    ymax = max(max(d["hi"]) for d in data.values())
    ymax = max(ymax, max(d["c_lad"][2] for d in data.values()))
    lo_lim = math.floor((ymin - 0.02) * 10) / 10
    hi_lim = min(1.0, math.ceil((ymax + 0.10) * 10) / 10)
    texts = {}
    for ax, (tag, lab) in zip(axes, TAGS):
        d = data[tag]
        x = np.asarray(d["M"], float)
        # paired view: coverage of the fixed read relative to the ladder of the same seed (the ladder sits at zero)
        ax.axhline(0.0, color="0.75", linewidth=0.6, zorder=0)
        ax.fill_between(x, d["plo"], d["phi"], color=GRAY, alpha=0.25, linewidth=0, zorder=1)
        ax.plot(x, d["pmean"], color=GRAY, linewidth=1.0, marker="o", markersize=1.9, zorder=2)
        mB, lB, hB = d["B"]
        mC = 0.0
        # the dashed segment from the ladder marker to (mean M_eq, mean ladder coverage)
        ax.plot([mB, d["M_eq_mean"]], [mC, mC], color=BLUE, linestyle=(0, (3, 1.6)), linewidth=0.9, zorder=3)
        ax.plot([d["M_eq_mean"]], [mC], color=BLUE, marker="|", markersize=5.0, markeredgewidth=0.9, zorder=3)
        ax.errorbar([mB], [mC], xerr=[[mB - lB], [hB - mB]], color=BLUE, marker="D", markersize=3.6,
                    markerfacecolor=BLUE, markeredgecolor=BLUE, elinewidth=0.7, capsize=1.4, capthick=0.7, linestyle="none", zorder=4)
        sB, sM = annotation_strings(d)
        texts[tag] = (
            ax.annotate(sB, (mB, mC), xytext=(0, 5.5), textcoords="offset points", ha="center", va="bottom", fontsize=FONT - 0.5,
                        color=BLUE, zorder=5),
            ax.annotate(sM, (d["M_eq_mean"], mC), xytext=(0, 4.5), textcoords="offset points", ha="center", va="bottom",
                        fontsize=FONT - 0.5, color=BLUE, zorder=5))
        # share of shots saved at equal coverage: one minus the ratio of the stored means (mean B over mean M_eq)
        saving = 1.0 - d["stored"]["B_mean"] / d["stored"]["M_eq_mean"]
        ax.annotate(f"$-{100 * saving:.0f}\\%$ shots", (math.sqrt(mB * d["M_eq_mean"]), mC), xytext=(0, 12.5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=FONT - 0.5, color=BLUE, zorder=5)
        ax.set_xscale("log", base=2)
        # zoomed window (plan v14, section 4.1: the gain has to be visible): budgets from 128 shots, coverage from 0.62
        ax.set_xlim(108, 2500)
        ax.xaxis.set_major_locator(FixedLocator([128, 256, 512, 1024, 2048]))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
        ax.xaxis.set_minor_locator(FixedLocator([192, 384, 768, 1536]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(ZOOM_YLIM if ZOOM_YLIM is not None else (lo_lim, hi_lim))
        ax.set_xlabel("Shots per input", labelpad=1.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(0.975, 0.045, lab, transform=ax.transAxes, fontsize=FONT, fontweight="bold", va="bottom", ha="right")
    axes[0].set_ylabel("Coverage rel. to ladder", labelpad=1.0)
    handles = [Line2D([], [], color=GRAY, linewidth=1.0, marker="o", markersize=1.9, label=LEGEND_LABELS[0]),
               Line2D([], [], color=BLUE, linestyle="none", marker="D", markersize=3.6, label=LEGEND_LABELS[1])]
    leg = fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, handlelength=1.8, columnspacing=1.8,
                     handletextpad=0.5, bbox_to_anchor=(0.56, 1.012), borderaxespad=0.0, fontsize=FONT)
    fig.canvas.draw()
    # assertions on what is on the page: legend entries and annotated numbers equal the stored means rounded once
    check([t.get_text() for t in leg.get_texts()] == list(LEGEND_LABELS), "legend entries")
    for tag, _ in TAGS:
        sB, sM = annotation_strings(data[tag])
        check(texts[tag][0].get_text() == sB and texts[tag][1].get_text() == sM, f"{tag}: annotated numbers")
        check(sB == f"{round(data[tag]['stored']['B_mean'])}" and sM == f"{round(data[tag]['stored']['M_eq_mean'])}",
              f"{tag}: annotated numbers are not the stored means rounded once")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)                      # page size is exactly SIZE
    if preview is not None:
        preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview, dpi=300)
    plt.close(fig)
    return {tag: {"annotated_B": annotation_strings(data[tag])[0], "annotated_M_eq": annotation_strings(data[tag])[1],
                  "ladder_marker": {"B": data[tag]["B"], "c_lad": data[tag]["c_lad"]}, "M_eq_mean": data[tag]["M_eq_mean"],
                  "curve_mean": data[tag]["mean"], "curve_lo": data[tag]["lo"], "curve_hi": data[tag]["hi"]} for tag, _ in TAGS}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=FIG_DIR / OUT_NAME)
    ap.add_argument("--preview", type=Path, default=DEFAULT_PREVIEW, help="PNG preview ('none' to skip)")
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    ap.add_argument("--dump", type=Path, default=None, help="optional JSON dump of the plotted values")
    args = ap.parse_args(argv)
    if args.out.exists() and args.out.name != OUT_NAME:
        raise SystemExit(f"REFUSED: {args.out} exists and is not {OUT_NAME}; existing figure files are never overwritten")
    data = {t: load(t, args.results_dir) for t, _ in TAGS}
    preview = None if str(args.preview).lower() == "none" else args.preview
    summary = draw(data, args.out, preview)
    for tag, _ in TAGS:
        print(f"{tag}: annotated mean B {summary[tag]['annotated_B']}, mean M_eq {summary[tag]['annotated_M_eq']}")
    print(f"wrote {args.out}" + (f" and {preview}" if preview else ""))
    if args.dump:
        args.dump.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
