"""Manuscript figures (vector PDF, IEEE single-column width).

Usage:
  python scripts/30_figures/make_figures.py
Outputs into figures/:
  fig1_risk_coverage.pdf      selective accuracy vs coverage, quantum gate vs classical gate
  fig2_signal_provenance.pdf  AUROC of each abstention signal, grouped by provenance
  fig3_calibration.pdf        confidence-accuracy gap vs depolarizing strength and shot budget
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# body-text-like serif typography (lab rule: avoid Helvetica in manuscript figures)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3.2,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})
W = 3.45   # IEEE single column, inches


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def band(ax, x, lo, mid, hi, label, color, ls="-", marker="o"):
    ax.plot(x, mid, ls, color=color, marker=marker, label=label)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)


def fig1(agg):
    c = agg["configs"]["noiseless"]
    rc = c["risk_coverage"]
    cl = c["risk_coverage_classical"]["logreg"]
    x = [r["val_coverage"]["mean"] for r in rc]
    qm = np.array([r["selective_accuracy"]["mean"] for r in rc])
    qs = np.array([r["selective_accuracy"]["std"] for r in rc])
    qw = np.array([r["wilson_lower_95"]["mean"] for r in rc])
    cm = np.array([r["selective_accuracy"]["mean"] for r in cl])
    cs = np.array([r["selective_accuracy"]["std"] for r in cl])
    cfull = c["classical"]["logreg"]["accuracy"]["mean"]
    qfull = c["quantum"]["accuracy"]["mean"]
    cstar = c["c_star"]["logreg"]["c_star"]["mean"]

    fig, ax = plt.subplots(figsize=(W, 2.45))
    band(ax, x, qm - qs, qm, qm + qs, "VQC, margin gate", "#1f4e9c", marker="o")
    ax.plot(x, qw, ":", color="#1f4e9c", linewidth=0.9, marker="",
            label="VQC, Wilson 95% lower bound")
    band(ax, [r["val_coverage"]["mean"] for r in cl], cm - cs, cm, cm + cs,
         "logistic regression, margin gate", "#9c1f1f", ls="--", marker="s")
    ax.axhline(cfull, color="#9c1f1f", linewidth=0.8, linestyle="-.", alpha=0.85,
               label=f"classical full coverage ({cfull:.3f})")
    ax.axhline(qfull, color="#1f4e9c", linewidth=0.8, linestyle=(0, (1, 2)), alpha=0.85,
               label=f"VQC full coverage ({qfull:.3f})")
    ylo = min(qw.min(), qm.min(), cm.min()) - 0.015
    ax.axvline(cstar, color="0.3", linewidth=0.8, linestyle=":")
    ax.annotate(f"$c^\\ast={cstar:.2f}$", (cstar, ylo), textcoords="offset points",
                xytext=(3, 3), fontsize=8, color="0.15")
    ax.set_xlabel("coverage (fraction of validation instances answered)")
    ax.set_ylabel("selective accuracy")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(ylo, 1.008)
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
              columnspacing=1.0, handlelength=1.8, labelspacing=0.3)
    p = FIG / "fig1_risk_coverage.pdf"
    fig.savefig(p); plt.close(fig)
    return p


def fig2(agg):
    c = agg["configs"]["noiseless"]
    items = []
    for n, d in c["signals"].items():
        items.append((n, d["provenance"], d["auroc"]["mean"], d["auroc"]["std"]))
    if agg.get("posthoc_llm"):
        p = agg["posthoc_llm"]
        items.append(("llm_review", "post_hoc_evaluation", p["auroc"]["mean"], p["auroc"]["std"]))
    items.sort(key=lambda t: (t[1] != "judgment_process", -t[2]))
    labels = [t[0].replace("_", " ") for t in items]
    vals = np.array([t[2] for t in items])
    errs = np.array([t[3] for t in items])
    cols = ["#1f4e9c" if t[1] == "judgment_process" else "#b87333" for t in items]

    fh = 0.26 * len(items) + 1.15
    fig, ax = plt.subplots(figsize=(W, fh))
    y = np.arange(len(items))[::-1]
    ax.barh(y, vals, xerr=errs, color=cols, height=0.64, error_kw={"lw": 0.7, "capsize": 1.8})
    ax.axvline(0.5, color="0.25", linewidth=0.8, linestyle="--")
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
    ax.set_xlabel("AUROC (correct vs. incorrect quantum decision)")
    lo = min(0.46, vals.min() - errs.max() - 0.02)
    ax.set_xlim(lo, max(0.80, vals.max() + errs.max() + 0.02))
    ax.text(0.5, y.min() - 0.55, " random", fontsize=6.5, color="0.25", va="bottom", ha="left")
    ax.grid(axis="x", alpha=0.25, linewidth=0.4)
    h = [plt.Rectangle((0, 0), 1, 1, color="#1f4e9c"), plt.Rectangle((0, 0), 1, 1, color="#b87333")]
    ax.legend(h, ["derived from the judgment", "post-hoc evaluation"],
              loc="upper center", bbox_to_anchor=(0.5, -0.45 / (fh - 0.95)), ncol=2,
              columnspacing=1.0)
    p = FIG / "fig2_signal_provenance.pdf"
    fig.savefig(p); plt.close(fig)
    return p


def fig3(agg):
    rows = agg.get("calibration")
    if not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(W * 1.52, 2.1))
    shots = sorted({r["shots"] for r in rows})
    depols = sorted({r["depolarizing"] for r in rows})
    layers = sorted({r["n_layers"] for r in rows})
    Lref = layers[len(layers) // 2]
    cmap = plt.get_cmap("viridis")

    ax = axes[0]
    for i, sh in enumerate(shots):
        sub = [r for r in rows if r["shots"] == sh and r["n_layers"] == Lref]
        sub.sort(key=lambda r: r["depolarizing"])
        ax.errorbar([r["depolarizing"] for r in sub], [r["conf_minus_acc"]["mean"] for r in sub],
                    yerr=[r["conf_minus_acc"]["std"] for r in sub], marker="o",
                    color=cmap(i / max(1, len(shots) - 1)),
                    label=("analytic" if sh == 0 else f"{sh} shots"), capsize=1.8, lw=1.0, elinewidth=0.7)
    ax.axhline(0.0, color="0.3", lw=0.7, ls="--")
    ax.set_xlabel("depolarizing strength $p$")
    ax.set_ylabel("confidence $-$ accuracy")
    ax.set_title(f"(a) miscalibration, $L={Lref}$")
    ax.grid(alpha=0.25, lw=0.4)
    handles, labels = ax.get_legend_handles_labels()

    ax = axes[1]
    for i, sh in enumerate(shots):
        sub = [r for r in rows if r["shots"] == sh and r["n_layers"] == Lref]
        sub.sort(key=lambda r: r["depolarizing"])
        ax.errorbar([r["depolarizing"] for r in sub], [r["auroc_margin"]["mean"] for r in sub],
                    yerr=[r["auroc_margin"]["std"] for r in sub], marker="s",
                    color=cmap(i / max(1, len(shots) - 1)),
                    label=("analytic" if sh == 0 else f"{sh} shots"), capsize=1.8, lw=1.0, elinewidth=0.7)
    ax.axhline(0.5, color="0.3", lw=0.7, ls="--")
    ax.set_xlabel("depolarizing strength $p$")
    ax.set_ylabel("margin AUROC")
    ax.set_title("(b) gate quality")
    ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4,
               columnspacing=1.4, handlelength=1.6)
    p = FIG / "fig3_calibration.pdf"
    fig.savefig(p); plt.close(fig)
    return p


def main():
    agg = load("aggregate.json")
    if agg is None:
        raise SystemExit("run scripts/20_analysis/aggregate.py first")
    for fn in (fig1, fig2, fig3):
        p = fn(agg)
        print("wrote", p if p else f"{fn.__name__}: skipped (no data)")


if __name__ == "__main__":
    main()
