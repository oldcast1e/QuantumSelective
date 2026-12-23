# -*- coding: utf-8 -*-
"""Single-column version of the mixture figure for the main text (Figure/fig3_mixtures.pdf).

Loading, checks and jitter are those of tnnls_fig_mixtures_compact.py (imported, not copied); only the layout
differs: 3.45 in wide, two panels side by side with a shared symlog axis.

Usage: python scripts/30_figures/tnnls_fig_mixtures_single.py [--out FILE.pdf]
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tnnls_fig_mixtures_compact as mx  # noqa: E402


def draw(data: dict, out: Path) -> None:
    mx.style()
    rng = np.random.default_rng(mx.JITTER_SEED)
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.62), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.995, top=0.865, bottom=0.215, wspace=0.06)
    allv = np.concatenate([np.asarray(g, float) for t, _ in mx.TAGS for g in data[t]["g"]]
                          + [np.asarray(data[t]["lo"] + data[t]["hi"], float) for t, _ in mx.TAGS])
    ymax, ymin = float(allv.max()) * 1.12, float(allv.min()) * 1.12
    for ax, (tag, lab) in zip(axes, mx.TAGS):
        d = data[tag]
        for h, g in zip(d["h"], d["g"]):
            jit = rng.uniform(-0.03, 0.03, len(g))
            ax.scatter(h + jit, g, s=4, color="0.62", alpha=0.75, linewidths=0, zorder=2)
        m = np.asarray(d["mean"])
        ax.errorbar(d["h"], m, yerr=[m - np.asarray(d["lo"]), np.asarray(d["hi"]) - m], color="black", marker="o",
                    markersize=2.6, linewidth=0.9, capsize=1.6, capthick=0.7, zorder=4)
        ax.axhline(0.0, color="0.35", linestyle="--", linewidth=0.7, zorder=1)
        ax.set_yscale("symlog", linthresh=mx.LINTHRESH, linscale=1.0)
        ax.set_ylim(ymin, ymax)
        ax.set_yticks([-0.4, -0.1, 0.0, 0.1, 0.4])
        ax.set_yticklabels(["−0.4", "−0.1", "0", "0.1", "0.4"])
        ax.set_yticks([-mx.LINTHRESH, mx.LINTHRESH], minor=True)
        ax.set_yticklabels([], minor=True)
        ax.tick_params(axis="y", which="minor", length=1.5, width=0.5)
        for v in (-mx.LINTHRESH, mx.LINTHRESH):
            ax.axhline(v, color="0.8", linestyle=":", linewidth=0.5, zorder=0)
        ax.set_xticks(d["h"])
        ax.set_xticklabels(["0", ".15", ".3", ".5", ".7", ".85", "1"], fontsize=6.8)
        ax.set_xlim(-0.07, 1.07)
        ax.set_xlabel("Low-margin share $h$", labelpad=1.2)
        ax.text(0.03, 0.965, lab, transform=ax.transAxes, fontsize=7.5, va="top", ha="left")
    axes[0].set_ylabel("Per-seed gain $g$", labelpad=1.0)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=2.6, color="0.62", label="Seed"),
               Line2D([], [], marker="o", linestyle="-", markersize=2.6, color="black", linewidth=0.9,
                      label="Mean, 95% $t$ interval")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, handlelength=1.8, columnspacing=1.6,
               bbox_to_anchor=(0.56, 1.012), borderaxespad=0.0, fontsize=7.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=mx.DEFAULT_OUT)
    a = ap.parse_args()
    data = {t: mx.load(t) for t, _ in mx.TAGS}
    for line in mx.assertions(data):
        print(line)
    draw(data, a.out)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
