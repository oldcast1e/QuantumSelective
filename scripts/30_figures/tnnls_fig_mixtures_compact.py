# -*- coding: utf-8 -*-
"""Compact controlled-mixture figure for the main text (double column, low): stored results only.

Same data as work_assets_ts/figures/fig_hetero_perseed.pdf (tnnls_make_assets.py, fig_hetero_perseed): the
per-seed five-budget gain g of the certified adaptive ladder over the best certified fixed budget at matched cost
(results/cc_e2r_perseed_<tag>.json, variant 'orig' = original construction with the stored labels, per_seed.orig.<h>[*].g)
against the share h of low-margin instances, with the mean of g over the 20 seeds and its two-sided 95% t interval
(per_h.orig.<h>.mean_g, ci95_t; both re-computed here from the per-seed values and compared with the stored ones).
Tags q12_ts (credit card) and sb_ts (Spambase), seeds 0..19, h in {0, 0.15, 0.3, 0.5, 0.7, 0.85, 1}.
The y axis is symmetric logarithmic with linear range +-0.02 as in the existing figure; the jitter reuses its
seed (20261114) and its draw order, so that the points sit where they sit there.

The numbers of sec_eval.tex ('Controlled Margin Profiles') are asserted against the stored means; a failing
assertion stops the script before anything is written.

Usage: python scripts/30_figures/tnnls_fig_mixtures_compact.py [--out FILE.pdf]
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tnnls_fig2_main import BLUE, GRAY, style  # noqa: E402

ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
MANUSCRIPT = Path(os.environ.get(
    "TNNLS_MANUSCRIPT_DIR",
    str(ROOT.parents[1] / "publications" / "TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_")))
DEFAULT_OUT = MANUSCRIPT / "Figure" / "fig3_mixtures.pdf"
SIZE = (7.16, 1.35)
SIZE_SINGLE = (3.45, 1.42)     # single-column variant (--single)
TAGS = (("q12_ts", "(a) Credit card"), ("sb_ts", "(b) Spambase"))
VARIANT = "orig"
JITTER_SEED = 20261114      # as in tnnls_make_assets.py (fig_hetero_perseed)
LINTHRESH = 0.02


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def t_interval(xs) -> tuple[float, float, float]:
    from scipy.stats import t as tdist
    a = np.asarray(xs, float)
    m, n = float(a.mean()), a.size
    half = float(tdist.ppf(0.975, n - 1)) * float(a.std(ddof=1)) / math.sqrt(n)
    return m, m - half, m + half


def load(tag: str) -> dict:
    d = json.loads((RESULTS / f"cc_e2r_perseed_{tag}.json").read_text(encoding="utf-8"))
    cfg = d["config"]
    check(cfg["tag"] == tag and cfg["seeds"] == list(range(20)) and VARIANT in cfg["variants"], f"{tag}: config")
    h_keys = sorted(d["per_h"][VARIANT], key=float)
    check([float(k) for k in h_keys] == [float(v) for v in cfg["h"]], f"{tag}: h grid")
    out = {"h": [float(k) for k in h_keys], "g": [], "mean": [], "lo": [], "hi": []}
    for k in h_keys:
        rows, ph = d["per_seed"][VARIANT][k], d["per_h"][VARIANT][k]
        g = [float(r["g"]) for r in rows]
        check([r["seed"] for r in rows] == list(range(20)) and len(g) == ph["n_seeds"] == 20, f"{tag}/h={k}: seeds")
        m, lo, hi = t_interval(g)
        check(abs(m - ph["mean_g"]) < 1e-9 and abs(lo - ph["ci95_t"][0]) < 1e-9 and abs(hi - ph["ci95_t"][1]) < 1e-9,
              f"{tag}/h={k}: mean or t interval re-computed from the per-seed values differs from the stored one")
        out["g"].append(g)
        out["mean"].append(ph["mean_g"])
        out["lo"].append(ph["ci95_t"][0])
        out["hi"].append(ph["ci95_t"][1])
    return out


def assertions(data: dict) -> list[str]:
    log = []

    def eq(label, got, want):
        check(got == want, f"{label}: stored {got!r}, text {want!r}")
        log.append(f"ok  {label}: {got}")

    def mean_at(tag, h):
        return data[tag]["mean"][data[tag]["h"].index(h)]

    q = data["q12_ts"]
    low = [m for h, m in zip(q["h"], q["mean"]) if h <= 0.5]
    eq("credit card, h<=0.5: largest |mean gain| (text: within 0.007 of zero)", f"{max(abs(m) for m in low):.3f}", "0.007")
    check(max(abs(m) for m in low) <= 0.007, "credit card, h<=0.5: a mean gain lies farther than 0.007 from zero")
    eq("credit card, h=0.85", f"{mean_at('q12_ts', 0.85):+.3f}", "+0.031")
    eq("credit card, h=1", f"{mean_at('q12_ts', 1.0):+.3f}", "+0.038")
    eq("Spambase, h=0.85", f"{mean_at('sb_ts', 0.85):+.3f}", "+0.031")
    eq("Spambase, h=1", f"{mean_at('sb_ts', 1.0):+.3f}", "+0.003")
    return log


def draw(data: dict, out: Path, single: bool = False) -> dict:
    style()
    rng = np.random.default_rng(JITTER_SEED)
    fig, axes = plt.subplots(1, 2, figsize=SIZE_SINGLE if single else SIZE, sharey=True)
    if single:
        fig.subplots_adjust(left=0.135, right=0.995, top=0.86, bottom=0.245, wspace=0.06)
    else:
        fig.subplots_adjust(left=0.062, right=0.995, top=0.885, bottom=0.235, wspace=0.045)
    allv = np.concatenate([np.asarray(g, float) for t, _ in TAGS for g in data[t]["g"]]
                          + [np.asarray(data[t]["lo"] + data[t]["hi"], float) for t, _ in TAGS])
    ymax = float(allv.max()) * 1.12
    ymin = float(allv.min()) * 1.12
    for ax, (tag, lab) in zip(axes, TAGS):
        d = data[tag]
        for h, g in zip(d["h"], d["g"]):
            jit = rng.uniform(-0.03, 0.03, len(g))     # same draw order as the existing figure (panel by panel, h by h)
            ax.scatter(h + jit, g, s=6, color="0.62", alpha=0.75, linewidths=0, zorder=2)
        m = np.asarray(d["mean"])
        ax.errorbar(d["h"], m, yerr=[m - np.asarray(d["lo"]), np.asarray(d["hi"]) - m], color="black", marker="o",
                    markersize=3.0, linewidth=1.0, capsize=2.0, capthick=0.8, zorder=4)
        ax.axhline(0.0, color="0.35", linestyle="--", linewidth=0.8, zorder=1)
        ax.set_yscale("symlog", linthresh=LINTHRESH, linscale=1.0)
        ax.set_ylim(ymin, ymax)
        ax.set_yticks([-0.4, -0.1, 0.0, 0.1, 0.4])
        ax.set_yticklabels(["−0.4", "−0.1", "0", "0.1", "0.4"])
        ax.set_yticks([-LINTHRESH, LINTHRESH], minor=True)
        ax.set_yticklabels([], minor=True)
        ax.tick_params(axis="y", which="minor", length=1.5, width=0.5)
        for v in (-LINTHRESH, LINTHRESH):
            ax.axhline(v, color="0.8", linestyle=":", linewidth=0.5, zorder=0)
        ax.set_xticks(d["h"])
        ax.set_xticklabels([f"{v:g}" if (not single or v in (0.0, 0.3, 0.5, 0.7, 1.0)) else "" for v in d["h"]])
        ax.set_xlim(-0.06, 1.06)
        ax.set_xlabel("Low-margin share $h$" if single else "Share of low-margin instances $h$", labelpad=1.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(0.015, 0.97, lab, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")
    axes[0].set_ylabel("Per-seed gain $g$", labelpad=1.0)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=3, color="0.62", label="Per-seed gain"),
               Line2D([], [], marker="o", linestyle="-", markersize=3.0, color="black", linewidth=1.0,
                      label="Mean with 95% $t$ interval"),
               Line2D([], [], linestyle="--", color="0.35", linewidth=0.8, label="Zero gain")]
    if single:
        handles[1].set_label("Mean, 95% $t$ interval")
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, handlelength=1.6 if single else 2.2,
               columnspacing=1.0 if single else 2.0, handletextpad=0.4,
               bbox_to_anchor=(0.55, 1.012), borderaxespad=0.0, fontsize=7.0 if single else 7.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)                 # page size is exactly SIZE
    plt.close(fig)
    return {t: {"h": data[t]["h"], "mean_g": data[t]["mean"], "ci95_t_low": data[t]["lo"],
                "ci95_t_high": data[t]["hi"]} for t, _ in TAGS}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--single", action="store_true", help="single-column size")
    ap.add_argument("--dump", type=Path, default=None, help="optional JSON dump of the plotted means and intervals")
    args = ap.parse_args(argv)
    data = {t: load(t) for t, _ in TAGS}
    for line in assertions(data):
        print(line)
    summary = draw(data, args.out, single=args.single)
    print(f"wrote {args.out}")
    if args.dump:
        args.dump.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
