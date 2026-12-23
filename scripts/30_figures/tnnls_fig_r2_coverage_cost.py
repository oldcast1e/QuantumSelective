# -*- coding: utf-8 -*-
"""Certified test coverage against mean test shots for the policy families certified separately on the comparison grid.

Reads (read-only) results/cc_s11_fine_fixed_<tag>.json (nine fixed budgets and the CP ladder of the paper),
results/cc_s10_vq_ladder_<tag>.json (validation-quantile ladder, CP ladder on the same four stages, CP ladder of the
paper) and, for the fresh seeds only, the stored results/cc_s6_early_deferral_<tag>.json (policy C, the
constant-level early-deferral variant; its main-seed values are exploratory and are not drawn).

Two panels (credit card, Spambase) in one figure of one text column (8.8 cm) for each seed set:
  fig_r2_coverage_cost_main.pdf    main seeds   (q12_ts, sb_ts)
  fig_r2_coverage_cost_fresh.pdf   fresh seeds  (q12_ts_cf, sb_ts_cf), with policy C
Markers are means over the certified seeds; error bars are 95% t intervals over the seeds. No new computation:
the per-seed records of the result files are averaged, and the means are checked against the stored summaries.

Usage: python scripts/30_figures/tnnls_fig_r2_coverage_cost.py [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
DEFAULT_OUT = (ROOT.parents[1] / "publications" / "TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_"
               / "supplement" / "r2_tables")
FIXED = [64, 96, 128, 192, 256, 384, 512, 768, 1024]
COL_W_IN = 8.8 / 2.54


def load(name: str) -> dict:
    raw = (RESULTS / name).read_bytes()
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        txt = raw.decode("cp949", errors="replace")
    return json.loads(txt)


def tstats(x) -> dict:
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    h = float(stats.t.ppf(0.975, n - 1)) * float(x.std(ddof=1)) / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": m, "half": h}


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def collect(tag: str, with_c: bool) -> dict:
    """Per-family arrays (certified seeds) and the consistency checks against the stored summaries."""
    s11 = load(f"cc_s11_fine_fixed_{tag}.json")
    s10 = load(f"cc_s10_vq_ladder_{tag}.json")
    fam: dict[str, dict] = {}
    # nine fixed budgets (S11)
    for M in FIXED:
        recs = [ps["fixed9"][str(M)] for ps in s11["per_seed"]]
        c = [r["test_cov"] for r in recs if r["certified"]]
        fam[f"M{M}"] = {"cov": c, "shots": [float(M)] * len(c), "n_seeds": len(recs)}
    # CP ladder of the paper from S11 and from S10: they must be identical seed by seed
    lad11 = [ps["ladder"] for ps in s11["per_seed"]]
    cpm10 = [ps["families"]["CPM"] for ps in s10["per_seed"]]
    assert len(lad11) == len(cpm10)
    for a, b in zip(lad11, cpm10):
        assert a["certified"] == b["certified"] and close(a["test_cov"], b["test_cov"]) and \
            close(a["test_shots"], b["test_shots"]), "S11 and S10 disagree on the CP ladder of the paper"
    fam["CPM"] = {"cov": [r["test_cov"] for r in lad11 if r["certified"]],
                  "shots": [r["test_shots"] for r in lad11 if r["certified"]], "n_seeds": len(lad11)}
    for key in ("VQ", "CP4"):
        recs = [ps["families"][key] for ps in s10["per_seed"]]
        fam[key] = {"cov": [r["test_cov"] for r in recs if r["certified"]],
                    "shots": [r["test_shots"] for r in recs if r["certified"]], "n_seeds": len(recs)}
    if with_c:
        s6 = load(f"cc_s6_early_deferral_{tag}.json")
        recs = [ps["policies"]["C"] for ps in s6["per_seed"]]
        fam["C"] = {"cov": [r["test_cov"] for r in recs if r["certified"]],
                    "shots": [r["test_shots"] for r in recs if r["certified"]], "n_seeds": len(recs)}
        stored = s6["summary"]["policies"]["C"]
        assert close(float(np.mean(fam["C"]["cov"])), stored["mean_test_cov_certified"]), "policy C mean coverage"
        assert close(float(np.mean(fam["C"]["shots"])), stored["mean_test_shots_certified"]), "policy C mean shots"
    # checks against the stored summaries
    for key in ("VQ", "CP4", "CPM"):
        st = s10["summary"]["families"][key]
        assert close(float(np.mean(fam[key]["cov"])), st["test_cov_certified"]["mean"]), f"{tag} {key}: coverage"
        assert close(float(np.mean(fam[key]["shots"])), st["test_shots_certified"]["mean"]), f"{tag} {key}: shots"
    assert close(float(np.mean(fam["CPM"]["shots"])), s11["summary"]["ladder"]["mean_test_shots"]), f"{tag}: S11 shots"
    for key in fam:
        fam[key]["stat_cov"] = tstats(fam[key]["cov"])
        fam[key]["stat_shots"] = tstats(fam[key]["shots"]) if not key.startswith("M") else \
            {"n": len(fam[key]["shots"]), "mean": float(fam[key]["shots"][0]), "half": 0.0}
    return fam


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    })


FAMILY_STYLE = {
    "CPM": dict(color="#D55E00", marker="D", ms=4.2, label="CP ladder of the paper"),
    "VQ": dict(color="#0072B2", marker="^", ms=4.6, label="Validation-quantile ladder"),
    "CP4": dict(color="#009E73", marker="s", ms=3.8, label="CP ladder, same four stages"),
    "C": dict(color="#8E3B8E", marker="v", ms=4.6, label="Constant-level early deferral"),
}


def draw(version: str, tags: list[str], out: Path) -> dict:
    style()
    with_c = version == "fresh"
    data = {t: collect(t, with_c) for t in tags}
    names = {"q12": "Credit card", "sb": "Spambase"}
    lab_order = ["fixed", "CPM", "VQ", "CP4"] + (["C"] if with_c else [])
    n_rows = len(lab_order)
    # explicit layout in inches: the figure is one text column wide (8.8 cm)
    ax_h, ax_gap, x_below, top = 1.70, 0.62, 0.46, 0.06
    leg_h = 0.145 * n_rows + 0.04
    left, right = 0.64, 0.08
    fig_h = top + ax_h + ax_gap + ax_h + x_below + leg_h
    fig = plt.figure(figsize=(COL_W_IN, fig_h))
    w = (COL_W_IN - left - right) / COL_W_IN
    axes = [fig.add_axes([left / COL_W_IN, (leg_h + x_below + ax_h + ax_gap) / fig_h, w, ax_h / fig_h]),
            fig.add_axes([left / COL_W_IN, (leg_h + x_below) / fig_h, w, ax_h / fig_h])]
    summary = {}
    for ax, tag, letter in zip(axes, tags, "ab"):
        fam = data[tag]
        ds = names[tag.split("_")[0]]
        n_seeds = fam["CPM"]["stat_cov"]["n"]
        xs = np.array(FIXED, float)
        ym = np.array([fam[f"M{M}"]["stat_cov"]["mean"] for M in FIXED])
        yh = np.array([fam[f"M{M}"]["stat_cov"]["half"] for M in FIXED])
        for M in FIXED:
            assert fam[f"M{M}"]["stat_cov"]["n"] == fam[f"M{M}"]["n_seeds"],                 "a fixed-budget family is not certified in every seed"
        ax.errorbar(xs, ym, yerr=yh, color="#222222", marker="o", ms=3.4, lw=0.9, elinewidth=0.6, capsize=1.6,
                    capthick=0.6, zorder=2)
        for key in ["CPM", "CP4", "VQ"] + (["C"] if with_c else []):
            st = FAMILY_STYLE[key]
            sx, sc = fam[key]["stat_shots"], fam[key]["stat_cov"]
            ax.errorbar([sx["mean"]], [sc["mean"]], xerr=[sx["half"]], yerr=[sc["half"]], fmt=st["marker"],
                        color=st["color"], mfc=st["color"], mec="white", mew=0.4, ms=st["ms"], elinewidth=0.7,
                        capsize=1.6, capthick=0.6, linestyle="none", zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(55, 1350)
        ax.xaxis.set_major_locator(FixedLocator([64, 128, 256, 512, 1024]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("Certified test coverage")
        ax.set_xlabel("Mean test shots per input")
        ax.grid(True, which="major", color="#DDDDDD", lw=0.4)
        ax.text(0.985, 0.04, f"({letter}) {ds}, {n_seeds} seeds", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8)
        summary[tag] = {k: {"n": v["stat_cov"]["n"], "cov_mean": v["stat_cov"]["mean"],
                            "cov_half": v["stat_cov"]["half"], "shots_mean": v["stat_shots"]["mean"],
                            "shots_half": v["stat_shots"]["half"]} for k, v in fam.items()}
    handles = [Line2D([0], [0], color="#222222", marker="o", ms=3.4, lw=0.9)]
    labels = ["Fixed budgets (nine)"]
    for k in lab_order[1:]:
        st = FAMILY_STYLE[k]
        handles.append(Line2D([0], [0], color=st["color"], marker=st["marker"], ms=st["ms"], lw=0,
                              mec="white", mew=0.4))
        labels.append(st["label"])
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1, frameon=False,
               handlelength=1.6, handletextpad=0.5, labelspacing=0.2, borderaxespad=0.0)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fig_r2_coverage_cost_{version}.pdf"
    fig.savefig(path, format="pdf")
    plt.close(fig)
    return {"file": path.name, "tags": tags, "families": summary}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.environ.get("QS_R2_SUPP_OUT", str(DEFAULT_OUT)))
    args = ap.parse_args()
    out = Path(args.out)
    res = {"main": draw("main", ["q12_ts", "sb_ts"], out), "fresh": draw("fresh", ["q12_ts_cf", "sb_ts_cf"], out)}
    (out / "fig_r2_coverage_cost_values.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print("wrote", ", ".join(v["file"] for v in res.values()), "to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
