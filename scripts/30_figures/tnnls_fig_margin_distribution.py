# -*- coding: utf-8 -*-
"""Margin-distribution figure (single column, three panels): stored results only.

Histogram of the infinite-shot margin Delta(x) = |2 p_1(x) - 1| of the test inputs of the three tasks, pooled
over the 20 main seeds, with the threshold deployed on the joint grid drawn as a vertical line at its median over
the seeds and a band from its smallest to its largest value over the seeds.

Reads ONLY
  results/instances/cc_<tag>_seed<n>.npz   key p_exact_test, exact class probabilities [p_0, p_1] of the test split
  results/cc_s8_fs_levels_<tag>.json       per_seed[n].procedures.<procedure>.by_budget[<budget>].lambda, the
                                           threshold of the configuration deployed for that seed on the joint grid
                                           (default: fs_d54, fixed-sequence testing at delta/3, and B = 256, the
                                           deployment of Table II of the main text)
for the tags q12_ts (Credit card), sb_ts (Spambase) and mg_ts (MAGIC), seeds 0..19. Nothing is certified again.

Assertions (a failure stops the script before anything is written): all 60 instance files exist and their rows
sum to one; the result file is the joint grid (360 configurations, 18 chains, delta 0.1) with the seeds 0..19 and
the procedure level delta/54; every seed is certified and deployed at the budget; the mean of the per-seed test
coverage equals the stored summary mean; if the Table II file of the manuscript is found, its coverage entry of
that task and budget equals the same mean rounded once.

Usage: python scripts/30_figures/tnnls_fig_margin_distribution.py [--out FILE.pdf] [--preview FILE.png|none]
                                                                  [--dump FILE.json] [--results-dir DIR]
                                                                  [--lambda-source table2|ladder]
--out defaults to <AIMLAB_TNNLS_FIG_DIR or the manuscript Figure folder>/fig_margin_distribution.pdf; a file with
another name is never overwritten.

--lambda-source ladder is a comparison variant (never written to the manuscript figure name): the threshold is the
one of the configuration deployed for the ladder on the comparison grid, read from
results/cc_s18_equal_coverage_shots_<tag>.json (per_seed[n].lambda, taken there from S7), the configuration of the
equal-coverage figure and of the unresolved margin mass.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MaxNLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tnnls_fig2_main import BLUE, GRAY, style  # noqa: E402

ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
PUB = ROOT.parents[1] / "publications" / "TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_"
FIG_DIR = Path(os.environ.get("AIMLAB_TNNLS_FIG_DIR", str(PUB / "Figure")))
TABLE_II = Path(os.environ.get("AIMLAB_TNNLS_ASSET_DIR", str(PUB / "work_assets_ts" / "tables"))) / "tab_select_d3_main.tex"
OUT_NAME = "fig_margin_distribution.pdf"
SIZE = (3.5, 1.45)              # inches; one column, set without scaling
FONT = 8.0                      # every text item, the caption size of the manuscript
TAGS = (("q12_ts", "Credit card"), ("sb_ts", "Spambase"), ("mg_ts", "MAGIC"))
SEEDS = list(range(20))
N_TEST = {"q12_ts": 12000, "sb_ts": 1000, "mg_ts": 7520}
LEGEND_LABEL = r"Deployed threshold $\hat\lambda$: median and range over seeds"
LEGEND_LABEL_LADDER = r"Ladder threshold $\hat\lambda$: median and range over seeds"
HIST_FACE = "#c4c4c4"
TOL = 1e-9


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def table_ii_coverage(name: str, budget: str) -> str | None:
    """Coverage entry printed in the main-text Table II for one task and budget, or None if the file is absent."""
    if not TABLE_II.exists():
        return None
    txt = TABLE_II.read_text(encoding="utf-8")
    parts = txt.split(r"\textit{" + name + "}")
    if len(parts) < 2:
        return None
    blk = parts[1].split(r"\multicolumn")[0]
    m = re.search(r"^" + re.escape(budget) + r" & ([\d.]+) &", blk, flags=re.M)
    return m.group(1) if m else None


def load_margins(tag: str, rd: Path) -> list:
    margins = []
    for s in SEEDS:
        p = rd / "instances" / f"cc_{tag}_seed{s}.npz"
        check(p.exists(), f"missing {p}")
        pe = np.load(p)["p_exact_test"]
        check(pe.ndim == 2 and pe.shape == (N_TEST[tag], 2), f"{tag}/{s}: shape {pe.shape}")
        check(float(np.abs(pe.sum(axis=1) - 1.0).max()) < 1e-6, f"{tag}/{s}: rows do not sum to one")
        margins.append(np.abs(2.0 * pe[:, 1] - 1.0))
    return margins


def pack(tag: str, name: str, margins: list, dep: list, printed, mean_cov: float) -> dict:
    per_seed = []
    for s, (m, x) in enumerate(zip(margins, dep)):
        lm = x["lambda"]
        per_seed.append({"seed": s, "policy": x["policy"], "lambda": lm, "dshot": x["dshot"], "test_cov": x["test_cov"],
                         "share_above": float((m > lm).mean()),
                         "share_within_005": float((np.abs(m - lm) <= 0.05).mean()),
                         "share_within_010": float((np.abs(m - lm) <= 0.10).mean())})
    pol = {}
    for x in dep:
        key = "ladder" if x["policy"] == "ladder" else "fixed"
        pol[key] = pol.get(key, 0) + 1
    return {"tag": tag, "name": name, "pooled": np.concatenate(margins), "lam": np.array([x["lambda"] for x in dep], float),
            "per_seed": per_seed, "table_ii_printed": printed, "mean_test_cov": mean_cov, "policy_counts": pol}


def load_ladder(tag: str, name: str, rd: Path) -> dict:
    """Variant: the threshold of the configuration deployed for the ladder on the comparison grid (S18, taken from
    S7), the configuration behind the equal-coverage figure and the unresolved margin mass. 'test_cov' is then the
    stored exact coverage of the ladder at that configuration."""
    s18 = json.loads((rd / f"cc_s18_equal_coverage_shots_{tag}.json").read_text(encoding="utf-8"))
    check(s18["config"]["tag"] == tag and s18["config"]["seeds"] == SEEDS, f"{tag}: S18 tag or seeds")
    rows = s18["per_seed"]
    check([r["seed"] for r in rows] == SEEDS, f"{tag}: S18 per-seed order")
    dep = [{"policy": "ladder", "lambda": r["lambda"], "dshot": r["dshot"], "test_cov": r["c_lad"]} for r in rows]
    mean_cov = float(np.mean([r["c_lad"] for r in rows]))
    check(abs(mean_cov - s18["summary"]["c_lad_mean"]) < TOL, f"{tag}: mean c_lad differs from the stored summary")
    return pack(tag, name, load_margins(tag, rd), dep, None, mean_cov)


def load(tag: str, name: str, rd: Path, procedure: str, budget: str) -> dict:
    d = json.loads((rd / f"cc_s8_fs_levels_{tag}.json").read_text(encoding="utf-8"))
    cfg = d["config"]
    check(cfg["tag"] == tag and cfg["seeds"] == SEEDS, f"{tag}: tag or seeds")
    check(cfg["L_joint"] == 360 and cfg["n_chains"] == 18 and abs(cfg["delta"] - 0.1) < TOL, f"{tag}: not the joint grid")
    rows = d["per_seed"]
    check([r["seed"] for r in rows] == SEEDS, f"{tag}: per-seed order")
    if procedure == "fs_d54":
        check(all(abs(r["procedures"][procedure]["level"] - 0.1 / 54) < 1e-12 for r in rows), f"{tag}: level is not delta/54")
    summ = d["summary"]["procedures"][procedure]
    check(summ["certified_seeds"] == len(SEEDS) and summ["by_budget"][budget]["deployed_seeds"] == len(SEEDS),
          f"{tag}: a seed is not certified or not deployed at B = {budget}")
    dep = [r["procedures"][procedure]["by_budget"][budget] for r in rows]
    # "held" records whether the test risk of the seed is at or below its target; the count of the others is
    # the "> alpha" column of Table II
    check(sum(1 for x in dep if not x["held"]) == summ["by_budget"][budget]["test_risk_above_alpha"],
          f"{tag}: seeds above target differ from the stored summary")
    cov = np.array([x["test_cov"] for x in dep], float)
    check(abs(float(cov.mean()) - summ["by_budget"][budget]["mean_test_cov"]) < TOL,
          f"{tag}: mean per-seed test coverage {cov.mean()} differs from the stored summary")
    printed = table_ii_coverage(name, budget)
    if printed is not None:
        check(f"{cov.mean():.3f}" == printed, f"{tag}: Table II prints {printed}, per-seed mean is {cov.mean():.3f}")
    return pack(tag, name, load_margins(tag, rd), dep, printed, float(cov.mean()))


def numbers(d: dict) -> dict:
    ps = d["per_seed"]
    lam = d["lam"]

    def mean(key):
        return float(np.mean([r[key] for r in ps]))

    return {"n_pooled": int(d["pooled"].size), "n_seeds": len(ps),
            "lambda_median": float(np.median(lam)), "lambda_min": float(lam.min()), "lambda_max": float(lam.max()),
            "lambda_values_sorted": sorted(float(v) for v in lam),
            "policy_counts": d["policy_counts"],
            "share_above_mean": mean("share_above"), "share_within_005_mean": mean("share_within_005"),
            "share_within_010_mean": mean("share_within_010"),
            "margin_mean": float(d["pooled"].mean()), "margin_median": float(np.median(d["pooled"])),
            "mean_test_cov_stored": d["mean_test_cov"], "table_ii_printed": d["table_ii_printed"],
            "max_test_cov_minus_share_above": float(max(r["test_cov"] - r["share_above"] for r in ps))}


def band_of(lam: np.ndarray, band: str) -> tuple[float, float]:
    if band == "iqr":
        q1, q3 = np.percentile(lam, [25, 75])
        return float(q1), float(q3)
    return float(lam.min()), float(lam.max())


def draw(data: dict, out: Path, preview: Path | None, bins: int, legend_label: str = LEGEND_LABEL,
         band: str = "range") -> dict:
    style()
    plt.rcParams.update({"font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT, "xtick.labelsize": FONT,
                         "ytick.labelsize": FONT, "legend.fontsize": FONT})
    fig, axes = plt.subplots(1, 3, figsize=SIZE, sharey=True)
    fig.subplots_adjust(left=0.118, right=0.985, top=0.775, bottom=0.275, wspace=0.10)
    edges = np.linspace(0.0, 1.0, bins + 1)
    for ax, (tag, name) in zip(axes, TAGS):
        d = data[tag]
        ax.hist(d["pooled"], bins=edges, density=True, color=HIST_FACE, edgecolor="none", zorder=1)
        ax.hist(d["pooled"], bins=edges, density=True, histtype="step", color=GRAY, linewidth=0.5, zorder=2)
        lam = d["lam"]
        b0, b1 = band_of(lam, band)
        ax.axvspan(b0, b1, color=BLUE, alpha=0.20, linewidth=0, zorder=3)
        ax.axvline(float(np.median(lam)), color=BLUE, linewidth=1.1, zorder=4)
        ax.set_xlim(0.0, 1.0)
        ax.xaxis.set_major_locator(FixedLocator([0.0, 0.5, 1.0]))
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.xaxis.set_minor_locator(FixedLocator([0.25, 0.75]))
        ax.tick_params(axis="x", which="minor", length=1.5, width=0.4)
        ax.set_title(name, pad=2.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    axes[0].set_ylim(bottom=0.0)
    axes[0].set_ylabel("Density", labelpad=2.0)
    axes[1].set_xlabel(r"Infinite-shot margin $\Delta(\mathbf{x})$", labelpad=1.5)
    handle = (Patch(facecolor=BLUE, alpha=0.20, linewidth=0), Line2D([], [], color=BLUE, linewidth=1.1))
    from matplotlib.legend_handler import HandlerTuple
    leg = fig.legend(handles=[handle], labels=[legend_label], loc="upper center", frameon=False, handlelength=1.6,
                     handletextpad=0.5, bbox_to_anchor=(0.552, 1.015), borderaxespad=0.0, fontsize=FONT,
                     handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)})
    fig.canvas.draw()
    check([t.get_text() for t in leg.get_texts()] == [legend_label], "legend entry")
    # nothing may leave the page: every text item and the legend lie inside the figure
    rend = fig.canvas.get_renderer()
    fw, fh = fig.get_size_inches() * fig.dpi
    for t in list(fig.findobj(matplotlib.text.Text)):
        if not t.get_text().strip() or not t.get_visible():
            continue
        bb = t.get_window_extent(rend)
        check(bb.x0 >= -0.5 and bb.y0 >= -0.5 and bb.x1 <= fw + 0.5 and bb.y1 <= fh + 0.5,
              f"text '{t.get_text()}' leaves the page: {bb}")
    sizes = sorted({round(t.get_fontsize(), 2) for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()})
    check(min(sizes) >= 8.0, f"a text item is smaller than 8 pt: {sizes}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)                      # page size is exactly SIZE
    if preview is not None:
        preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview, dpi=400)
    plt.close(fig)
    return {"size_in": list(SIZE), "font_sizes_pt": sizes, "bins": bins}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=FIG_DIR / OUT_NAME)
    ap.add_argument("--preview", type=str, default="none", help="PNG preview path ('none' to skip)")
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    ap.add_argument("--dump", type=Path, default=None, help="optional JSON dump of the numbers behind the figure")
    ap.add_argument("--procedure", default="fs_d54")
    ap.add_argument("--budget", default="256")
    ap.add_argument("--bins", type=int, default=40)
    ap.add_argument("--lambda-source", choices=("table2", "ladder"), default="table2",
                    help="table2: threshold deployed on the joint grid (procedure and budget above, Table II); "
                         "ladder: threshold of the configuration deployed for the ladder (S18, comparison grid)")
    ap.add_argument("--band", choices=("range", "iqr"), default="range",
                    help="band around the median threshold: smallest to largest value over the seeds (default), or "
                         "the quartiles (comparison variant, never written to the manuscript figure name)")
    args = ap.parse_args(argv)
    if args.out.exists() and args.out.name != OUT_NAME:
        raise SystemExit(f"REFUSED: {args.out} exists and is not {OUT_NAME}; existing figure files are never overwritten")
    if args.lambda_source == "ladder":
        check(args.out.name != OUT_NAME, "the ladder variant is not written to the manuscript figure name")
        data = {t: load_ladder(t, n, args.results_dir) for t, n in TAGS}
        label = LEGEND_LABEL_LADDER
    else:
        data = {t: load(t, n, args.results_dir, args.procedure, args.budget) for t, n in TAGS}
        label = LEGEND_LABEL
    if args.band == "iqr":
        check(args.out.name != OUT_NAME, "the quartile-band variant is not written to the manuscript figure name")
        label = label.replace("median and range", "median and quartiles")
    preview = None if args.preview.lower() == "none" else Path(args.preview)
    info = draw(data, args.out, preview, args.bins, label, args.band)
    rep = {"lambda_source": args.lambda_source, "procedure": args.procedure, "budget": args.budget, "figure": info,
           "tasks": {t: numbers(data[t]) for t, _ in TAGS},
           "per_seed": {t: data[t]["per_seed"] for t, _ in TAGS}}
    sys.stdout.reconfigure(encoding="utf-8")
    for t, n in TAGS:
        r = rep["tasks"][t]
        print(f"{n}: pooled n {r['n_pooled']}, lambda median {r['lambda_median']:.4f} [{r['lambda_min']:.4f}, {r['lambda_max']:.4f}], "
              f"policies {r['policy_counts']}, above {r['share_above_mean']:.4f}, within 0.05 {r['share_within_005_mean']:.4f}, "
              f"within 0.10 {r['share_within_010_mean']:.4f}, margin mean {r['margin_mean']:.4f} median {r['margin_median']:.4f}, "
              f"test cov {r['mean_test_cov_stored']:.4f} (Table II {r['table_ii_printed']}), "
              f"max(test cov - share above) {r['max_test_cov_minus_share_above']:+.4f}")
    print(f"wrote {args.out}" + (f" and {preview}" if preview else ""), "| fonts", info["font_sizes_pt"])
    if args.dump:
        args.dump.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
