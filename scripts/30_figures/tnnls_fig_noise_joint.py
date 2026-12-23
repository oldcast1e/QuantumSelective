# -*- coding: utf-8 -*-
"""Readout-noise figure for the main text (single column): stored results only, no new computation.

Source: results/cc_s16_noise_joint_<tag>.json (S16, joint grid L=360, fixed-sequence testing delta/18 per chain and
Bonferroni delta/360, budgets B in {256, 1024}, seeds 0..19, three shot redraws per seed) for the main
classifiers q12_ts (credit card) and sb_ts (Spambase) in all 29 settings (noiseless N0 and 28 noisy ones) and for
the reference circuits q12 and sb in N0 and in the twofold drift of the largest error pair only.

y = number of seeds (of 20) with at least one deployment whose test selective risk exceeds its target at that
budget (summary.<setting>.<procedure>.<B>.n_seeds_with_exceedance, re-counted here from the per-run `exceed` flags
of rows.<setting>). x = the 29 settings, grouped as N0 | N1 (4 error pairs) | N2 for kappa = 0.5, 1, 2 (4 pairs
each) | N3 for c_v = 0.25, 0.5, 1 (4 pairs each); inside every group the error pairs
(mu01, mu10) = (0.005, 0.02), (0.01, 0.05), (0.02, 0.05), (0.02, 0.10) in this order, so the last slot of the
N2 kappa = 2 group is the twofold drift of the largest error pair.

Series: main classifier under fixed-sequence testing (blue circles; filled B = 1024, open ring B = 256), the
reference circuit under fixed-sequence testing (purple squares, N0 and the drift setting only; same fill rule),
and the main classifier under Bonferroni (gray triangles; filled B = 1024, open B = 256).

The plotted counts are asserted against the numbers of sec_eval.tex ('Readout Noise'); a failing assertion stops
the script before anything is written.

Usage: python scripts/30_figures/tnnls_fig_noise_joint.py [--out FILE.pdf]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tnnls_fig2_main import BLUE, GRAY, PURPLE, style  # noqa: E402

ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
MANUSCRIPT = Path(os.environ.get(
    "TNNLS_MANUSCRIPT_DIR",
    str(ROOT.parents[1] / "publications" / "TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_")))
DEFAULT_OUT = MANUSCRIPT / "Figure" / "fig4_noise.pdf"
SIZE = (3.45, 1.45)
BUDGETS = (256, 1024)
DRIFT = "N2_mu0.02_0.1_k2.0"
MAIN = (("q12_ts", "(a) Credit card"), ("sb_ts", "(b) Spambase"))
REF = {"q12_ts": "q12", "sb_ts": "sb"}


def load(tag: str) -> dict:
    return json.loads((RESULTS / f"cc_s16_noise_joint_{tag}.json").read_text(encoding="utf-8"))


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def counts(d: dict) -> dict:
    """{(setting, procedure, B): seeds above target}, taken from the summary and re-counted from the rows."""
    cfg = d["config"]
    check(cfg["seeds"] == list(range(20)) and cfg["n_reps"] == 3 and cfg["budgets"] == list(BUDGETS),
          f"{cfg['tag']}: seeds, repetitions or budgets differ from the figure caption")
    out = {}
    for setting in cfg["settings"]:
        for proc in ("fixed_sequence", "bonferroni"):
            for B in BUDGETS:
                s = d["summary"][setting][proc][str(B)]
                recount = {r["seed"] for r in d["rows"][setting]
                           if (r[proc]["by_budget"].get(str(B)) or {}).get("exceed")}
                check(len(recount) == s["n_seeds_with_exceedance"] and sorted(recount) == s["seeds_with_exceedance"],
                      f"{cfg['tag']}/{setting}/{proc}/B{B}: re-count of seeds above target differs from the summary")
                out[(setting, proc, B)] = s["n_seeds_with_exceedance"]
    return out


def layout(cfg: dict):
    """Slot of every setting on the x axis, the groups and their labels."""
    pairs = [tuple(p) for p in cfg["mu_pairs"]]
    kappas, cvs = cfg["kappas"], cfg["cvs"]

    def find(model: str, pair, par=None) -> str:
        """The stored setting name with this model, error pair and parameter (names are matched numerically)."""
        for s in cfg["settings"]:
            parts = s.split("_")
            if parts[0] != model or len(parts) < 3:
                continue
            if (float(parts[1][2:]), float(parts[2])) != pair:
                continue
            if par is None and len(parts) == 3:
                return s
            if par is not None and len(parts) == 4 and float(parts[3][1:]) == par:
                return s
        raise KeyError((model, pair, par))

    groups = [("N0", ["N0"])]
    groups.append(("N1", [find("N1", p) for p in pairs]))
    groups += [(f"{k:g}", [find("N2", p, k) for p in pairs]) for k in kappas]
    groups += [(f"{c:g}", [find("N3", p, c) for p in pairs]) for c in cvs]
    flat = [s for _, ss in groups for s in ss]
    check(sorted(flat) == sorted(cfg["settings"]), "setting names built from the config differ from the stored list")
    x, pos, centres, cur = {}, 0.0, [], 0.0
    gap = [0.0, 1.9, 1.1, 0.55, 0.55, 1.1, 0.55, 0.55]          # extra space before each group
    for (lab, ss), g in zip(groups, gap):
        cur += g
        xs = []
        for s in ss:
            x[s] = cur
            xs.append(cur)
            cur += 1.0
        centres.append((lab, sum(xs) / len(xs), xs[0], xs[-1]))
    return x, centres, cur


def assertions(cnt: dict, ref: dict) -> list[str]:
    log = []

    def eq(label, got, want):
        check(got == want, f"{label}: plotted {got!r}, text {want!r}")
        log.append(f"ok  {label}: {got}")

    q = {k[0:3]: v for k, v in cnt["q12_ts"].items()}
    s = {k[0:3]: v for k, v in cnt["sb_ts"].items()}
    noisy_q = sorted({k[0] for k in q if k[0] != "N0"})
    noisy_s = sorted({k[0] for k in s if k[0] != "N0"})
    eq("noisy settings", (len(noisy_q), len(noisy_s)), (28, 28))
    # credit card, fixed sequence
    eq("credit card, N0, fixed sequence, B=256/1024", (q[("N0", "fixed_sequence", 256)], q[("N0", "fixed_sequence", 1024)]), (0, 0))
    none_q = [t for t in noisy_q if t != DRIFT and all(q[(t, "fixed_sequence", B)] == 0 for B in BUDGETS)]
    eq("credit card: noisy settings with no seed above target (both budgets), of 28", len(none_q), 27)
    eq("credit card, twofold drift of the largest pair, B=256/1024",
       (q[(DRIFT, "fixed_sequence", 256)], q[(DRIFT, "fixed_sequence", 1024)]), (0, 1))
    # Spambase, fixed sequence
    eq("Spambase, N0, fixed sequence, B=256/1024", (s[("N0", "fixed_sequence", 256)], s[("N0", "fixed_sequence", 1024)]), (2, 2))
    two_or_three = [t for t in noisy_s if t != DRIFT and all(s[(t, "fixed_sequence", B)] in (2, 3) for B in BUDGETS)]
    eq("Spambase: noisy settings with 2 or 3 seeds above target (both budgets), of 28", len(two_or_three), 27)
    eq("Spambase, twofold drift of the largest pair, B=256/1024",
       (s[(DRIFT, "fixed_sequence", 256)], s[(DRIFT, "fixed_sequence", 1024)]), (5, 5))
    # Spambase, Bonferroni
    eq("Spambase, N0, Bonferroni, B=256/1024", (s[("N0", "bonferroni", 256)], s[("N0", "bonferroni", 1024)]), (1, 1))
    bf = [s[(t, "bonferroni", B)] for t in noisy_s for B in BUDGETS]
    eq("Spambase, Bonferroni with noise: min/max over 28 settings and both budgets", (min(bf), max(bf)), (0, 2))
    for B in BUDGETS:
        every = ["N0"] + noisy_s
        lower = [t for t in every if s[(t, "bonferroni", B)] < s[(t, "fixed_sequence", B)]]
        equal = [t for t in every if s[(t, "bonferroni", B)] == s[(t, "fixed_sequence", B)]]
        higher = [t for t in every if s[(t, "bonferroni", B)] > s[(t, "fixed_sequence", B)]]
        eq(f"Spambase, Bonferroni below / equal / above fixed sequence, B={B}, of 29 settings",
           (len(lower), len(equal), len(higher)), (29, 0, 0) if B == 256 else (27, 2, 0))
    eq("credit card, Bonferroni: seeds above target in any setting and budget",
       max(v for (t, p, B), v in q.items() if p == "bonferroni"), 0)
    # reference circuits
    eq("credit card reference circuit, N0, fixed sequence", tuple(ref["q12"][("N0", "fixed_sequence", B)] for B in BUDGETS), (0, 0))
    eq("credit card reference circuit, drift, fixed sequence, B=256/1024", tuple(ref["q12"][(DRIFT, "fixed_sequence", B)] for B in BUDGETS), (15, 16))
    eq("Spambase reference circuit, N0, fixed sequence", tuple(ref["sb"][("N0", "fixed_sequence", B)] for B in BUDGETS), (0, 0))
    eq("Spambase reference circuit, drift, fixed sequence, B=256/1024", tuple(ref["sb"][(DRIFT, "fixed_sequence", B)] for B in BUDGETS), (12, 10))
    return log


def draw(cnt: dict, ref: dict, out: Path) -> dict:
    style()
    cfg = load("q12_ts")["config"]
    x, centres, xmax = layout(cfg)
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True)
    fig.subplots_adjust(left=0.118, right=0.995, top=0.855, bottom=0.265, wspace=0.05)
    plotted = {}
    ring, dot = 4.3, 2.5
    bf_dx, ref_dx = 0.38, 0.8                       # horizontal dodge of the Bonferroni and reference markers (slots)
    for ax, (tag, lab) in zip(axes, MAIN):
        c = cnt[tag]
        sets = cfg["settings"]
        xs = [x[s] for s in sets]
        # Bonferroni, B = 1024 only (gray triangles); B = 256 is in the same 0..2 range (asserted, not drawn)
        yb = [c[(s, "bonferroni", 1024)] for s in sets]
        ax.plot([v + bf_dx for v in xs], yb, ls="none", marker="^", ms=dot + 0.4, mfc=GRAY, mec=GRAY, mew=0.0, zorder=3)
        plotted[(tag, "bonferroni", 1024)] = dict(zip(sets, yb))
        # fixed-sequence testing, main classifier (blue circles): open ring B = 256, filled B = 1024
        for B, filled in ((256, False), (1024, True)):
            y = [c[(s, "fixed_sequence", B)] for s in sets]
            if filled:
                ax.plot(xs, y, ls="none", marker="o", ms=dot, mfc=BLUE, mec=BLUE, mew=0.0, zorder=5)
            else:
                ax.plot(xs, y, ls="none", marker="o", ms=ring, mfc="none", mec=BLUE, mew=0.6, zorder=4)
            plotted[(tag, "fixed_sequence", B)] = dict(zip(sets, y))
        # fixed-sequence testing, reference circuit (purple squares), N0 and the drift setting only
        r = ref[REF[tag]]
        rs = ["N0", DRIFT]
        for B, filled in ((256, False), (1024, True)):
            y = [r[(s, "fixed_sequence", B)] for s in rs]
            if filled:
                ax.plot([x[s] + ref_dx for s in rs], y, ls="none", marker="s", ms=dot + 0.1, mfc=PURPLE, mec=PURPLE,
                        mew=0.0, zorder=6)
            else:
                ax.plot([x[s] + ref_dx for s in rs], y, ls="none", marker="s", ms=ring - 0.3, mfc="none", mec=PURPLE,
                        mew=0.6, zorder=6)
            plotted[(REF[tag], "fixed_sequence", B)] = dict(zip(rs, y))
        # printed counts (B = 256, B = 1024) at the drift setting
        xd = x[DRIFT]
        r256, r1024 = r[(DRIFT, "fixed_sequence", 256)], r[(DRIFT, "fixed_sequence", 1024)]
        ax.annotate(f"{r256}, {r1024}", (xd + ref_dx, (r256 + r1024) / 2), xytext=(4.5, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.5, color=PURPLE)
        m256, m1024 = c[(DRIFT, "fixed_sequence", 256)], c[(DRIFT, "fixed_sequence", 1024)]
        ax.annotate(f"{m256}, {m1024}" if m256 != m1024 else f"{m1024}", (xd, max(m256, m1024)),
                    xytext=(-3.5, 2.5), textcoords="offset points", ha="right", va="bottom", fontsize=7.5, color=BLUE)
        ax.text(0.03, 0.965, lab, transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold")
        # group tick labels
        ax.set_xticks([cx for _, cx, _, _ in centres])
        ax.set_xticklabels(["N0", "N1"] + [t for t, *_ in centres[2:]])
        ax.tick_params(axis="x", length=2, pad=1.5)
        ax.set_xlim(-0.9, xmax - 0.1)
        ax.set_ylim(-1.0, 18.5)
        ax.set_yticks([0, 5, 10, 15])
        ax.grid(axis="y", color="#dddddd", lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        # second tick row: the parameter that the three groups vary
        for name, lo, hi in (("N2, $\\kappa$", centres[2][2], centres[4][3]),
                             ("N3, $c_{\\rm v}$", centres[5][2], centres[7][3])):
            ax.annotate("", xy=(lo - 0.3, -0.215), xytext=(hi + 0.3, -0.215), xycoords=("data", "axes fraction"),
                        textcoords=("data", "axes fraction"), arrowprops=dict(arrowstyle="-", lw=0.5, color="0.35"),
                        annotation_clip=False)
            ax.text((lo + hi) / 2, -0.235, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=7.5, clip_on=False)
    axes[0].set_ylabel("Seeds above target", labelpad=1.5)

    def pair(marker, color, msf, mso):
        a = Line2D([], [], ls="none", marker=marker, ms=msf, mfc=color, mec=color, mew=0.0)
        b = Line2D([], [], ls="none", marker=marker, ms=mso, mfc="none", mec=color, mew=0.6)
        return (a, b)
    bf = Line2D([], [], ls="none", marker="^", ms=dot + 0.4, mfc=GRAY, mec=GRAY, mew=0.0)
    handles = [pair("o", BLUE, dot, ring), pair("s", PURPLE, dot + 0.1, ring - 0.3), bf]
    labels = ["Main, FS", "Reference, FS", "Main, Bonferroni"]
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)}, loc="upper center",
               bbox_to_anchor=(0.55, 1.02), ncol=3, frameon=False, handlelength=1.5, columnspacing=1.0,
               handletextpad=0.4, borderaxespad=0.0, fontsize=7.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)                 # no bbox_inches="tight": the page size is exactly SIZE
    plt.close(fig)
    return plotted


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--dump", type=Path, default=None, help="optional JSON dump of every plotted count")
    args = ap.parse_args(argv)
    cnt = {tag: counts(load(tag)) for tag, _ in MAIN}
    ref = {t: counts(load(t)) for t in ("q12", "sb")}
    for line in assertions(cnt, ref):
        print(line)
    plotted = draw(cnt, ref, args.out)
    print(f"wrote {args.out}")
    if args.dump:
        args.dump.write_text(json.dumps({"|".join(map(str, k)): v for k, v in plotted.items()}, indent=1),
                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
