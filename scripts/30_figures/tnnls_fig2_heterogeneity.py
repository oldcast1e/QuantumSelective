"""TNNLS Fig. 2: certified coverage vs. heterogeneity h.

Reads results/cc_e2_heterogeneity_q12.json (read-only) and renders a single
IEEE-column vector PDF comparing the adaptive shot ladder against five fixed
shot budgets. No training/GPU/circuit execution -- plotting only.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results" / "cc_e2_heterogeneity_q12.json"
OUT_DIR = Path(
    r"C:\AIMLAB\publications\TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_\Figure"
)
OUT_PDF = OUT_DIR / "fig2_heterogeneity.pdf"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
    }
)

with open(RESULTS, encoding="utf-8") as f:
    data = json.load(f)

by_h = data["by_h"]
h_vals = sorted((float(h) for h in by_h.keys()))
h_keys = [str(h) if str(h) in by_h else f"{h:.2f}".rstrip("0").rstrip(".") for h in h_vals]
# use the raw string keys in original JSON order mapped by float value
h_keys = sorted(by_h.keys(), key=lambda s: float(s))
h_vals = [float(k) for k in h_keys]

ladder_cov = [by_h[k]["ladder"]["cov"] for k in h_keys]
ladder_shots = [by_h[k]["ladder"]["shots"] for k in h_keys]
mean_margin = [by_h[k]["mean_margin"] for k in h_keys]

fixed_Ms = data["config"]["fixed_Ms"]
fixed_cov = {M: [by_h[k]["fixed"][f"M{M}"]["cov"] for k in h_keys] for M in fixed_Ms}

fig, ax = plt.subplots(figsize=(3.5, 2.5))

ax.plot(
    h_vals,
    ladder_cov,
    color="black",
    linestyle="-",
    marker="o",
    markersize=4,
    linewidth=1.8,
    label="Adaptive ladder",
    zorder=5,
)

styles = ["--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]
markers = ["s", "^", "v", "D", "x"]
grays = ["0.75", "0.6", "0.45", "0.3", "0.15"]
for i, M in enumerate(fixed_Ms):
    ax.plot(
        h_vals,
        fixed_cov[M],
        color=grays[i % len(grays)],
        linestyle=styles[i % len(styles)],
        marker=markers[i % len(markers)],
        markersize=3.5,
        linewidth=1.0,
        label=f"Fixed $M={M}$",
    )

ax.set_xlabel(r"Heterogeneity $h$")
ax.set_ylabel("Certified mean coverage")
ax.set_xlim(-0.03, 1.03)

# Annotation at h=0.70: ladder vs best fixed-at-budget (largest M whose shot
# count does not exceed the ladder's realised shot budget).
h_annot = "0.7"
rec = by_h[h_annot]
ladder_c = rec["ladder"]["cov"]
ladder_s = rec["ladder"]["shots"]
candidates = [
    (int(name[1:]), v["cov"]) for name, v in rec["fixed"].items() if v["shots"] <= ladder_s
]
best_fixed_name, best_fixed_cov = max(candidates, key=lambda t: t[0])

ax.annotate(
    f"ladder {ladder_c:.3f}\n({ladder_s:.0f} shots/instance)",
    xy=(float(h_annot), ladder_c),
    xytext=(float(h_annot) - 0.30, ladder_c + 0.17),
    fontsize=6,
    ha="center",
    arrowprops=dict(arrowstyle="->", lw=0.7, color="black"),
)
ax.annotate(
    f"best fixed-at-budget\n{best_fixed_cov:.3f}",
    xy=(float(h_annot), best_fixed_cov),
    xytext=(float(h_annot) + 0.22, best_fixed_cov - 0.22),
    fontsize=6,
    ha="center",
    arrowprops=dict(arrowstyle="->", lw=0.7, color="0.3"),
)

# Real-dataset markers: linearly interpolate mean_margin(h) to locate the
# h at which Credit Card (0.487) and Spambase (0.439) mean margins occur.
h_sorted = np.array(h_vals)
margin_sorted = np.array(mean_margin)
order = np.argsort(h_sorted)
h_sorted = h_sorted[order]
margin_sorted = margin_sorted[order]
# margin is monotonically decreasing in h -> reverse for np.interp (needs
# increasing x), using margin as x and h as y.
margin_inc = margin_sorted[::-1]
h_inc = h_sorted[::-1]

datasets = {"Credit Card": 0.487, "Spambase": 0.439}
for name, m in datasets.items():
    h_est = float(np.interp(m, margin_inc, h_inc))
    ax.axvline(h_est, color="0.5", linestyle=":", linewidth=0.8, zorder=1)
    ax.text(
        h_est,
        ax.get_ylim()[1] if False else 1.0,
        name,
        rotation=90,
        fontsize=6,
        ha="right",
        va="top",
        color="0.3",
    )

ax.set_ylim(0.0, 1.05)
ax.legend(loc="lower left", frameon=False, ncol=1, handlelength=2.2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
OUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PDF, bbox_inches="tight")
print(f"Saved: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")

print("--- numbers used ---")
print("h grid:", h_vals)
print("ladder_cov:", ladder_cov)
print("ladder_shots:", ladder_shots)
print("mean_margin:", mean_margin)
print(f"h=0.70 ladder cov={ladder_c:.6f} shots={ladder_s:.4f}")
print(f"h=0.70 best fixed-at-budget: M{best_fixed_name} cov={best_fixed_cov:.6f}")
for name, m in datasets.items():
    h_est = float(np.interp(m, margin_inc, h_inc))
    print(f"{name}: mean_margin={m} -> interpolated h={h_est:.4f}")
