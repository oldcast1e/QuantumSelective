"""TNNLS Fig. 3: certified coverage/risk under depolarizing drift.

Reads results/cc_e3_drift_q12.json (read-only) and renders a single
IEEE-column vector PDF with two stacked panels: (a) mean certified coverage
vs. drift strength eps, (b) mean selective test risk vs. eps with the mean
certified level alpha-bar overlaid. No training/GPU/circuit execution.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results" / "cc_e3_drift_q12.json"
OUT_DIR = Path(
    r"C:\AIMLAB\publications\TNNLS_INIT_2027__Heonseong_Lee__Emily_Jimin_roh_\Figure"
)
OUT_PDF = OUT_DIR / "fig3_drift.pdf"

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

by_eps = data["by_eps"]
eps_keys = sorted(by_eps.keys(), key=lambda s: float(s))
eps_vals = [float(k) for k in eps_keys]

mean_cov = [by_eps[k]["mean_cov"] for k in eps_keys]
mean_risk = [by_eps[k]["mean_risk"] for k in eps_keys]
violations = [by_eps[k]["violations"] for k in eps_keys]
mean_alpha = [
    sum(row["alpha"] for row in by_eps[k]["rows"]) / len(by_eps[k]["rows"])
    for k in eps_keys
]
total_violations = sum(violations)
alpha_bar = sum(mean_alpha) / len(mean_alpha)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 2.6), sharex=True)

ax1.plot(
    eps_vals,
    mean_cov,
    color="black",
    linestyle="-",
    marker="o",
    markersize=4,
    linewidth=1.5,
)
ax1.set_ylabel("Mean coverage")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.text(0.02, 0.92, "(a)", transform=ax1.transAxes, fontsize=7, fontweight="bold")

ax2.plot(
    eps_vals,
    mean_risk,
    color="black",
    linestyle="-",
    marker="s",
    markersize=4,
    linewidth=1.5,
    label="Mean test risk",
)
ax2.axhline(
    alpha_bar,
    color="0.4",
    linestyle="--",
    linewidth=1.0,
    label=r"mean certified level $\bar{\alpha}$",
)
ax2.set_xlabel(r"Drift strength $\varepsilon$")
ax2.set_ylabel("Selective risk")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="upper left", frameon=False, handlelength=2.2)
ax2.text(0.02, 0.92, "(b)", transform=ax2.transAxes, fontsize=7, fontweight="bold")
ax2.annotate(
    f"{total_violations} violations across all $\\varepsilon$",
    xy=(eps_vals[len(eps_vals) // 2], mean_risk[len(eps_vals) // 2]),
    xytext=(0.5, 0.35),
    textcoords="axes fraction",
    fontsize=6,
    ha="center",
    arrowprops=dict(arrowstyle="->", lw=0.6, color="0.3"),
)

fig.tight_layout()
OUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PDF, bbox_inches="tight")
print(f"Saved: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")

print("--- numbers used ---")
print("eps grid:", eps_vals)
print("mean_cov:", mean_cov)
print("mean_risk:", mean_risk)
print("violations per eps:", violations, "total:", total_violations)
print("mean_alpha per eps:", mean_alpha)
print("alpha_bar (overall mean):", alpha_bar)
