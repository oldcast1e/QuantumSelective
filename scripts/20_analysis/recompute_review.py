"""Re-analysis demanded by the independent review of the ICOIN 2027 QML workshop manuscript.

Three corrections, all of them pure re-aggregation of result JSONs that already exist (no new
quantum execution is required here):

  (A)  Table VII selection rows.  The manuscript picked the "best ECE" and "best AUROC" settings
       as the single extreme RUN among the 144 runs (48 settings x 3 seeds), i.e. a one-seed
       extreme.  Here the 48 settings are aggregated over their 3 seeds first and the selection is
       made on the 3-seed MEAN, separately for (i) lowest ECE, (ii) highest margin AUROC and
       (iii) highest c*.  The three criteria are allowed to point at three different settings; if
       they do, that is reported as-is.  The old single-run extremes are also recorded so that the
       size of the cherry-pick is documented rather than quietly dropped.

  (D)  Spearman rank correlations over the 144 rows for (ECE, accuracy), (ECE, margin AUROC) and
       (ECE, c*) -- the manuscript attributed the ECE-c* value to the ECE-AUROC pair.  In addition
       the reviewer's arithmetic objection is tested directly: under this read-out ECE is claimed
       to be essentially the affine image  accuracy - mean_confidence, which would make the
       "dissociation" partly an artifact.  Reported as max |ECE - (acc - conf)|, the Pearson
       correlation of the two, and the least-squares fit of ECE on accuracy alone.

  (E)  Resolution-control table.  The caption quoted ONE margin AUROC (0.807) although every R
       setting draws its own shot record and therefore has its own margin AUROC.  All six are
       reported per R, together with the matched R = 32 comparison.

Usage:
  python scripts/20_analysis/recompute_review.py
Outputs:
  results/review_recompute.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "10_experiments"))
import sqa_core as S

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"

METRICS = ("accuracy_val", "mean_confidence_val", "confidence_minus_accuracy", "ece_val",
           "brier_val", "auroc_margin", "separation_margin", "c_star_vs_logreg")


def ms(vals):
    """Mean / sample std / min / max, identical convention to scripts/20_analysis/aggregate.py."""
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))],
                   dtype=float)
    if len(v) == 0:
        return None
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def setting_label(s):
    sh = "analytic" if s["shots"] == 0 else str(s["shots"])
    return f"L={s['n_layers']}, p={s['depolarizing']}, {sh}"


# --------------------------------------------------------------------------------------
# (A) correct 3-seed aggregation of the 48 calibration settings
# --------------------------------------------------------------------------------------
def calibration_settings(rows):
    keys = sorted({(r["n_layers"], r["depolarizing"], r["shots"]) for r in rows})
    out = []
    for L, dp, sh in keys:
        sub = [r for r in rows if (r["n_layers"], r["depolarizing"], r["shots"]) == (L, dp, sh)]
        rec = {"n_layers": L, "depolarizing": dp, "shots": sh, "n_params": sub[0]["n_params"],
               "n_seeds": len(sub), "seeds": sorted(r["seed"] for r in sub)}
        for m in METRICS:
            rec[m] = ms([r[m] for r in sub])
        out.append(rec)
    return out


def selection(settings, rows):
    """Selection on the 3-seed mean, plus the single-run extremes the manuscript used."""
    by_ece = sorted(settings, key=lambda s: s["ece_val"]["mean"])
    by_auroc = sorted(settings, key=lambda s: -s["auroc_margin"]["mean"])
    by_cstar = sorted(settings, key=lambda s: -s["c_star_vs_logreg"]["mean"])

    def ties(ranked, metric, sign):
        top = sign * ranked[0][metric]["mean"]
        return [setting_label(s) for s in ranked if abs(sign * s[metric]["mean"] - top) < 5e-4]

    sel = {
        "lowest_ece_3seed_mean": {"setting": by_ece[0], "ties_within_0.0005": ties(by_ece, "ece_val", 1),
                                  "runner_up": setting_label(by_ece[1]),
                                  "runner_up_ece": by_ece[1]["ece_val"]["mean"]},
        "highest_margin_auroc_3seed_mean": {"setting": by_auroc[0],
                                            "ties_within_0.0005": ties(by_auroc, "auroc_margin", -1),
                                            "runner_up": setting_label(by_auroc[1]),
                                            "runner_up_auroc": by_auroc[1]["auroc_margin"]["mean"]},
        "highest_c_star_3seed_mean": {"setting": by_cstar[0],
                                      "ties_within_0.0005": ties(by_cstar, "c_star_vs_logreg", -1),
                                      "runner_up": setting_label(by_cstar[1]),
                                      "runner_up_c_star": by_cstar[1]["c_star_vs_logreg"]["mean"]},
    }
    # what the manuscript actually reported: extremes over individual runs
    r_ece = min(rows, key=lambda r: r["ece_val"])
    r_auroc = max(rows, key=lambda r: r["auroc_margin"])
    r_cstar = max(rows, key=lambda r: r["c_star_vs_logreg"])
    sel["single_run_extremes_as_published"] = {
        "lowest_ece_run": {k: r_ece[k] for k in ("seed", "n_layers", "depolarizing", "shots") + METRICS},
        "highest_auroc_run": {k: r_auroc[k] for k in ("seed", "n_layers", "depolarizing", "shots") + METRICS},
        "highest_c_star_run": {k: r_cstar[k] for k in ("seed", "n_layers", "depolarizing", "shots") + METRICS},
    }
    # same settings as the published rows, but correctly averaged over their 3 seeds
    def find(L, dp, sh):
        for s in settings:
            if (s["n_layers"], s["depolarizing"], s["shots"]) == (L, dp, sh):
                return s
        return None
    sel["published_settings_recomputed_over_3_seeds"] = {
        "L1_p0.01_32shots": find(1, 0.01, 32),
        "L5_p0.03_analytic": find(5, 0.03, 0),
        "L5_p0.0_analytic": find(5, 0.0, 0),
    }
    return sel


# --------------------------------------------------------------------------------------
# (D) rank correlations and the affine-artifact check
# --------------------------------------------------------------------------------------
def correlations(rows, settings):
    ece = np.array([r["ece_val"] for r in rows])
    acc = np.array([r["accuracy_val"] for r in rows])
    conf = np.array([r["mean_confidence_val"] for r in rows])
    auroc = np.array([r["auroc_margin"] for r in rows])
    cstar = np.array([r["c_star_vs_logreg"] for r in rows])
    gap = acc - conf                      # = -confidence_minus_accuracy

    def sp(a, b):
        rho, p = stats.spearmanr(a, b)
        return {"rho": float(rho), "p_value_nominal": float(p), "n": int(len(a)),
                "note": "p is nominal only: the 144 rows are not independent (one trained weight "
                        "set per (seed, L) reused across 12 noise x shot cells)"}

    out = {
        "n_rows": int(len(rows)),
        "spearman_144_rows": {
            "ece_vs_accuracy": sp(ece, acc),
            "ece_vs_margin_auroc": sp(ece, auroc),
            "ece_vs_c_star": sp(ece, cstar),
        },
        # secondary: 48 setting means, which removes the within-setting seed replication
        "spearman_48_setting_means": {
            "ece_vs_accuracy": sp(np.array([s["ece_val"]["mean"] for s in settings]),
                                  np.array([s["accuracy_val"]["mean"] for s in settings])),
            "ece_vs_margin_auroc": sp(np.array([s["ece_val"]["mean"] for s in settings]),
                                      np.array([s["auroc_margin"]["mean"] for s in settings])),
            "ece_vs_c_star": sp(np.array([s["ece_val"]["mean"] for s in settings]),
                                np.array([s["c_star_vs_logreg"]["mean"] for s in settings])),
        },
    }

    lin = stats.linregress(acc, ece)
    out["affine_artifact_check"] = {
        "definition": "gap = accuracy - mean_confidence (the signed under-confidence gap)",
        "max_abs_ece_minus_gap": float(np.max(np.abs(ece - gap))),
        "mean_abs_ece_minus_gap": float(np.mean(np.abs(ece - gap))),
        "median_abs_ece_minus_gap": float(np.median(np.abs(ece - gap))),
        "pearson_ece_vs_gap": {"r": float(stats.pearsonr(ece, gap)[0]),
                               "p_value_nominal": float(stats.pearsonr(ece, gap)[1])},
        "spearman_ece_vs_gap": {"rho": float(stats.spearmanr(ece, gap)[0])},
        "mean_confidence_over_144_rows": {"mean": float(conf.mean()), "std": float(conf.std(ddof=1)),
                                          "min": float(conf.min()), "max": float(conf.max())},
        "ols_ece_on_accuracy": {"slope": float(lin.slope), "intercept": float(lin.intercept),
                                "r_squared": float(lin.rvalue ** 2),
                                "residual_max_abs": float(np.max(np.abs(ece - (lin.slope * acc + lin.intercept))))},
        "rows_where_ece_exceeds_gap": int(int((ece > gap + 1e-12).sum())),
        "rows_where_ece_below_gap": int(int((ece < gap - 1e-12).sum())),
    }
    return out


# --------------------------------------------------------------------------------------
# (E) per-R margin AUROC in the resolution control
# --------------------------------------------------------------------------------------
def resolution_per_R(dres):
    runs = dres["runs"]
    grid = [R for R in dres["config"]["R_grid"] if str(R) in runs[0]["repeat_consensus"]]
    rows = []
    for R in grid:
        cons = [r["repeat_consensus"][str(R)]["auroc"] for r in runs]
        marg = [r["repeat_consensus"][str(R)]["margin_auroc_same_record"] for r in runs]
        rows.append({
            "R": R, "shots_per_subrun": dres["config"]["shots"] // R,
            "consensus_auroc": ms(cons),
            "margin_auroc_same_record": ms(marg),
            "delta_consensus_minus_margin": ms([c - m for c, m in zip(cons, marg)]),
            "n_seeds_consensus_above_margin": int(sum(1 for c, m in zip(cons, marg) if c > m)),
            "n_seeds": len(runs),
            "n_distinct_values": ms([r["repeat_consensus"][str(R)]["n_distinct_values"] for r in runs]),
            "fraction_at_max": ms([r["repeat_consensus"][str(R)]["fraction_at_max"] for r in runs]),
        })
    return {
        "config": dres["config"],
        "per_R": rows,
        "published_single_margin_value_came_from": "R = 4 record only (aggregate.py used "
                                                   "repeat_consensus['4']['margin_auroc_same_record'])",
        "boot_stability": [
            {"n_boot": b,
             "auroc": ms([r["boot_stability"][str(b)]["auroc"] for r in runs]),
             "n_distinct_values": ms([r["boot_stability"][str(b)]["n_distinct_values"] for r in runs])}
            for b in dres["config"]["boot_grid"]],
    }


def main():
    dc = json.loads((RES / "calibration_sweep.json").read_text(encoding="utf-8"))
    dres = json.loads((RES / "resolution_control.json").read_text(encoding="utf-8"))
    rows = dc["rows"]
    settings = calibration_settings(rows)
    assert len(settings) == 48 and len(rows) == 144, (len(settings), len(rows))

    out = {
        "analysis": "review_recompute",
        "provenance": S.provenance(),
        "inputs": {
            "calibration_sweep.json": {"n_rows": len(rows),
                                       "scripts_sha256": dc["provenance"].get("scripts_sha256"),
                                       "git_commit": dc["provenance"].get("git_commit"),
                                       "timestamp_utc": dc["provenance"]["timestamp_utc"]},
            "resolution_control.json": {"n_runs": len(dres["runs"]),
                                        "scripts_sha256": dres["provenance"].get("scripts_sha256"),
                                        "git_commit": dres["provenance"].get("git_commit"),
                                        "timestamp_utc": dres["provenance"]["timestamp_utc"]},
        },
        "A_calibration_settings_3seed": settings,
        "A_selection": selection(settings, rows),
        "D_correlations": correlations(rows, settings),
        "E_resolution_per_R": resolution_per_R(dres),
    }
    S.dump(out, RES / "review_recompute.json")

    # ---- console report -----------------------------------------------------------
    sel = out["A_selection"]
    print("=== (A) selection on 3-seed means ===")
    for key in ("lowest_ece_3seed_mean", "highest_margin_auroc_3seed_mean", "highest_c_star_3seed_mean"):
        s = sel[key]["setting"]
        print(f"{key:34s} {setting_label(s):26s} "
              f"ece={s['ece_val']['mean']:.4f}+-{s['ece_val']['std']:.4f} "
              f"acc={s['accuracy_val']['mean']:.4f} "
              f"auroc={s['auroc_margin']['mean']:.4f} "
              f"c*={s['c_star_vs_logreg']['mean']:.4f}  ties={sel[key]['ties_within_0.0005']}")
    print("\n--- what the manuscript published (single-run extremes) ---")
    for k, v in sel["single_run_extremes_as_published"].items():
        print(f"{k:20s} seed={v['seed']} L={v['n_layers']} p={v['depolarizing']} "
              f"shots={v['shots']} ece={v['ece_val']:.4f} acc={v['accuracy_val']:.4f} "
              f"auroc={v['auroc_margin']:.4f} c*={v['c_star_vs_logreg']:.4f}")

    print("\n=== (D) correlations over 144 rows ===")
    for k, v in out["D_correlations"]["spearman_144_rows"].items():
        print(f"  {k:22s} rho={v['rho']:+.4f}")
    print("  48-setting means:")
    for k, v in out["D_correlations"]["spearman_48_setting_means"].items():
        print(f"  {k:22s} rho={v['rho']:+.4f}")
    a = out["D_correlations"]["affine_artifact_check"]
    print(f"  max|ECE-(acc-conf)| = {a['max_abs_ece_minus_gap']:.6f}  "
          f"mean = {a['mean_abs_ece_minus_gap']:.6f}")
    print(f"  pearson(ECE, acc-conf) = {a['pearson_ece_vs_gap']['r']:.6f}")
    print(f"  OLS ECE ~ acc: slope={a['ols_ece_on_accuracy']['slope']:.4f} "
          f"intercept={a['ols_ece_on_accuracy']['intercept']:.4f} "
          f"R2={a['ols_ece_on_accuracy']['r_squared']:.4f} "
          f"max|resid|={a['ols_ece_on_accuracy']['residual_max_abs']:.4f}")
    print(f"  mean confidence over rows: {a['mean_confidence_over_144_rows']['mean']:.4f} "
          f"(range {a['mean_confidence_over_144_rows']['min']:.3f}"
          f"-{a['mean_confidence_over_144_rows']['max']:.3f})")

    print("\n=== (E) resolution control, per-R margin AUROC ===")
    for r in out["E_resolution_per_R"]["per_R"]:
        print(f"  R={r['R']:4d} ({r['shots_per_subrun']:3d} shots/run) "
              f"consensus={r['consensus_auroc']['mean']:.4f}+-{r['consensus_auroc']['std']:.4f}  "
              f"margin(same record)={r['margin_auroc_same_record']['mean']:.4f}"
              f"+-{r['margin_auroc_same_record']['std']:.4f}  "
              f"delta={r['delta_consensus_minus_margin']['mean']:+.4f}  "
              f"above={r['n_seeds_consensus_above_margin']}/{r['n_seeds']}")
    print("\nwrote", RES / "review_recompute.json")


if __name__ == "__main__":
    main()
