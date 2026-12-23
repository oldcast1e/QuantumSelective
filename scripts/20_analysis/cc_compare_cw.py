# -*- coding: utf-8 -*-
"""Did removing the class weight fix the confidence ordering?

Decision criterion (fixed before seeing the result):
  (a) the pooled risk-coverage curve must be MONOTONE DECREASING over the usable range
      (no turn-up at low coverage), and
  (b) the minimum achievable selective risk must drop below the class-weighted run's 0.181.

Also re-runs Theorem 1 end-to-end with alpha taken from the DEV split, keeping calibration
and test clean (fixes the caveat in docs/04_auto_results/02_creditcard_main_v01.md section 2).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cc_risk_control import (simulate_trajectory, apply_rule, LAMBDA_GRID, DSHOT_GRID,
                             L_GRID, DELTA_FWER, MMAX, RESULTS)


def margin(p):
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


def rc_curve(p, y, qs=(1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02)):
    mg, err = margin(p), (p.argmax(1) != y)
    rows = []
    for q in qs:
        lam = np.quantile(mg, 1 - q) if q < 1 else -1.0
        a = mg >= lam
        if a.sum() < 50:
            continue
        rows.append((q, float(a.mean()), float(err[a].mean())))
    return rows


def turns_up(rows):
    """Does selective risk increase as coverage shrinks? (rows ordered high->low coverage)"""
    r = [x[2] for x in rows]
    worst = max((r[i] - min(r[:i + 1]) for i in range(len(r))), default=0.0)
    return worst


def load(tag):
    out = []
    for f in sorted(glob.glob(str(RESULTS / "instances" / f"cc_{tag}_seed*.npz"))):
        out.append(np.load(f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["main", "nocw"])
    ap.add_argument("--out", default=None,
                    help="output JSON path (default results/cc_compare_cw.json); refused if it exists")
    a = ap.parse_args()
    out_path = Path(a.out) if a.out else RESULTS / "cc_compare_cw.json"
    if a.out and out_path.exists():
        sys.exit(f"refusing to overwrite {out_path}")

    print("=" * 84)
    print("(a) POOLED RISK-COVERAGE CURVE  (test, 5 seeds pooled, exact/infinite shot)")
    print("=" * 84)
    summary = {}
    for tag in a.tags:
        ds = load(tag)
        if not ds:
            print(f"  [{tag}] no dumps\n")
            continue
        P = np.concatenate([d["p_exact_test"] for d in ds])
        Y = np.concatenate([d["y_test"].astype(int) for d in ds])
        rows = rc_curve(P, Y)
        up = turns_up(rows)
        label = "class-weighted" if tag == "main" else "no class weight"
        print(f"  [{tag}] {label}:  full-cov risk={rows[0][2]:.4f}   "
              f"min sel-risk={min(r[2] for r in rows):.4f}   turn-up={up:+.4f} "
              f"{'<-- STILL TURNS UP' if up > 0.005 else '<-- MONOTONE (fixed)'}")
        print(f"     {'coverage':>9} {'sel_risk':>9}")
        for q, cov, risk in rows:
            print(f"     {cov:>9.3f} {risk:>9.4f}")
        # per predicted class
        mg, pred, err = margin(P), P.argmax(1), (P.argmax(1) != Y)
        for c in (0, 1):
            m = pred == c
            if m.sum() < 50:
                continue
            print(f"     predicted={c}: n={m.sum():>6} ({m.mean():.1%})  base error={err[m].mean():.4f}")
        summary[tag] = {"full_cov_risk": rows[0][2], "min_sel_risk": min(r[2] for r in rows),
                        "turn_up": up}
        print()

    print("=" * 84)
    print("(b) THEOREM 1 END-TO-END  (alpha from DEV; calibration and test stay clean)")
    print("=" * 84)
    for tag in a.tags:
        ds = load(tag)
        if not ds or "p_exact_dev" not in ds[0]:
            print(f"  [{tag}] no dev dump -- skipped (alpha cannot be set cleanly)\n")
            continue
        print(f"  [{tag}]")
        print(f"    {'seed':>4} {'alpha':>6} {'lam':>6} {'dsh':>5} | {'VQC cov':>8} {'risk':>7} "
              f"{'held':>5} {'save':>6} | {'LR cov':>7} | {'SVM cov':>8}")
        print("    " + "-" * 78)
        rows = []
        for d in ds:
            seed = int(d["seed"])
            yd, yc, yt = (d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int))
            alpha = 0.8 * float((d["p_exact_dev"].argmax(1) != yd).mean())
            rng = np.random.default_rng(1000 + seed)
            traj = simulate_trajectory(d["p_exact_cal"], rng)
            th = DELTA_FWER / L_GRID
            best = None
            for dsh in DSHOT_GRID:
                for lam in LAMBDA_GRID:
                    acc, pred, _ = apply_rule(traj, lam, dsh)
                    m = int(acc.sum())
                    if m == 0:
                        continue
                    if binom.cdf(int((pred[acc] != yc[acc]).sum()), m, alpha) <= th \
                       and (best is None or m > best[0]):
                        best = (m, lam, dsh)
            if best is None:
                qs = "  -- none certified --"
                qcov = qrisk = qsave = float("nan"); held = False
            else:
                rt = np.random.default_rng(2000 + seed)
                acc, pred, sh = apply_rule(simulate_trajectory(d["p_exact_test"], rt),
                                           best[1], best[2])
                qcov, qrisk = float(acc.mean()), float((pred[acc] != yt[acc]).mean())
                qsave = 1 - sh.mean() / MMAX
                held = qrisk <= alpha
                qs = ""
            # classical arms, same alpha, 1D grid
            cl = {}
            thc = DELTA_FWER / len(LAMBDA_GRID)
            for nm, key in (("LR", "logreg"), ("SVM", "svm")):
                mc, ec = margin(d[f"p_{key}_cal"]), (d[f"p_{key}_cal"].argmax(1) != yc)
                bc = None
                for lam in LAMBDA_GRID:
                    aa = mc >= lam; m = int(aa.sum())
                    if m == 0:
                        continue
                    if binom.cdf(int(ec[aa].sum()), m, alpha) <= thc and (bc is None or m > bc[0]):
                        bc = (m, lam)
                cl[nm] = float((margin(d[f"p_{key}_test"]) >= bc[1]).mean()) if bc else float("nan")
            if best is None:
                print(f"    {seed:>4} {alpha:>6.4f}{qs}")
            else:
                print(f"    {seed:>4} {alpha:>6.4f} {best[1]:>6.3f} {best[2]:>5.2f} | "
                      f"{qcov:>8.3f} {qrisk:>7.4f} {'YES' if held else 'NO':>5} {qsave:>5.1%} | "
                      f"{cl['LR']:>7.3f} | {cl['SVM']:>8.3f}")
            rows.append({"seed": seed, "alpha": alpha, "vqc_cov": qcov, "vqc_risk": qrisk,
                         "held": bool(held), "savings": qsave,
                         "lr_cov": cl["LR"], "svm_cov": cl["SVM"]})
        ok = [r for r in rows if r["vqc_cov"] == r["vqc_cov"]]
        if ok:
            print("    " + "-" * 78)
            print(f"    cert {len(ok)}/{len(rows)}  mean VQC cov={np.mean([r['vqc_cov'] for r in ok]):.3f} "
                  f"held {sum(r['held'] for r in ok)}/{len(ok)}  "
                  f"save={np.mean([r['savings'] for r in ok]):.1%}  | "
                  f"LR={np.nanmean([r['lr_cov'] for r in rows]):.3f}  "
                  f"SVM={np.nanmean([r['svm_cov'] for r in rows]):.3f}")
        summary.setdefault(tag, {})["theorem1"] = rows
        print()

    out_path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
