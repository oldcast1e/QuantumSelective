# -*- coding: utf-8 -*-
"""Matched classical comparison under the SAME risk guarantee.

The honest comparison is not raw accuracy. Both arms get Theorem 1 applied to them;
we then ask what COVERAGE each can certify at the same target selective risk alpha.

Classical arms are deterministic at inference (no shot noise), so only the
threshold grid is searched for them: L_classical = |lambda grid|.
The quantum arm additionally pays for the stopping-rule dimension.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cc_risk_control import (STAGES, MMAX, DELTA_FWER, LAMBDA_GRID, DSHOT_GRID, L_GRID,
                             simulate_trajectory, apply_rule, RESULTS)


def margin_binary(p):
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


def certify_classical(p_cal, y_cal, alpha):
    """Deterministic arm: grid over lambda only."""
    mg = margin_binary(p_cal)
    pred = p_cal.argmax(1)
    err = (pred != y_cal)
    L = len(LAMBDA_GRID)
    thresh = DELTA_FWER / L
    best = None
    for lam in LAMBDA_GRID:
        acc = mg >= lam
        m = int(acc.sum())
        if m == 0:
            continue
        k = int(err[acc].sum())
        p = float(binom.cdf(k, m, alpha))
        if p <= thresh and (best is None or m > best["m"]):
            best = {"lambda": float(lam), "m": m, "cal_risk": k / m,
                    "cal_cov": m / len(y_cal), "p": p}
    return best, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10])
    a = ap.parse_args()

    files = sorted(glob.glob(str(RESULTS / "instances" / f"cc_{a.tag}_seed*.npz")))
    out = {}
    for alpha in a.alphas:
        print("=" * 92)
        print(f"alpha = {alpha}:  coverage certifiable at the SAME selective-risk guarantee")
        print("=" * 92)
        print(f"{'seed':>4} | {'VQC cov':>8} {'risk':>7} {'shots':>7} | "
              f"{'LR cov':>7} {'risk':>7} | {'SVM cov':>8} {'risk':>7} | winner")
        print("-" * 92)
        rows = []
        for f in files:
            d = np.load(f)
            seed = int(d["seed"])
            yc, yt = d["y_cal"].astype(int), d["y_test"].astype(int)

            # --- quantum arm (adaptive, 2D grid) ---
            rng = np.random.default_rng(1000 + seed)
            traj_c = simulate_trajectory(d["p_exact_cal"], rng)
            thresh_q = DELTA_FWER / L_GRID
            bq = None
            for ds in DSHOT_GRID:
                for lam in LAMBDA_GRID:
                    acc, pred, _ = apply_rule(traj_c, lam, ds)
                    m = int(acc.sum())
                    if m == 0:
                        continue
                    k = int((pred[acc] != yc[acc]).sum())
                    p = float(binom.cdf(k, m, alpha))
                    if p <= thresh_q and (bq is None or m > bq["m"]):
                        bq = {"lambda": float(lam), "dshot": ds, "m": m}
            if bq is None:
                qcov = qrisk = qsh = float("nan")
            else:
                rng_t = np.random.default_rng(2000 + seed)
                acc, pred, shots = apply_rule(simulate_trajectory(d["p_exact_test"], rng_t),
                                              bq["lambda"], bq["dshot"])
                qcov = acc.mean()
                qrisk = float((pred[acc] != yt[acc]).mean()) if acc.any() else float("nan")
                qsh = float(shots.mean())

            # --- classical arms (deterministic, 1D grid) ---
            cres = {}
            for name, key in (("LR", "logreg"), ("SVM", "svm")):
                bc, _ = certify_classical(d[f"p_{key}_cal"], yc, alpha)
                if bc is None:
                    cres[name] = (float("nan"), float("nan"))
                    continue
                pt = d[f"p_{key}_test"]
                acc_t = margin_binary(pt) >= bc["lambda"]
                risk_t = float((pt.argmax(1)[acc_t] != yt[acc_t]).mean()) if acc_t.any() else float("nan")
                cres[name] = (float(acc_t.mean()), risk_t)

            cands = {"VQC": qcov, "LR": cres["LR"][0], "SVM": cres["SVM"][0]}
            win = max(cands, key=lambda k: (cands[k] if cands[k] == cands[k] else -1))
            print(f"{seed:>4} | {qcov:>8.3f} {qrisk:>7.4f} {qsh:>7.1f} | "
                  f"{cres['LR'][0]:>7.3f} {cres['LR'][1]:>7.4f} | "
                  f"{cres['SVM'][0]:>8.3f} {cres['SVM'][1]:>7.4f} | {win}")
            rows.append({"seed": seed, "vqc_cov": qcov, "vqc_risk": qrisk, "vqc_shots": qsh,
                         "lr_cov": cres["LR"][0], "lr_risk": cres["LR"][1],
                         "svm_cov": cres["SVM"][0], "svm_risk": cres["SVM"][1], "winner": win})
        if rows:
            print("-" * 92)
            mean = lambda k: np.nanmean([r[k] for r in rows])
            nwin = sum(r["winner"] == "VQC" for r in rows)
            print(f"{'mean':>4} | {mean('vqc_cov'):>8.3f} {mean('vqc_risk'):>7.4f} "
                  f"{mean('vqc_shots'):>7.1f} | {mean('lr_cov'):>7.3f} {mean('lr_risk'):>7.4f} | "
                  f"{mean('svm_cov'):>8.3f} {mean('svm_risk'):>7.4f} | VQC wins {nwin}/{len(rows)}")
        out[str(alpha)] = rows
        print()

    (RESULTS / f"cc_classical_compare_{a.tag}.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"wrote {RESULTS / f'cc_classical_compare_{a.tag}.json'}")


if __name__ == "__main__":
    main()
