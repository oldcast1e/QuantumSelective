"""Candidate B: calibration of the quantum read-out across circuit depth, noise level and shots.

Tests the prediction of appendix A 10.4: a depolarizing channel drags the measured distribution
toward uniform and should therefore produce systematic UNDER-confidence, while finite shots
destabilise the argmax and can produce apparent OVER-confidence.  Also tests the separate
prediction of appendix A 4.6 / 10.4 that calibration quality (ECE, Brier) and gate quality
(ranking correct above incorrect, i.e. AUROC and c*) move independently.

Usage:
  python scripts/10_experiments/run_calibration.py --seeds 0 1 2 --layers 1 2 3 5 \
      --depol 0.0 0.01 0.03 --shots 0 32 128 1024
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--depol", type=float, nargs="+", default=[0.0, 0.01, 0.03])
    ap.add_argument("--shots", type=int, nargs="+", default=[0, 32, 128, 1024])
    ap.add_argument("--steps", type=int, default=220)
    a = ap.parse_args()

    rows = []
    t_start = time.time()
    for seed in a.seeds:
        split = S.build_split(seed)
        cls = S.classical_baselines(split, seed, S.n_vqc_params(max(a.layers)))
        logreg_acc = float((cls["logreg"]["val"].argmax(1) == split.y_val).mean())
        for L in a.layers:
            w, tinfo = S.train_vqc(split, seed, n_layers=L, steps=a.steps)
            for dp in a.depol:
                pe_dev = S.vqc_exact_probs(split.x_dev, w, L, dp)
                pe_val = S.vqc_exact_probs(split.x_val, w, L, dp)
                for sh in a.shots:
                    rng = np.random.default_rng(20_000 + seed)
                    nch = 4 if sh else 1
                    if sh and sh % nch:
                        continue
                    rd = S.sample_shots(pe_dev, sh, rng, n_chunks=nch)
                    rv = S.sample_shots(pe_val, sh, rng, n_chunks=nch)
                    pv, pd = rv["p_hat"], rd["p_hat"]
                    corr = pv.argmax(1) == split.y_val
                    sv = np.sort(pv, 1)[:, ::-1]
                    sd = np.sort(pd, 1)[:, ::-1]
                    mv, md = sv[:, 0] - sv[:, 1], sd[:, 0] - sd[:, 1]
                    rc = S.risk_coverage(md, mv, corr)
                    rows.append({
                        "seed": seed, "n_layers": L, "n_params": tinfo["n_params"],
                        "depolarizing": dp, "shots": sh,
                        "accuracy_val": float(corr.mean()),
                        "mean_confidence_val": float(pv.max(1).mean()),
                        "confidence_minus_accuracy": float(pv.max(1).mean() - corr.mean()),
                        "ece_val": S.ece(pv, split.y_val),
                        "brier_val": S.brier(pv, split.y_val),
                        "auroc_margin": S.auroc(mv, corr),
                        "separation_margin": S.separation(mv, corr),
                        "c_star_vs_logreg": S.break_even_coverage(rc, logreg_acc)["c_star"],
                        "logreg_accuracy_val": logreg_acc,
                        "reliability_val": S.reliability_bins(pv, split.y_val),
                    })
                    print(f"seed{seed} L{L} dp{dp} sh{sh}: acc={rows[-1]['accuracy_val']:.3f} "
                          f"conf={rows[-1]['mean_confidence_val']:.3f} ece={rows[-1]['ece_val']:.3f} "
                          f"auroc={rows[-1]['auroc_margin']:.3f} c*={rows[-1]['c_star_vs_logreg']:.2f}",
                          flush=True)
    out = {"experiment": "calibration_sweep", "provenance": S.provenance(), "rows": rows,
           "wall_seconds": round(time.time() - t_start, 1)}
    print("wrote", S.dump(out, S.RESULTS / "calibration_sweep.json"))


if __name__ == "__main__":
    main()
