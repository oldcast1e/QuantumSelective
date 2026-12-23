"""Resolution control for the two resampling-based abstention signals.

Why this exists
---------------
`repeat_consensus` (post-hoc meta) and `boot_stability` (judgment process) are the SAME statistic --
stability of the argmax under resampling of one shot record -- and differ only in how finely the
resampling is resolved (R sub-runs vs n_boot bootstrap draws).  If their AUROC gap tracks the
resolution knob rather than the provenance label, then any "judgment process beats post-hoc"
ordering built on those two signals is an artifact of a free parameter, not a finding.

This script sweeps the knob at a FIXED total shot budget, so no arm gets extra information:
  repeat_consensus: R in {4, 8, 16, 32, 64, 128}   (1024 shots split R ways)
  boot_stability:   n_boot in {4, 16, 64, 200}

Usage:
  python scripts/10_experiments/run_resolution.py --seeds 0 1 2 3 4 --layers 3 --shots 1024
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S

R_GRID = (4, 8, 16, 32, 64, 128)
BOOT_GRID = (4, 16, 64, 200)


def consensus(chunks: np.ndarray) -> np.ndarray:
    votes = chunks.argmax(axis=2)
    k = chunks.shape[2]
    return np.array([np.bincount(v, minlength=k).max() / votes.shape[1] for v in votes])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--depol", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    a = ap.parse_args()

    runs = []
    for seed in a.seeds:
        t0 = time.time()
        split = S.build_split(seed)
        w, _ = S.train_vqc(split, seed, n_layers=a.layers, steps=a.steps)
        p_val = S.vqc_exact_probs(split.x_val, w, a.layers, a.depol)

        row = {"seed": seed, "repeat_consensus": {}, "boot_stability": {}}
        for R in R_GRID:
            if a.shots % R:
                continue
            rng = np.random.default_rng(10_000 + seed)          # same stream for every R
            rec = S.sample_shots(p_val, a.shots, rng, n_chunks=R)
            corr = rec["p_hat"].argmax(1) == split.y_val
            srt = np.sort(rec["p_hat"], 1)[:, ::-1]
            margin = srt[:, 0] - srt[:, 1]
            c = consensus(rec["chunks"])
            row["repeat_consensus"][str(R)] = {
                "auroc": S.auroc(c, corr),
                "n_distinct_values": int(len(np.unique(c))),
                "fraction_at_max": float(np.mean(c == c.max())),
                "margin_auroc_same_record": S.auroc(margin, corr),
                "total_shots": a.shots,
            }
        rng = np.random.default_rng(10_000 + seed)
        rec = S.sample_shots(p_val, a.shots, rng, n_chunks=4)
        corr = rec["p_hat"].argmax(1) == split.y_val
        for nb in BOOT_GRID:
            r2 = np.random.default_rng(55_000 + seed)
            sig = S.process_signals(rec, r2, n_boot=nb)["boot_stability"]
            row["boot_stability"][str(nb)] = {
                "auroc": S.auroc(sig, corr),
                "n_distinct_values": int(len(np.unique(sig))),
                "fraction_at_max": float(np.mean(sig == sig.max())),
            }
        row["wall_seconds"] = round(time.time() - t0, 1)
        runs.append(row)
        print(f"[seed {seed}] consensus AUROC by R: "
              + ", ".join(f"R{R}={row['repeat_consensus'][str(R)]['auroc']:.3f}" for R in R_GRID
                          if str(R) in row["repeat_consensus"])
              + f" | margin={row['repeat_consensus']['4']['margin_auroc_same_record']:.3f}"
              + f" ({row['wall_seconds']}s)", flush=True)

    out = {"experiment": "resolution_control", "provenance": S.provenance(),
           "config": {"n_layers": a.layers, "shots": a.shots, "depolarizing": a.depol,
                      "R_grid": list(R_GRID), "boot_grid": list(BOOT_GRID)},
           "runs": runs}
    print("wrote", S.dump(out, S.RESULTS / "resolution_control.json"))


if __name__ == "__main__":
    main()
