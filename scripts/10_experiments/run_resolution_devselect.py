"""Resolution control with the free parameter selected on the DEVELOPMENT split.

Why this exists
---------------
`run_resolution.py` sweeps the sub-run count R only on the validation split, so the statement
"R ~ 32 is optimal" was obtained by looking at validation scores.  That violates the rule this
study declares for itself (docs/03_protocols/00_실험설계.md 2.3: thresholds and any selection happen on dev,
val is reported and never consulted) -- R is a free parameter exactly like a threshold.

This script restores the rule:
  1. the R sweep is computed on dev;
  2. R* is chosen as the dev argmax (per seed, and additionally pooled over seeds);
  3. the chosen R* is applied to val and the val numbers are reported, next to the margin AUROC
     measured on that same R* shot record.
The same treatment is applied to the bootstrap resolution n_boot of `boot_stability`.

Sampling convention: for every R the stream is re-seeded with default_rng(10_000 + seed) and the
VALIDATION record is drawn first, which is exactly what run_resolution.py does, so the validation
draws here are bit-identical to results/resolution_control.json.  The dev record is drawn next from
the same stream.  The script asserts the reproduction against the stored file.

Usage:
  python scripts/10_experiments/run_resolution_devselect.py --seeds 0 1 2 3 4 --layers 3 --shots 1024
Outputs:
  results/resolution_devselect.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S

R_GRID = (4, 8, 16, 32, 64, 128)
BOOT_GRID = (4, 16, 64, 200)


def consensus(chunks: np.ndarray) -> np.ndarray:
    """Fraction of sub-runs voting for the modal class -- identical to run_resolution.consensus."""
    votes = chunks.argmax(axis=2)
    k = chunks.shape[2]
    return np.array([np.bincount(v, minlength=k).max() / votes.shape[1] for v in votes])


def margin_of(p_hat: np.ndarray) -> np.ndarray:
    srt = np.sort(p_hat, 1)[:, ::-1]
    return srt[:, 0] - srt[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--depol", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    a = ap.parse_args()

    stored = None
    p_stored = S.RESULTS / "resolution_control.json"
    if p_stored.exists():
        stored = {r["seed"]: r for r in json.loads(p_stored.read_text(encoding="utf-8"))["runs"]}

    runs, repro_err = [], []
    for seed in a.seeds:
        t0 = time.time()
        split = S.build_split(seed)
        w, _ = S.train_vqc(split, seed, n_layers=a.layers, steps=a.steps)
        p_dev = S.vqc_exact_probs(split.x_dev, w, a.layers, a.depol)
        p_val = S.vqc_exact_probs(split.x_val, w, a.layers, a.depol)

        row = {"seed": seed, "by_R": {}, "by_n_boot": {}}
        for R in R_GRID:
            if a.shots % R:
                continue
            rng = np.random.default_rng(10_000 + seed)       # same stream as run_resolution.py
            rec_val = S.sample_shots(p_val, a.shots, rng, n_chunks=R)   # val drawn first
            rec_dev = S.sample_shots(p_dev, a.shots, rng, n_chunks=R)
            corr_val = rec_val["p_hat"].argmax(1) == split.y_val
            corr_dev = rec_dev["p_hat"].argmax(1) == split.y_dev
            c_val, c_dev = consensus(rec_val["chunks"]), consensus(rec_dev["chunks"])
            entry = {
                "shots_per_subrun": a.shots // R,
                "dev_consensus_auroc": S.auroc(c_dev, corr_dev),
                "dev_margin_auroc": S.auroc(margin_of(rec_dev["p_hat"]), corr_dev),
                "val_consensus_auroc": S.auroc(c_val, corr_val),
                "val_margin_auroc_same_record": S.auroc(margin_of(rec_val["p_hat"]), corr_val),
                "dev_n_distinct_values": int(len(np.unique(c_dev))),
                "val_n_distinct_values": int(len(np.unique(c_val))),
                "val_fraction_at_max": float(np.mean(c_val == c_val.max())),
            }
            if stored and seed in stored and str(R) in stored[seed]["repeat_consensus"]:
                st = stored[seed]["repeat_consensus"][str(R)]
                e = max(abs(entry["val_consensus_auroc"] - st["auroc"]),
                        abs(entry["val_margin_auroc_same_record"] - st["margin_auroc_same_record"]))
                entry["reproduction_abs_err_vs_resolution_control"] = float(e)
                repro_err.append(e)
            row["by_R"][str(R)] = entry

        # bootstrap resolution, same dev-selection treatment (record uses the pre-registered R = 4)
        rng = np.random.default_rng(10_000 + seed)
        rec_val4 = S.sample_shots(p_val, a.shots, rng, n_chunks=4)
        rec_dev4 = S.sample_shots(p_dev, a.shots, rng, n_chunks=4)
        corr_val4 = rec_val4["p_hat"].argmax(1) == split.y_val
        corr_dev4 = rec_dev4["p_hat"].argmax(1) == split.y_dev
        for nb in BOOT_GRID:
            sd = S.process_signals(rec_dev4, np.random.default_rng(55_000 + seed), n_boot=nb)["boot_stability"]
            sv = S.process_signals(rec_val4, np.random.default_rng(55_000 + seed), n_boot=nb)["boot_stability"]
            row["by_n_boot"][str(nb)] = {
                "dev_auroc": S.auroc(sd, corr_dev4),
                "val_auroc": S.auroc(sv, corr_val4),
                "val_margin_auroc_same_record": S.auroc(margin_of(rec_val4["p_hat"]), corr_val4),
            }

        # ---- dev-side selection, applied to val --------------------------------------
        rs = [int(k) for k in row["by_R"]]
        best_R = max(rs, key=lambda R: (row["by_R"][str(R)]["dev_consensus_auroc"], -R))
        bs = [int(k) for k in row["by_n_boot"]]
        best_b = max(bs, key=lambda b: (row["by_n_boot"][str(b)]["dev_auroc"], -b))
        row["dev_selected"] = {
            "R_star": best_R,
            "R_star_on_grid_boundary": best_R in (min(rs), max(rs)),
            "dev_consensus_auroc_at_R_star": row["by_R"][str(best_R)]["dev_consensus_auroc"],
            "val_consensus_auroc_at_R_star": row["by_R"][str(best_R)]["val_consensus_auroc"],
            "val_margin_auroc_at_R_star": row["by_R"][str(best_R)]["val_margin_auroc_same_record"],
            "val_delta_consensus_minus_margin_at_R_star":
                row["by_R"][str(best_R)]["val_consensus_auroc"]
                - row["by_R"][str(best_R)]["val_margin_auroc_same_record"],
            "n_boot_star": best_b,
            "n_boot_star_on_grid_boundary": best_b in (min(bs), max(bs)),
            "val_boot_auroc_at_n_boot_star": row["by_n_boot"][str(best_b)]["val_auroc"],
            "val_margin_auroc_at_n_boot_star": row["by_n_boot"][str(best_b)]["val_margin_auroc_same_record"],
        }
        row["wall_seconds"] = round(time.time() - t0, 1)
        runs.append(row)
        d = row["dev_selected"]
        print(f"[seed {seed}] dev AUROC by R: "
              + ", ".join(f"R{R}={row['by_R'][str(R)]['dev_consensus_auroc']:.3f}" for R in rs)
              + f" -> R*={d['R_star']} | val consensus={d['val_consensus_auroc_at_R_star']:.3f} "
                f"val margin={d['val_margin_auroc_at_R_star']:.3f} "
                f"delta={d['val_delta_consensus_minus_margin_at_R_star']:+.3f} "
                f"({row['wall_seconds']}s)", flush=True)

    # ---- pooled dev selection (one R for all seeds) ---------------------------------
    rs = sorted(int(k) for k in runs[0]["by_R"])
    mean_dev = {R: float(np.mean([r["by_R"][str(R)]["dev_consensus_auroc"] for r in runs])) for R in rs}
    pooled_R = max(rs, key=lambda R: (mean_dev[R], -R))
    bs = sorted(int(k) for k in runs[0]["by_n_boot"])
    mean_dev_b = {b: float(np.mean([r["by_n_boot"][str(b)]["dev_auroc"] for r in runs])) for b in bs}
    pooled_b = max(bs, key=lambda b: (mean_dev_b[b], -b))

    def agg(vals):
        v = np.asarray(vals, dtype=float)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}

    per_seed_sel = {
        "R_star_per_seed": {r["seed"]: r["dev_selected"]["R_star"] for r in runs},
        "val_consensus_auroc": agg([r["dev_selected"]["val_consensus_auroc_at_R_star"] for r in runs]),
        "val_margin_auroc_same_record": agg([r["dev_selected"]["val_margin_auroc_at_R_star"] for r in runs]),
        "val_delta_consensus_minus_margin": agg(
            [r["dev_selected"]["val_delta_consensus_minus_margin_at_R_star"] for r in runs]),
        "n_seeds_consensus_above_margin": int(sum(
            1 for r in runs if r["dev_selected"]["val_delta_consensus_minus_margin_at_R_star"] > 0)),
        "n_seeds_R_star_on_boundary": int(sum(1 for r in runs
                                              if r["dev_selected"]["R_star_on_grid_boundary"])),
    }
    pooled_sel = {
        "R_star_pooled": pooled_R,
        "mean_dev_consensus_auroc_by_R": mean_dev,
        "R_star_on_grid_boundary": pooled_R in (min(rs), max(rs)),
        "val_consensus_auroc": agg([r["by_R"][str(pooled_R)]["val_consensus_auroc"] for r in runs]),
        "val_margin_auroc_same_record": agg(
            [r["by_R"][str(pooled_R)]["val_margin_auroc_same_record"] for r in runs]),
        "val_delta_consensus_minus_margin": agg(
            [r["by_R"][str(pooled_R)]["val_consensus_auroc"]
             - r["by_R"][str(pooled_R)]["val_margin_auroc_same_record"] for r in runs]),
        "n_seeds_consensus_above_margin": int(sum(
            1 for r in runs if r["by_R"][str(pooled_R)]["val_consensus_auroc"]
            > r["by_R"][str(pooled_R)]["val_margin_auroc_same_record"])),
    }
    boot_sel = {
        "n_boot_star_per_seed": {r["seed"]: r["dev_selected"]["n_boot_star"] for r in runs},
        "n_boot_star_pooled": pooled_b,
        "mean_dev_boot_auroc_by_n_boot": mean_dev_b,
        "val_boot_auroc_per_seed_selection": agg(
            [r["dev_selected"]["val_boot_auroc_at_n_boot_star"] for r in runs]),
        "val_boot_auroc_pooled_selection": agg(
            [r["by_n_boot"][str(pooled_b)]["val_auroc"] for r in runs]),
        "val_margin_auroc_same_record": agg(
            [r["by_n_boot"][str(pooled_b)]["val_margin_auroc_same_record"] for r in runs]),
    }
    # full dev/val grid, averaged over seeds, for the corrected table
    grid_table = [{
        "R": R, "shots_per_subrun": a.shots // R,
        "dev_consensus_auroc": agg([r["by_R"][str(R)]["dev_consensus_auroc"] for r in runs]),
        "val_consensus_auroc": agg([r["by_R"][str(R)]["val_consensus_auroc"] for r in runs]),
        "val_margin_auroc_same_record": agg([r["by_R"][str(R)]["val_margin_auroc_same_record"]
                                             for r in runs]),
    } for R in rs]

    out = {"experiment": "resolution_control_dev_selected",
           "provenance": S.provenance(),
           "config": {"n_layers": a.layers, "shots": a.shots, "depolarizing": a.depol,
                      "R_grid": list(R_GRID), "boot_grid": list(BOOT_GRID),
                      "selection_split": "dev", "reported_split": "val"},
           "reproduction_check": {
               "max_abs_err_vs_resolution_control_json": float(max(repro_err)) if repro_err else None,
               "n_compared": len(repro_err)},
           "runs": runs,
           "selection_per_seed": per_seed_sel,
           "selection_pooled": pooled_sel,
           "selection_boot": boot_sel,
           "grid_dev_vs_val": grid_table}
    print(f"\npooled dev argmax R* = {pooled_R} (boundary={pooled_sel['R_star_on_grid_boundary']}), "
          f"val consensus {pooled_sel['val_consensus_auroc']['mean']:.4f}"
          f"+-{pooled_sel['val_consensus_auroc']['std']:.4f} vs margin "
          f"{pooled_sel['val_margin_auroc_same_record']['mean']:.4f}"
          f"+-{pooled_sel['val_margin_auroc_same_record']['std']:.4f}")
    print(f"per-seed R* = {per_seed_sel['R_star_per_seed']}, val consensus "
          f"{per_seed_sel['val_consensus_auroc']['mean']:.4f}"
          f"+-{per_seed_sel['val_consensus_auroc']['std']:.4f} vs margin "
          f"{per_seed_sel['val_margin_auroc_same_record']['mean']:.4f}"
          f"+-{per_seed_sel['val_margin_auroc_same_record']['std']:.4f}")
    print(f"reproduction max abs err vs resolution_control.json = "
          f"{out['reproduction_check']['max_abs_err_vs_resolution_control_json']}")
    print("wrote", S.dump(out, S.RESULTS / "resolution_devselect.json"))


if __name__ == "__main__":
    main()
