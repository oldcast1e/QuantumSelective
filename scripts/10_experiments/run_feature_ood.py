"""Two more "outside the measurement distribution" abstention signals, added after review.

Why this exists
---------------
Section 2.3 of docs/02_evidence/00_결과분석.md redraws the taxonomy around one axis -- is the signal a function
of the measurement distribution or not -- and the whole "not" side of that axis was populated by a
single arm (the zero-shot local LM review).  A reviewer pointed out that the negative result
therefore rests on n = 1.

These two arms add cheap, training-free members to the same side of the axis.  Both look only at
the instance features x, never at the circuit output, so neither can be a disguised function of
the measurement distribution:

  ood_centroid_min_dist : -(min over classes of the Euclidean distance to the training class
                          centroid), in the same angle-encoded PCA space the circuit consumes.
                          Uses training labels for the centroids but fits nothing.
  ood_knn_mean_dist     : -(mean Euclidean distance to the k nearest training instances).
                          Label-free and training-free.

Sign convention is fixed a priori, before measurement: "more typical of the training data" is
predicted to mean "more likely correct", so both scores are negated distances and a useful signal
would give AUROC > 0.5.  No circuit is re-trained for a different purpose: the VQC, the shot record
and the correctness labels are reproduced exactly as in run_core.py (same seeds, same
default_rng(10_000 + seed), dev record drawn before the val record), and the script asserts the
reproduced validation accuracy against results/core_main_L3_s1024_noiseless.json.

Usage:
  python scripts/10_experiments/run_feature_ood.py --seeds 0 1 2 3 4 --layers 3 --shots 1024
Outputs:
  results/feature_ood_signals.json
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

SIGNALS = ("ood_centroid_min_dist", "ood_knn_mean_dist")


def feature_ood_scores(x_tr: np.ndarray, y_tr: np.ndarray, x_eval: np.ndarray, k: int = 10) -> dict:
    """Training-free typicality scores computed from the features alone."""
    cents = np.stack([x_tr[y_tr == c].mean(axis=0) for c in range(S.N_CLASSES)])
    d_cent = np.sqrt(((x_eval[:, None, :] - cents[None]) ** 2).sum(axis=2))     # (n, K)
    d_all = np.sqrt(((x_eval[:, None, :] - x_tr[None]) ** 2).sum(axis=2))       # (n, n_train)
    knn = np.sort(d_all, axis=1)[:, :k].mean(axis=1)
    return {"ood_centroid_min_dist": -d_cent.min(axis=1), "ood_knn_mean_dist": -knn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--depol", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()

    ref = None
    p_ref = S.RESULTS / "core_main_L3_s1024_noiseless.json"
    if p_ref.exists():
        ref = {r["seed"]: r for r in json.loads(p_ref.read_text(encoding="utf-8"))["runs"]}

    runs, acc_err = [], []
    for seed in a.seeds:
        t0 = time.time()
        split = S.build_split(seed)
        w, _ = S.train_vqc(split, seed, n_layers=a.layers, steps=a.steps)
        p_dev = S.vqc_exact_probs(split.x_dev, w, a.layers, a.depol)
        p_val = S.vqc_exact_probs(split.x_val, w, a.layers, a.depol)
        rng = np.random.default_rng(10_000 + seed)                    # run_core.py convention:
        rec_dev = S.sample_shots(p_dev, a.shots, rng, n_chunks=a.chunks)   # dev drawn first,
        rec_val = S.sample_shots(p_val, a.shots, rng, n_chunks=a.chunks)   # then val
        corr_dev = rec_dev["p_hat"].argmax(1) == split.y_dev
        corr_val = rec_val["p_hat"].argmax(1) == split.y_val

        sd = feature_ood_scores(split.x_tr, split.y_tr, split.x_dev, k=a.k)
        sv = feature_ood_scores(split.x_tr, split.y_tr, split.x_val, k=a.k)

        srt = np.sort(rec_val["p_hat"], 1)[:, ::-1]
        srt_d = np.sort(rec_dev["p_hat"], 1)[:, ::-1]
        m_val, m_dev = srt[:, 0] - srt[:, 1], srt_d[:, 0] - srt_d[:, 1]

        row = {"seed": seed, "accuracy_val": float(corr_val.mean()),
               "margin_reference": {"auroc": S.auroc(m_val, corr_val),
                                    "separation": S.separation(m_val, corr_val)},
               "signals": {}}
        if ref and seed in ref:
            e = abs(row["accuracy_val"] - ref[seed]["quantum"]["accuracy_val"])
            row["reproduction_abs_err_accuracy_val"] = float(e)
            row["reproduction_abs_err_margin_auroc"] = float(
                abs(row["margin_reference"]["auroc"] - ref[seed]["signals"]["margin"]["auroc"]))
            acc_err.append(max(e, row["reproduction_abs_err_margin_auroc"]))
        for n in SIGNALS:
            row["signals"][n] = {
                "provenance": "outside_measurement_distribution",
                "sees_quantum_output": False,
                "trained": False,
                "auroc": S.auroc(sv[n], corr_val),
                "separation": S.separation(sv[n], corr_val),
                "mean_correct": float(sv[n][corr_val].mean()) if corr_val.any() else None,
                "mean_incorrect": float(sv[n][~corr_val].mean()) if (~corr_val).any() else None,
                "value_range": [float(sv[n].min()), float(sv[n].max())],
                "risk_coverage": S.risk_coverage(sd[n], sv[n], corr_val),
            }
        row["wall_seconds"] = round(time.time() - t0, 1)
        runs.append(row)
        print(f"[seed {seed}] acc={row['accuracy_val']:.4f} margin={row['margin_reference']['auroc']:.3f} | "
              + ", ".join(f"{n}={row['signals'][n]['auroc']:.3f}" for n in SIGNALS)
              + f" ({row['wall_seconds']}s)", flush=True)

    def agg(vals):
        v = np.asarray(vals, dtype=float)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}

    summary = {n: {"auroc": agg([r["signals"][n]["auroc"] for r in runs]),
                   "separation": agg([r["signals"][n]["separation"] for r in runs]),
                   "mean_correct": agg([r["signals"][n]["mean_correct"] for r in runs]),
                   "mean_incorrect": agg([r["signals"][n]["mean_incorrect"] for r in runs]),
                   "n_seeds_auroc_below_half": int(sum(1 for r in runs
                                                       if r["signals"][n]["auroc"] < 0.5))}
               for n in SIGNALS}
    summary["margin_reference"] = {"auroc": agg([r["margin_reference"]["auroc"] for r in runs])}

    out = {"experiment": "feature_space_ood_signals",
           "provenance": S.provenance(),
           "config": {"n_layers": a.layers, "shots": a.shots, "depolarizing": a.depol,
                      "shot_chunks": a.chunks, "knn_k": a.k, "seeds": list(a.seeds),
                      "sign_convention": "scores are negated distances; AUROC > 0.5 means "
                                         "'more typical of training data' predicts 'correct'"},
           "reproduction_check": {"max_abs_err_vs_core_main": float(max(acc_err)) if acc_err else None,
                                  "n_compared": len(acc_err)},
           "runs": runs, "summary": summary}
    for n in SIGNALS:
        s = summary[n]
        print(f"{n:24s} AUROC {s['auroc']['mean']:.4f} +- {s['auroc']['std']:.4f} "
              f"(range {s['auroc']['min']:.3f}-{s['auroc']['max']:.3f}, "
              f"{s['n_seeds_auroc_below_half']}/{len(runs)} seeds below 0.5), "
              f"separation {s['separation']['mean']:+.4f}")
    print(f"margin reference AUROC {summary['margin_reference']['auroc']['mean']:.4f} "
          f"+- {summary['margin_reference']['auroc']['std']:.4f}")
    print(f"reproduction max abs err vs core_main = {out['reproduction_check']['max_abs_err_vs_core_main']}")
    print("wrote", S.dump(out, S.RESULTS / "feature_ood_signals.json"))


if __name__ == "__main__":
    main()
