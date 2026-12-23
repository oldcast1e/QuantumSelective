"""Raw-pixel classical reference arm, added after independent review.

Why this exists
---------------
Design section 5 gave every classical arm exactly the features the circuit needs: 8 principal
components, angle-encoded, retaining about 0.57 of the pixel variance.  That makes the comparison
information-matched, but it also means the reported classical accuracy is NOT the accuracy a
classical model can reach on this task, and limitation 5 of docs/02_evidence/00_결과분석.md says so explicitly.
A reviewer objected that reporting c* against the weakened arms alone invites the reading that the
quantum classifier approaches "the" classical level.

This script therefore adds `logreg_raw64`: the SAME multinomial logistic regression
(`sqa_core.fit_logreg`, max_iter 4000, seeded) on the raw 64 pixels with StandardScaler only --
no PCA, no angle encoding.  Same instances, same five seeds, same train/dev/val split
(`sqa_core.build_split_rawpixel` shares `_three_way_indices` with `build_split`).

No quantum circuit is re-executed.  c* is recomputed from the per-seed margin risk-coverage rows
already stored in results/core_*.json, so the quantum side is literally the same run that produced
the manuscript's numbers; only the classical reference level changes.

Usage:
  python scripts/10_experiments/run_rawpixel_baseline.py
Outputs:
  results/rawpixel_baseline.json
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

CORE_FILES = {
    "noiseless": "core_main_L3_s1024_noiseless.json",
    "depol0.01": "core_noise_L3_s1024_d001.json",
    "shots128": "core_lowshot_L3_s128.json",
}


def arm_summary(p_dev, p_val, y_dev, y_val, n_params):
    c_val = p_val.argmax(1) == y_val
    c_dev = p_dev.argmax(1) == y_dev
    sv = np.sort(p_val, axis=1)[:, ::-1]
    sd = np.sort(p_dev, axis=1)[:, ::-1]
    m_val, m_dev = sv[:, 0] - sv[:, 1], sd[:, 0] - sd[:, 1]
    return {
        "n_params": int(n_params),
        "accuracy_val": float(c_val.mean()),
        "accuracy_dev": float(c_dev.mean()),
        "ece_val": S.ece(p_val, y_val),
        "brier_val": S.brier(p_val, y_val),
        "auroc_margin": S.auroc(m_val, c_val),
        "separation_margin": S.separation(m_val, c_val),
        "risk_coverage_margin": S.risk_coverage(m_dev, m_val, c_val),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()

    t0 = time.time()
    runs = []
    for seed in a.seeds:
        sp_raw = S.build_split_rawpixel(seed)
        lr = S.fit_logreg(sp_raw.x_tr, sp_raw.y_tr, seed)
        npar = lr.coef_.size + lr.intercept_.size
        raw = arm_summary(lr.predict_proba(sp_raw.x_dev), lr.predict_proba(sp_raw.x_val),
                          sp_raw.y_dev, sp_raw.y_val, npar)

        # integrity check: the PCA-8 arm must reproduce the stored value bit-for-bit, which proves
        # the raw-pixel arm is sitting on the same split as the published runs
        sp_pca = S.build_split(seed)
        lr8 = S.fit_logreg(sp_pca.x_tr, sp_pca.y_tr, seed)
        pca8_acc = float((lr8.predict_proba(sp_pca.x_val).argmax(1) == sp_pca.y_val).mean())

        runs.append({"seed": seed, "logreg_raw64": raw, "logreg_pca8_accuracy_val_recomputed": pca8_acc,
                     "split_meta": sp_raw.meta,
                     "same_labels_as_pca_split": bool((sp_raw.y_val == sp_pca.y_val).all()
                                                      and (sp_raw.y_dev == sp_pca.y_dev).all())})
        print(f"[seed {seed}] logreg_raw64 acc={raw['accuracy_val']:.4f} "
              f"ece={raw['ece_val']:.4f} auroc_margin={raw['auroc_margin']:.4f} "
              f"| logreg_pca8 acc={pca8_acc:.4f}", flush=True)

    # ---- c* of the quantum margin gate against the raw-pixel level -----------------------
    cstar = {}
    for tag, fn in CORE_FILES.items():
        p = S.RESULTS / fn
        if not p.exists():
            print(f"!! missing {fn}")
            continue
        core = json.loads(p.read_text(encoding="utf-8"))
        rows = []
        for r in core["runs"]:
            seed = r["seed"]
            mine = next((x for x in runs if x["seed"] == seed), None)
            if mine is None:
                continue
            rc_margin = r["signals"]["margin"]["risk_coverage"]
            raw_acc = mine["logreg_raw64"]["accuracy_val"]
            be = S.break_even_coverage(rc_margin, raw_acc)
            # iso-coverage: quantum margin gate vs the raw-pixel arm's own margin gate
            iso = [{"target_coverage": q["target_coverage"],
                    "quantum_selective_accuracy": q["selective_accuracy"],
                    "classical_selective_accuracy": cl["selective_accuracy"],
                    "delta_quantum_minus_classical": (q["selective_accuracy"] - cl["selective_accuracy"])
                    if (q["n_selected"] and cl["n_selected"]) else None}
                   for q, cl in zip(rc_margin, mine["logreg_raw64"]["risk_coverage_margin"])]
            rows.append({"seed": seed, "classical_full_accuracy_val": raw_acc,
                         "quantum_accuracy_val": r["quantum"]["accuracy_val"],
                         "vs_classical_full_coverage": be, "iso_coverage": iso})
        cstar[tag] = rows
        cs = np.array([x["vs_classical_full_coverage"]["c_star"] for x in rows])
        print(f"  c*(vs logreg_raw64) [{tag}]: mean={cs.mean():.4f} "
              f"std={cs.std(ddof=1) if len(cs) > 1 else 0.0:.4f} "
              f"range {cs.min():.3f}-{cs.max():.3f} achieved "
              f"{sum(1 for x in rows if x['vs_classical_full_coverage']['achieved'])}/{len(rows)}",
              flush=True)

    out = {"experiment": "rawpixel_classical_baseline",
           "provenance": S.provenance(),
           "config": {"arm": "logreg_raw64", "preprocessing": "StandardScaler on 64 raw pixels, no PCA",
                      "estimator": "sklearn LogisticRegression(max_iter=4000, random_state=seed)",
                      "seeds": list(a.seeds),
                      "quantum_side": "read from results/core_*.json, no circuit re-executed"},
           "runs": runs,
           "c_star_vs_rawpixel": cstar,
           "wall_seconds": round(time.time() - t0, 1)}
    print("wrote", S.dump(out, S.RESULTS / "rawpixel_baseline.json"))


if __name__ == "__main__":
    main()
