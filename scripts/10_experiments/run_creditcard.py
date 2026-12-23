# -*- coding: utf-8 -*-
"""Train the binary VQC on UCI Credit Card and dump exact probabilities for cal/test.

All shot-level simulation happens OFFLINE from the dumped `p_exact`, so this script runs
the circuit analytically (no sampling) and stays cheap.

Usage:
  python scripts/10_experiments/run_creditcard.py --smoke          # tiny, timing check
  python scripts/10_experiments/run_creditcard.py --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

import cc_core as C


def run_seed(seed: int, n_layers: int, steps: int, subsample, tag: str,
             class_weight: bool = True) -> dict:
    t0 = time.time()
    sp = C.build_split(seed, n_components=C.N_QUBITS, subsample=subsample)
    print(f"  split: {sp.meta['sizes']}  pos_rate(train)={sp.meta['pos_rate']['train']:.3f} "
          f"EVR={sp.meta['evr']:.3f}", flush=True)

    w, info = C.train_vqc(sp, seed, n_layers=n_layers, steps=steps,
                          class_weight=class_weight)
    t_train = time.time() - t0

    p_cal = C.exact_probs(sp.x_cal, w, n_layers)
    p_test = C.exact_probs(sp.x_test, w, n_layers)
    p_dev = C.exact_probs(sp.x_dev, w, n_layers)   # alpha is chosen here, kept out of cal/test
    t_fwd = time.time() - t0 - t_train

    pred_test = p_test.argmax(1)
    pred_cal = p_cal.argmax(1)
    cls = C.classical_baselines(sp, seed, class_weight=class_weight)

    res = {
        "seed": seed, "tag": tag, "n_layers": n_layers, "class_weight": class_weight,
        "train_info": {k: v for k, v in info.items() if k != "history"},
        "history": info["history"],
        "split_meta": sp.meta,
        "timing_sec": {"train": round(t_train, 1), "forward": round(t_fwd, 1)},
        "vqc": {
            "test_acc": float((pred_test == sp.y_test).mean()),
            "test_bacc": C.balanced_accuracy(pred_test, sp.y_test),
            "cal_acc": float((pred_cal == sp.y_cal).mean()),
            "cal_bacc": C.balanced_accuracy(pred_cal, sp.y_cal),
        },
        "classical": {},
    }
    for name, d in cls.items():
        pt = d["p_test"].argmax(1)
        res["classical"][name] = {
            "test_acc": float((pt == sp.y_test).mean()),
            "test_bacc": C.balanced_accuracy(pt, sp.y_test),
            "n_params": d["n_params"],
        }

    out = C.RESULTS / "instances" / f"cc_{tag}_seed{seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        p_exact_cal=p_cal.astype(np.float64), y_cal=sp.y_cal.astype(np.int8),
        p_exact_test=p_test.astype(np.float64), y_test=sp.y_test.astype(np.int8),
        p_exact_dev=p_dev.astype(np.float64), y_dev=sp.y_dev.astype(np.int8),
        p_logreg_cal=cls["logreg"]["p_cal"], p_logreg_test=cls["logreg"]["p_test"],
        p_svm_cal=cls["svm_rbf"]["p_cal"], p_svm_test=cls["svm_rbf"]["p_test"],
        weights=w.numpy(), seed=seed, n_layers=n_layers, schema_version="cc-v1",
    )
    res["dump"] = str(out.relative_to(C.ROOT))
    print(f"  VQC  test acc={res['vqc']['test_acc']:.4f} bacc={res['vqc']['test_bacc']:.4f}"
          f"   LR bacc={res['classical']['logreg']['test_bacc']:.4f}"
          f"   SVM bacc={res['classical']['svm_rbf']['test_bacc']:.4f}", flush=True)
    print(f"  timing: train {t_train:.1f}s  forward {t_fwd:.1f}s  -> {out.name}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-class-weight", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--qubits", type=int, default=None)
    a = ap.parse_args()

    subsample = 3000 if a.smoke else None
    steps = 40 if a.smoke else a.steps
    if a.qubits:
        C.N_QUBITS = a.qubits
    cw = not a.no_class_weight
    tag = a.tag or ("smoke" if a.smoke else ("main" if cw else "nocw"))

    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    print(f"=== Credit Card VQC  tag={tag} seeds={a.seeds} layers={a.layers} steps={steps} "
          f"class_weight={cw} qubits={C.N_QUBITS} ===",
          flush=True)
    all_res = []
    for s in a.seeds:
        print(f"[seed {s}]", flush=True)
        all_res.append(run_seed(s, a.layers, steps, subsample, tag, class_weight=cw))
        C.dump({"provenance": C.provenance(), "n_qubits": C.N_QUBITS,
                "complete": len(all_res) == len(a.seeds), "runs": all_res},
               C.RESULTS / f"cc_{tag}.json")          # incremental: survives a crash

    C.dump({"provenance": C.provenance(), "n_qubits": C.N_QUBITS,
            "complete": True, "runs": all_res},
           C.RESULTS / f"cc_{tag}.json")
    print(f"\nwrote {C.RESULTS / f'cc_{tag}.json'}", flush=True)


if __name__ == "__main__":
    main()
