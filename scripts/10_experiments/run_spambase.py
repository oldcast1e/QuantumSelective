# -*- coding: utf-8 -*-
"""E5 - Spambase replication (8 qubits, 20 seeds). Pre-registered in revision plan E5.

Reuses the cc_core circuit / training / baselines verbatim; only the data loader differs
(UCI Spambase: 4,601 x 57, headerless CSV, label in the last column, 39.4% positive).
Split 1601/500/1500/1000 stratified - cal=1500 is what the power analysis cleared for
binary alpha ~ 0.15 at this scale.

Training runs on CPU (torch CPU tensors; no .cuda() anywhere in cc_core).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import cc_core as C

SB_CSV = C.DATA_ROOT / "external" / "uci_94" / "spambase.data"
N_TRAIN, N_DEV, N_CAL, N_TEST = 1601, 500, 1500, 1000


def build_split_sb(seed: int, n_components: int) -> C.Split:
    df = pd.read_csv(SB_CSV, header=None)
    y = df.iloc[:, -1].to_numpy().astype(np.int64)
    X = df.iloc[:, :-1].to_numpy().astype(np.float64)
    assert len(y) == N_TRAIN + N_DEV + N_CAL + N_TEST == 4601

    x_rest, x_test, y_rest, y_test = train_test_split(
        X, y, test_size=N_TEST, random_state=seed, stratify=y)
    x_rest, x_cal, y_rest, y_cal = train_test_split(
        x_rest, y_rest, test_size=N_CAL, random_state=seed, stratify=y_rest)
    x_tr, x_dev, y_tr, y_dev = train_test_split(
        x_rest, y_rest, test_size=N_DEV, random_state=seed, stratify=y_rest)

    scaler = StandardScaler().fit(x_tr)
    pca = PCA(n_components=n_components, random_state=seed).fit(scaler.transform(x_tr))
    scale = np.abs(pca.transform(scaler.transform(x_tr))).max(axis=0)
    scale[scale == 0] = 1.0

    def tf(a):
        z = pca.transform(scaler.transform(a))
        return np.clip(z / scale, -1.0, 1.0) * np.pi

    return C.Split(
        x_tr=tf(x_tr), y_tr=y_tr, x_dev=tf(x_dev), y_dev=y_dev,
        x_cal=tf(x_cal), y_cal=y_cal, x_test=tf(x_test), y_test=y_test,
        meta={"seed": seed, "n_components": n_components, "dataset": "spambase_uci94",
              "sizes": {"train": len(y_tr), "dev": len(y_dev), "cal": len(y_cal),
                        "test": len(y_test)},
              "pos_rate": {"train": float(y_tr.mean()), "dev": float(y_dev.mean()),
                           "cal": float(y_cal.mean()), "test": float(y_test.mean())},
              "evr": float(pca.explained_variance_ratio_.sum())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--qubits", type=int, default=8)
    ap.add_argument("--tag", default="sb")
    a = ap.parse_args()

    C.N_QUBITS = a.qubits
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    print(f"=== Spambase VQC  tag={a.tag} seeds={a.seeds} layers={a.layers} "
          f"steps={a.steps} qubits={C.N_QUBITS} class_weight=False ===", flush=True)

    all_res = []
    for seed in a.seeds:
        print(f"[seed {seed}]", flush=True)
        t0 = time.time()
        sp = build_split_sb(seed, C.N_QUBITS)
        print(f"  split: {sp.meta['sizes']}  pos_rate(train)={sp.meta['pos_rate']['train']:.3f} "
              f"EVR={sp.meta['evr']:.3f}", flush=True)
        w, info = C.train_vqc(sp, seed, n_layers=a.layers, steps=a.steps,
                              class_weight=False, verbose=False)
        p_cal = C.exact_probs(sp.x_cal, w, a.layers)
        p_test = C.exact_probs(sp.x_test, w, a.layers)
        p_dev = C.exact_probs(sp.x_dev, w, a.layers)
        cls = C.classical_baselines(sp, seed, class_weight=False)

        pred_t = p_test.argmax(1)
        res = {"seed": seed, "split_meta": sp.meta, "elapsed": round(time.time() - t0, 1),
               "train_info": {k: v for k, v in info.items() if k != "history"},
               "vqc": {"test_acc": float((pred_t == sp.y_test).mean()),
                       "test_bacc": C.balanced_accuracy(pred_t, sp.y_test)},
               "classical": {}}
        for name, dd in cls.items():
            pt = dd["p_test"].argmax(1)
            res["classical"][name] = {"test_acc": float((pt == sp.y_test).mean()),
                                      "test_bacc": C.balanced_accuracy(pt, sp.y_test)}

        out = C.RESULTS / "instances" / f"cc_{a.tag}_seed{seed}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            p_exact_cal=p_cal, y_cal=sp.y_cal.astype(np.int8),
            p_exact_test=p_test, y_test=sp.y_test.astype(np.int8),
            p_exact_dev=p_dev, y_dev=sp.y_dev.astype(np.int8),
            p_logreg_cal=cls["logreg"]["p_cal"], p_logreg_test=cls["logreg"]["p_test"],
            p_svm_cal=cls["svm_rbf"]["p_cal"], p_svm_test=cls["svm_rbf"]["p_test"],
            weights=w.numpy(), seed=seed, n_layers=a.layers, schema_version="sb-v1",
        )
        all_res.append(res)
        print(f"  VQC  test acc={res['vqc']['test_acc']:.4f} bacc={res['vqc']['test_bacc']:.4f}"
              f"   LR bacc={res['classical']['logreg']['test_bacc']:.4f}"
              f"   SVM bacc={res['classical']['svm_rbf']['test_bacc']:.4f}"
              f"   ({res['elapsed']:.0f}s)", flush=True)
        C.dump({"provenance": C.provenance(), "n_qubits": C.N_QUBITS, "dataset": "spambase",
                "complete": len(all_res) == len(a.seeds), "runs": all_res},
               C.RESULTS / f"cc_{a.tag}.json")

    print(f"\nwrote {C.RESULTS / f'cc_{a.tag}.json'}", flush=True)


if __name__ == "__main__":
    main()
