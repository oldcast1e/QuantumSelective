# -*- coding: utf-8 -*-
"""Single-factor readout experiment (audit response plan v03, section 4.2).

Trains the binary VQC exactly as run_spambase.py (dataset sb) or run_creditcard.py (dataset cc,
class_weight=False, no subsample) do, changing only the readout ('wire0' or 'parity').
Dumps the same npz keys as the originals plus p_hw_{dev,cal,test} (Hamming-weight distribution),
`readout`, and schema_version="readout-v1". Refuses to run if any output file already exists.

Usage:
  python scripts/10_experiments/run_readout.py --dataset sb --readout wire0 --seeds 0 --tag sb_w0chk
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cc_core as C                                   # noqa: E402
import cc_readout as R                                # noqa: E402
from run_spambase import build_split_sb               # noqa: E402


def out_paths(tag: str, seeds) -> list[Path]:
    paths = [C.RESULTS / "instances" / f"cc_{tag}_seed{s}.npz" for s in seeds]
    paths.append(C.RESULTS / f"cc_{tag}.json")
    return paths


def build(dataset: str, seed: int):
    if dataset == "sb":
        return build_split_sb(seed, C.N_QUBITS)
    return C.build_split(seed, n_components=C.N_QUBITS, subsample=None)


def run_seed(a, seed: int) -> dict:
    t0 = time.time()
    sp = build(a.dataset, seed)
    print(f"  split: {sp.meta['sizes']}  pos_rate(train)={sp.meta['pos_rate']['train']:.3f} "
          f"EVR={sp.meta['evr']:.3f}", flush=True)

    R.set_readout(a.readout)
    if a.select == "bacc":
        w, info = C.train_vqc(sp, seed, n_layers=a.layers, steps=a.steps,
                              class_weight=False, verbose=False)
    else:
        w, info = R.train_vqc_select(sp, seed, n_layers=a.layers, steps=a.steps,
                                     select=a.select, class_weight=False, verbose=False)
    t_train = time.time() - t0

    p_cal = C.exact_probs(sp.x_cal, w, a.layers)
    p_test = C.exact_probs(sp.x_test, w, a.layers)
    p_dev = C.exact_probs(sp.x_dev, w, a.layers)
    t_fwd = time.time() - t0 - t_train
    hw_dev = R.hamming_weight_probs(sp.x_dev, w, a.layers)
    hw_cal = R.hamming_weight_probs(sp.x_cal, w, a.layers)
    hw_test = R.hamming_weight_probs(sp.x_test, w, a.layers)
    cls = C.classical_baselines(sp, seed, class_weight=False)

    pred_t = p_test.argmax(1)
    pred_c = p_cal.argmax(1)
    res = {"seed": seed, "tag": a.tag, "readout": a.readout, "select": a.select, "n_layers": a.layers,
           "class_weight": False, "split_meta": sp.meta,
           "elapsed": round(time.time() - t0, 1),
           "timing_sec": {"train": round(t_train, 1), "forward": round(t_fwd, 1)},
           "train_info": {k: v for k, v in info.items() if k != "history"},
           "history": info["history"],
           "vqc": {"test_acc": float((pred_t == sp.y_test).mean()),
                   "test_bacc": C.balanced_accuracy(pred_t, sp.y_test),
                   "cal_acc": float((pred_c == sp.y_cal).mean()),
                   "cal_bacc": C.balanced_accuracy(pred_c, sp.y_cal)},
           "classical": {}}
    for name, dd in cls.items():
        pt = dd["p_test"].argmax(1)
        res["classical"][name] = {"test_acc": float((pt == sp.y_test).mean()),
                                  "test_bacc": C.balanced_accuracy(pt, sp.y_test),
                                  "n_params": dd["n_params"]}

    out = C.RESULTS / "instances" / f"cc_{a.tag}_seed{seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        p_exact_cal=p_cal.astype(np.float64), y_cal=sp.y_cal.astype(np.int8),
        p_exact_test=p_test.astype(np.float64), y_test=sp.y_test.astype(np.int8),
        p_exact_dev=p_dev.astype(np.float64), y_dev=sp.y_dev.astype(np.int8),
        p_logreg_cal=cls["logreg"]["p_cal"], p_logreg_test=cls["logreg"]["p_test"],
        p_svm_cal=cls["svm_rbf"]["p_cal"], p_svm_test=cls["svm_rbf"]["p_test"],
        p_hw_dev=hw_dev, p_hw_cal=hw_cal, p_hw_test=hw_test,
        weights=w.numpy(), seed=seed, n_layers=a.layers,
        readout=a.readout, select=a.select, schema_version="readout-v1",
    )
    res["dump"] = str(out.relative_to(C.ROOT))
    print(f"  VQC[{a.readout}]  test acc={res['vqc']['test_acc']:.4f} "
          f"bacc={res['vqc']['test_bacc']:.4f}"
          f"   LR bacc={res['classical']['logreg']['test_bacc']:.4f}"
          f"   SVM bacc={res['classical']['svm_rbf']['test_bacc']:.4f}"
          f"   ({res['elapsed']:.0f}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["sb", "cc"], required=True)
    ap.add_argument("--readout", choices=["wire0", "parity"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--select", choices=["bacc", "nll"], default="bacc",
                    help="checkpoint rule: dev balanced accuracy (original) or dev mean NLL")
    ap.add_argument("--qubits", type=int, default=None)
    a = ap.parse_args()

    existing = [p for p in out_paths(a.tag, a.seeds) if p.exists()]
    if existing:
        sys.exit("refusing to run, output already exists:\n  " + "\n  ".join(map(str, existing)))

    C.N_QUBITS = a.qubits if a.qubits else (8 if a.dataset == "sb" else 12)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    print(f"=== readout run dataset={a.dataset} readout={a.readout} tag={a.tag} seeds={a.seeds} "
          f"layers={a.layers} steps={a.steps} select={a.select} qubits={C.N_QUBITS} class_weight=False ===",
          flush=True)

    all_res = []
    for s in a.seeds:
        print(f"[seed {s}]", flush=True)
        all_res.append(run_seed(a, s))
        C.dump({"provenance": C.provenance(), "n_qubits": C.N_QUBITS,
                "dataset": "spambase" if a.dataset == "sb" else "credit_card_uci350",
                "readout": a.readout, "select": a.select, "schema_version": "readout-v1",
                "complete": len(all_res) == len(a.seeds), "runs": all_res},
               C.RESULTS / f"cc_{a.tag}.json")           # incremental: survives a crash
    print(f"\nwrote {C.RESULTS / f'cc_{a.tag}.json'}", flush=True)


if __name__ == "__main__":
    main()
