# -*- coding: utf-8 -*-
"""S24 pilot pre-check runner (plan docs/03_protocols/06_audit_response_plan_v14.md, section 3.2; run AFTER the freeze).

Per pilot seed (100 and 101 only): build the third-dataset split with cc_third_dataset, keep ONLY the train and dev rows
(the calibration and test arrays are dropped before the model is built), train with the frozen configuration of plan 3.3
(8 qubits, 3 layers, 440 steps, Adam lr 0.08, batch 1024, readout wire0, trainable input scales, no class weights,
dev-NLL checkpoint, 1 thread; cc_tscale.train_vqc_tscale), and report dev quantities only:
  dev accuracy, dev majority-class rate, dev balanced accuracy, dev mean margin |p1 - p0|, share of dev margins < 0.2 and
  >= 0.9, the selected step, and the criterion "dev accuracy >= dev majority-class rate + 0.03" (plan 3.2), evaluated in
  integer arithmetic: 100 * n_correct >= 100 * n_majority + 3 * n_dev.
The plan's pass rule needs BOTH pilot seeds; this runner reports each seed and, when both files exist, the combined result.

It never computes or stores calibration or test probabilities, runs no classical baseline, and writes nothing under
results/instances/ or results/_pieces/. Output: results/_pilot/<tag>_seed<s>.json, tags mg_pilot and ht_pilot,
exclusive create (an existing output is never overwritten). The configuration is a module constant (no CLI override).

Usage:  python scripts/10_experiments/run_third_pilot.py --dataset mg --seeds 100 101
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                                  # before numpy and torch are imported

import argparse                                           # noqa: E402
import json                                               # noqa: E402
import platform                                           # noqa: E402
import sys                                                # noqa: E402
import time                                               # noqa: E402
from pathlib import Path                                  # noqa: E402

import numpy as np                                        # noqa: E402
import torch                                              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cc_core as C                                       # noqa: E402
import cc_tscale as T                                     # noqa: E402
import cc_third_dataset as TD                             # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v14.md section 3.2 (S24 pilot pre-check)"
PILOT_SEEDS = (100, 101)
PILOT_TAGS = {"mg": "mg_pilot", "ht": "ht_pilot"}
FROZEN = {"n_qubits": 8, "n_layers": 3, "steps": 440, "lr": 0.08, "batch": 1024, "readout": "wire0",
          "train_scales": True, "class_weight": None, "select": "nll", "threads": 1}
MARGIN_LOW, MARGIN_HIGH = 0.2, 0.9
CRIT_NUM, CRIT_DEN = 3, 100                               # +0.03 over the majority-class rate


def pilot_path(tag: str, seed: int) -> Path:
    return C.RESULTS / "_pilot" / f"{tag}_seed{seed}.json"


def build_split(key: str, seed: int):
    """Full split (read at call time so a test can replace it); the runner keeps train and dev only."""
    return TD.build_split(key, seed, n_components=FROZEN["n_qubits"])


def train_dev_only(sp) -> C.Split:
    """Train and dev rows only; calibration and test arrays are not carried over."""
    m = sp.meta
    meta = {"seed": m["seed"], "n_components": m["n_components"], "dataset": m["dataset"],
            "dataset_key": m.get("dataset_key"), "sizes": dict(m["sizes"]),
            "pos_rate": {"train": m["pos_rate"]["train"], "dev": m["pos_rate"]["dev"]},
            "evr_train_pca": m["evr"], "source_file": m.get("source_file"), "source_sha256": m.get("source_sha256")}
    return C.Split(x_tr=sp.x_tr, y_tr=sp.y_tr, x_dev=sp.x_dev, y_dev=sp.y_dev,
                   x_cal=None, y_cal=None, x_test=None, y_test=None, meta=meta)


def dev_report(p_dev: np.ndarray, y_dev: np.ndarray) -> dict:
    y = np.asarray(y_dev).astype(int)
    n = int(len(y))
    pred = p_dev.argmax(1)
    n_correct = int((pred == y).sum())
    n_pos = int(y.sum())
    majority = 1 if n_pos > n - n_pos else 0
    n_major = max(n_pos, n - n_pos)
    margin = C.margin_from_probs(p_dev)
    holds = bool(CRIT_DEN * n_correct >= CRIT_DEN * n_major + CRIT_NUM * n)
    return {"n_dev": n, "n_correct": n_correct, "accuracy": n_correct / n,
            "majority_class": majority, "n_majority": n_major, "majority_rate": n_major / n,
            "balanced_accuracy": C.balanced_accuracy(pred, y),
            "mean_margin": float(margin.mean()),
            "share_margin_lt_0.2": float((margin < MARGIN_LOW).mean()),
            "share_margin_ge_0.9": float((margin >= MARGIN_HIGH).mean()),
            "nll": T.dev_nll(p_dev, y),
            "criterion": {"rule": "dev accuracy >= dev majority-class rate + 0.03 "
                                  "(integer form: 100 n_correct >= 100 n_majority + 3 n_dev)",
                          "accuracy_minus_majority_rate": (n_correct - n_major) / n, "holds": holds}}


def _write_json_new(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def run_pilot_seed(key: str, seed: int) -> dict:
    tag = PILOT_TAGS[key]
    out = pilot_path(tag, seed)
    if out.exists():
        raise SystemExit(f"REFUSED: output {out} already exists")
    C.N_QUBITS = FROZEN["n_qubits"]
    torch.set_num_threads(FROZEN["threads"])
    t0 = time.time()
    sp = train_dev_only(build_split(key, seed))
    if sp.meta["sizes"] != TD.DATASETS[key]["sizes"] or sp.meta["dataset"] != TD.DATASETS[key]["name"]:
        raise SystemExit(f"STOP: split meta {sp.meta['dataset']} {sp.meta['sizes']} differs from the plan")
    w, s, info = T.train_vqc_tscale(sp, seed, n_layers=FROZEN["n_layers"], steps=FROZEN["steps"], lr=FROZEN["lr"],
                                    batch=FROZEN["batch"], readout=FROZEN["readout"],
                                    train_scales=FROZEN["train_scales"], verbose=False)
    p_dev = T.exact_probs_tscale(sp.x_dev, w, s, FROZEN["n_layers"], FROZEN["readout"])
    rep = dev_report(p_dev, sp.y_dev)
    rec = {"tag": tag, "dataset_key": key, "dataset": TD.DATASETS[key]["name"], "seed": seed, "plan": PLAN,
           "role": "pilot pre-check: train and dev rows only; no calibration or test probability computed or stored",
           "config": dict(FROZEN), "split_meta_train_dev": sp.meta,
           "selected_step": info["selected_step"], "selected_dev_nll": info["selected_dev_nll"],
           "selected_dev_bacc": info["selected_dev_bacc"], "torch_threads": info["torch_threads"],
           "scale_summary": info["scale_summary"], "history_dev": info["history"],
           "dev": rep, "dev_nll_recomputed_minus_selected": rep["nll"] - info["selected_dev_nll"],
           "elapsed_sec": round(time.time() - t0, 1),
           "provenance": {"script": f"scripts/10_experiments/{Path(__file__).name}",
                          "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "created": time.strftime("%Y-%m-%d %H:%M:%S")}}
    _write_json_new(out, rec)
    print(f"[{tag} seed {seed}] selected step {info['selected_step']}/{FROZEN['steps']}  dev acc {rep['accuracy']:.4f}  "
          f"majority rate {rep['majority_rate']:.4f}  bacc {rep['balanced_accuracy']:.4f}  mean margin "
          f"{rep['mean_margin']:.4f}  margin<0.2 {rep['share_margin_lt_0.2']:.3f}  margin>=0.9 "
          f"{rep['share_margin_ge_0.9']:.3f}  criterion {'PASS' if rep['criterion']['holds'] else 'FAIL'}  "
          f"({rec['elapsed_sec']:.0f}s) -> {out}", flush=True)
    return rec


def combined(key: str) -> dict | None:
    """Plan 3.2 pass rule over both pilot seeds, from the written files (None until both exist)."""
    tag = PILOT_TAGS[key]
    paths = [pilot_path(tag, s) for s in PILOT_SEEDS]
    if not all(p.exists() for p in paths):
        return None
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    per = {str(r["seed"]): bool(r["dev"]["criterion"]["holds"]) for r in recs}
    return {"tag": tag, "per_seed": per, "both_pass": bool(all(per.values()))}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="S24 pilot pre-check (train and dev rows only)")
    ap.add_argument("--dataset", required=True, choices=sorted(PILOT_TAGS))
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    seeds = [int(s) for s in a.seeds]
    bad = [s for s in seeds if s not in PILOT_SEEDS]
    if bad or len(set(seeds)) != len(seeds):
        raise SystemExit(f"REFUSED: pilot seeds must be distinct values of {PILOT_SEEDS}, got {seeds}")
    existing = [str(pilot_path(PILOT_TAGS[a.dataset], s)) for s in seeds if pilot_path(PILOT_TAGS[a.dataset], s).exists()]
    if existing:
        raise SystemExit("REFUSED: output already exists:\n  " + "\n  ".join(existing))
    print(f"=== S24 pilot dataset={a.dataset} seeds={seeds} config={FROZEN} ===", flush=True)
    for s in seeds:
        run_pilot_seed(a.dataset, s)
    c = combined(a.dataset)
    if c is not None:
        print(f"plan 3.2 rule over both pilot seeds: {c['per_seed']} -> "
              f"{'PASS (dataset confirmed)' if c['both_pass'] else 'FAIL'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
