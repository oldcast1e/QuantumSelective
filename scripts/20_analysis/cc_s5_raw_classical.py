# -*- coding: utf-8 -*-
"""S5 - classical reference rows on RAW features (descriptive; no gating, no certification).

Plan: docs/03_protocols/06_audit_response_plan_v08.md, section 3.5 (S5), with the plan-audit
additions. The classical models of the main experiments were restricted to the PCA components
that feed the VQC (8 for Spambase, 12 for Credit Card). This script adds reference rows for models
trained on the raw features, so that the restriction can be quantified.

For every main seed the SAME stratified train/dev/cal/test split as the experiments is rebuilt
(same three `train_test_split` calls with `random_state=seed`, same sizes and order as
`run_spambase.build_split_sb` and `cc_core.build_split`), then each model is trained on the TRAIN
split and evaluated on the TEST split:

  (a) standardized raw features (57 Spambase / 23 Credit Card); StandardScaler fitted on TRAIN only;
  (b) Spambase only: log1p of the raw features FIRST, then StandardScaler fitted on TRAIN;
  (c) the existing PCA-feature models and the VQC: values READ from the stored dumps
      (`p_logreg_test`, `p_svm_test`, `p_exact_test`; not retrained). The stored classical models were
      trained with max_iter=4000 (the (a) and (b) rows use 5000; that is the one difference).

Models: LogisticRegression(max_iter=5000) and SVC(probability=True, default hyperparameters,
random_state=seed). No class weights (the stored runs used none either). The split reconstruction is
verified against the dumps: y_test must be identical (also y_cal and y_dev) for every seed; the run
stops otherwise. Optionally (--verify-pca, on by default) the stored PCA logistic-regression test
probabilities are rebuilt from the same raw split and compared with the dump.

Metrics on the TEST split (descriptive, the test split is used once as a descriptive statistic):
accuracy (argmax of the probabilities), balanced accuracy (mean recall of the two classes, as
cc_core.balanced_accuracy) and negative log-likelihood (mean of -log p(y), p clipped to [1e-15, 1]).
Mean and SAMPLE standard deviation (ddof = 1) over the seeds.

Usage: python scripts/20_analysis/cc_s5_raw_classical.py --tag q12   (or sb, or a later main-model tag)
Output: results/cc_s5_raw_classical_<tag>.json (refused if it exists). CPU only, at most 2 threads.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import datetime as _dt
import glob
import json
import math
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DATA_ROOT = Path(os.environ.get("AIMLAB_DATA_ROOT", "D:/AIMLAB/projects/QuantumSelective/data"))
SB_CSV = DATA_ROOT / "external" / "uci_94" / "spambase.data"
CC_CSV = DATA_ROOT / "external" / "uci_350" / "default_of_credit_card_clients.csv"

# split sizes of the experiments (run_spambase.py, cc_core.py)
SB_SIZES = {"train": 1601, "dev": 500, "cal": 1500, "test": 1000}
CC_SIZES = {"train": 6000, "dev": 2000, "cal": 10000, "test": 12000}
LABEL_COL = "default payment next month"
LR_MAX_ITER = 5000
STORED_LR_MAX_ITER = 4000
NLL_EPS = 1e-15
PCA_COMPONENTS = {"sb": 8, "cc": 12}      # qubits of the stored PCA-feature models (tags sb / q12)


# ---------------------------------------------------------------------------------------
# data and split (same calls as the experiments)
# ---------------------------------------------------------------------------------------
def dataset_of(tag: str, override: str | None = None) -> str:
    if override:
        return override
    if tag.startswith("sb"):
        return "sb"
    if tag.startswith("q12") or tag.startswith("cc"):
        return "cc"
    raise SystemExit(f"cannot infer the dataset from tag {tag!r}; pass --dataset sb|cc")


def load_raw(dataset: str):
    import pandas as pd
    if dataset == "sb":
        df = pd.read_csv(SB_CSV, header=None)
        y = df.iloc[:, -1].to_numpy().astype(np.int64)
        X = df.iloc[:, :-1].to_numpy().astype(np.float64)
        assert len(y) == sum(SB_SIZES.values()) == 4601 and X.shape[1] == 57
        return X, y
    df = pd.read_csv(CC_CSV)
    y = df[LABEL_COL].to_numpy().astype(np.int64)
    X = df.drop(columns=["ID", LABEL_COL]).to_numpy().astype(np.float64)
    assert len(y) == sum(CC_SIZES.values()) == 30000 and X.shape[1] == 23
    return X, y


def split_raw(X, y, seed: int, sizes: dict):
    """Identical call sequence to run_spambase.build_split_sb / cc_core.build_split (subsample None)."""
    x_rest, x_test, y_rest, y_test = train_test_split(
        X, y, test_size=sizes["test"], random_state=seed, stratify=y)
    x_rest, x_cal, y_rest, y_cal = train_test_split(
        x_rest, y_rest, test_size=sizes["cal"], random_state=seed, stratify=y_rest)
    x_tr, x_dev, y_tr, y_dev = train_test_split(
        x_rest, y_rest, test_size=sizes["dev"], random_state=seed, stratify=y_rest)
    return {"x_tr": x_tr, "y_tr": y_tr, "x_dev": x_dev, "y_dev": y_dev,
            "x_cal": x_cal, "y_cal": y_cal, "x_test": x_test, "y_test": y_test}


# ---------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------
def metrics(p, y):
    """accuracy, balanced accuracy and NLL of probabilities p [n, 2] against labels y."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y).astype(int)
    pred = p.argmax(1)
    rec = [float((pred[y == c] == c).mean()) for c in (0, 1) if (y == c).any()]
    pt = np.clip(p[np.arange(len(y)), y], NLL_EPS, 1.0)
    return {"test_acc": float((pred == y).mean()), "test_bacc": float(np.mean(rec)),
            "test_nll": float(-np.log(pt).mean())}


def mean_sd(rows, key):
    v = np.array([r[key] for r in rows], dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


# ---------------------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------------------
def fit_eval(xtr, ytr, xte, yte, seed: int, transform: str):
    """Fit LR and RBF SVM on TRAIN features; return {model: metrics + diagnostics}."""
    xtr, xte = np.asarray(xtr, float), np.asarray(xte, float)
    if transform == "log1p":
        if (xtr < 0).any() or (xte < 0).any():
            raise SystemExit("log1p requested on negative raw values")
        xtr, xte = np.log1p(xtr), np.log1p(xte)
    scaler = StandardScaler().fit(xtr)               # fitted on TRAIN only
    ztr, zte = scaler.transform(xtr), scaler.transform(xte)
    out = {}
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always", ConvergenceWarning)
        lr = LogisticRegression(max_iter=LR_MAX_ITER, random_state=seed)
        lr.fit(ztr, ytr)
    out["logreg"] = {**metrics(lr.predict_proba(zte), yte), "n_iter": int(np.max(lr.n_iter_)),
                     "converged": bool(not any(issubclass(w.category, ConvergenceWarning) for w in wl)
                                       and int(np.max(lr.n_iter_)) < LR_MAX_ITER)}
    sv = SVC(probability=True, random_state=seed)
    sv.fit(ztr, ytr)
    out["svm_rbf"] = {**metrics(sv.predict_proba(zte), yte), "n_support": int(sv.n_support_.sum())}
    return out


def stored_rows(d):
    """Test metrics of the stored PCA-feature models and the VQC, read from one dump (no retraining)."""
    y = np.asarray(d["y_test"]).astype(int)
    return {"vqc": metrics(d["p_exact_test"], y),
            "pca_logreg": metrics(d["p_logreg_test"], y),
            "pca_svm_rbf": metrics(d["p_svm_test"], y)}


def verify_pca_logreg(split, d, seed: int, dataset: str):
    """Rebuild the stored PCA-feature LR (max_iter 4000, no class weight) from the raw split and
    compare its test probabilities with the dump: confirms rows AND row order of the test split."""
    sc = StandardScaler().fit(split["x_tr"])
    pca = PCA(n_components=PCA_COMPONENTS[dataset], random_state=seed).fit(sc.transform(split["x_tr"]))
    scale = np.abs(pca.transform(sc.transform(split["x_tr"]))).max(axis=0)
    scale[scale == 0] = 1.0

    def tf(a):
        return np.clip(pca.transform(sc.transform(a)) / scale, -1.0, 1.0) * np.pi

    lr = LogisticRegression(max_iter=STORED_LR_MAX_ITER, random_state=seed).fit(tf(split["x_tr"]), split["y_tr"])
    p = lr.predict_proba(tf(split["x_test"]))
    return float(np.max(np.abs(p - np.asarray(d["p_logreg_test"]))))


# ---------------------------------------------------------------------------------------
def _refuse_existing(path: Path):
    if path.exists():
        raise SystemExit(f"REFUSED: output {path} already exists (results are never overwritten)")


def main():
    ap = argparse.ArgumentParser(description="S5: raw-feature classical reference rows")
    ap.add_argument("--tag", required=True, help="dump tag (q12, sb, or a later main-model tag)")
    ap.add_argument("--dataset", choices=["sb", "cc"], default=None, help="override the dataset inferred from the tag")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--out-dir", default=str(RESULTS))
    ap.add_argument("--no-verify-pca", dest="verify_pca", action="store_false")
    a = ap.parse_args()

    dataset = dataset_of(a.tag, a.dataset)
    sizes = SB_SIZES if dataset == "sb" else CC_SIZES
    out_path = Path(a.out_dir) / f"cc_s5_raw_classical_{a.tag}.json"
    _refuse_existing(out_path)

    X, y = load_raw(dataset)
    transforms = ["standardized_raw"] + (["log1p_standardized_raw"] if dataset == "sb" else [])
    print(f"S5 [{a.tag}] dataset={'spambase' if dataset == 'sb' else 'credit_card'} features={X.shape[1]} "
          f"seeds={a.seeds} feature sets: {transforms} + stored PCA rows (threads {os.environ.get('OMP_NUM_THREADS')})",
          flush=True)

    per_seed = []
    t0 = time.time()
    for s in a.seeds:
        f = Path(a.results_dir) / "instances" / f"cc_{a.tag}_seed{s}.npz"
        if not f.exists():
            raise SystemExit(f"missing dump {f}")
        d = np.load(f)
        assert int(d["seed"]) == s
        sp = split_raw(X, y, s, sizes)
        # split reconstruction check: the label vectors must be identical to the dump
        same = {nm: bool(np.array_equal(sp[f"y_{nm}"].astype(int), np.asarray(d[f"y_{nm}"]).astype(int)))
                for nm in ("test", "cal", "dev")}
        if not all(same.values()):
            raise SystemExit(f"[seed {s}] split reconstruction does NOT match the dump: {same}")
        pca_diff = verify_pca_logreg(sp, d, s, dataset) if a.verify_pca else None
        row = {"seed": s, "y_split_identical_to_dump": same, "pca_logreg_max_abs_prob_diff": pca_diff,
               "stored": stored_rows(d), "raw": {}}
        for tr in transforms:
            row["raw"][tr] = fit_eval(sp["x_tr"], sp["y_tr"], sp["x_test"], sp["y_test"], s,
                                      "log1p" if tr.startswith("log1p") else "none")
        per_seed.append(row)
        r = row["raw"]["standardized_raw"]
        print(f"  seed {s:>2} split OK  PCA-LR rebuild max|dp|={pca_diff if pca_diff is None else f'{pca_diff:.1e}'}  "
              f"raw LR acc {r['logreg']['test_acc']:.4f} (conv {r['logreg']['converged']})  "
              f"raw SVM acc {r['svm_rbf']['test_acc']:.4f}  "
              f"stored VQC {row['stored']['vqc']['test_acc']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    rows = {}
    for tr in transforms:
        for m in ("logreg", "svm_rbf"):
            lst = [r["raw"][tr][m] for r in per_seed]
            rows[f"{tr}:{m}"] = {k: mean_sd(lst, k) for k in ("test_acc", "test_bacc", "test_nll")}
    for nm in ("vqc", "pca_logreg", "pca_svm_rbf"):
        lst = [r["stored"][nm] for r in per_seed]
        rows[f"stored:{nm}"] = {k: mean_sd(lst, k) for k in ("test_acc", "test_bacc", "test_nll")}
    n_nonconv = {tr: int(sum(not r["raw"][tr]["logreg"]["converged"] for r in per_seed)) for tr in transforms}

    print("\nTEST split, mean (sample sd) over seeds")
    print(f"{'row':<42} {'acc':>16} {'bacc':>16} {'nll':>16}")
    for name, v in rows.items():
        print(f"{name:<42} " + " ".join(f"{v[k]['mean']:>8.4f} ({v[k]['sd']:.4f})" for k in ("test_acc", "test_bacc", "test_nll")))
    print(f"LR non-converged seeds (max_iter {LR_MAX_ITER}): {n_nonconv}")
    pdiffs = [r["pca_logreg_max_abs_prob_diff"] for r in per_seed if r["pca_logreg_max_abs_prob_diff"] is not None]
    if pdiffs:
        print(f"PCA-LR rebuild vs dump: max |dp| over seeds = {max(pdiffs):.3e}")

    out = {"config": {"tag": a.tag, "dataset": "spambase" if dataset == "sb" else "credit_card_uci350",
                      "n_features_raw": int(X.shape[1]), "seeds": a.seeds, "split_sizes": sizes,
                      "feature_sets": {"standardized_raw": "StandardScaler fitted on TRAIN",
                                       **({"log1p_standardized_raw": "log1p first, then StandardScaler fitted on TRAIN"}
                                          if dataset == "sb" else {}),
                                       "stored": "PCA-feature classical models (max_iter=4000) and the VQC, read from the dumps"},
                      "models": {"logreg": f"LogisticRegression(max_iter={LR_MAX_ITER}, random_state=seed)",
                                 "svm_rbf": "SVC(probability=True, default hyperparameters, random_state=seed)"},
                      "metrics": "test accuracy, balanced accuracy, NLL (p clipped to [1e-15, 1]); argmax of probabilities; "
                                 "mean and sample SD (ddof=1) over seeds",
                      "usage": "descriptive; the test split is used once as a descriptive statistic; no gating, no certification",
                      "split_check": "y_test, y_cal, y_dev identical to the dump for every seed",
                      "data_csv": str(SB_CSV if dataset == "sb" else CC_CSV)},
           "provenance": {"script": "scripts/20_analysis/cc_s5_raw_classical.py",
                          "plan": "docs/03_protocols/06_audit_response_plan_v08.md section 3.5",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS")},
           "summary": rows, "lr_nonconverged_seeds": n_nonconv,
           "pca_logreg_rebuild_max_abs_prob_diff": (max(pdiffs) if pdiffs else None),
           "per_seed": per_seed}
    _refuse_existing(out_path)
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    sys.exit(main())
