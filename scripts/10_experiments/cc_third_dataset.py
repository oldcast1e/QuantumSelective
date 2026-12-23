# -*- coding: utf-8 -*-
"""Third-dataset split builders for S24 (plan docs/03_protocols/06_audit_response_plan_v14.md, sections 3.2 and 3.3).

Two datasets, both fixed before any calibration or test value is read:
  mg  MAGIC Gamma Telescope, UCI id 159, file magic04.data (10 continuous features + class g/h, no header)
      positive class 1 = hadron "h" (minority), split train 4000 / dev 1500 / cal 6000 / test 7520
  ht  HTRU2, UCI id 372, file HTRU_2.csv (8 continuous features + class 0/1, no header, CR line ends)
      positive class 1 = pulsar (minority), split train 4000 / dev 1500 / cal 6000 / test 6398

The builders follow run_spambase.build_split_sb line by line: three stratified `train_test_split` calls with
random_state=seed in the order test, cal, dev; StandardScaler and PCA(random_state=seed) fitted on the TRAIN rows only;
each component divided by its maximum absolute TRAIN value (0 -> 1), clipped to [-1, 1] and multiplied by pi.

Before a split is built the source file is checked (SystemExit with "STOP" otherwise): SHA-256 equal to the value in the
D: README (plan 3.2), row count, column count, class counts, positive class = minority. Duplicate rows are kept (plan 3.2).
The file location comes from cc_core.DATA_ROOT (environment variable AIMLAB_DATA_ROOT, default
D:/AIMLAB/projects/QuantumSelective/data); SOURCE_FILES and SOURCE_SHA256 are read at call time so a test can point them
at a synthetic file.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import cc_core as C

DATASETS = {
    "mg": {"name": "magic_gamma_uci159", "uci_id": 159, "n_rows": 19020, "n_features": 10,
           "class_counts": {"g": 12332, "h": 6688}, "positive": "h",
           "sizes": {"train": 4000, "dev": 1500, "cal": 6000, "test": 7520}},
    "ht": {"name": "htru2_uci372", "uci_id": 372, "n_rows": 17898, "n_features": 8,
           "class_counts": {"0": 16259, "1": 1639}, "positive": "1",
           "sizes": {"train": 4000, "dev": 1500, "cal": 6000, "test": 6398}},
}
SOURCE_FILES = {
    "mg": C.DATA_ROOT / "external" / "uci_159" / "magic04.data",
    "ht": C.DATA_ROOT / "external" / "uci_372" / "HTRU_2.csv",
}
# recorded in D:/AIMLAB/projects/QuantumSelective/data/external/uci_159/README.md and uci_372/README.md (2026-11-20)
SOURCE_SHA256 = {
    "mg": "e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a",
    "ht": "b13b4d8929e96ecd196e464c1c8a454c3ac2ffa631015f6388957531a9923f59",
}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def source_info(key: str) -> dict:
    """Path and SHA-256 of the source file; STOP if the hash differs from the recorded one."""
    if key not in DATASETS:
        raise SystemExit(f"STOP: unknown third-dataset key {key!r}; expected one of {sorted(DATASETS)}")
    path = Path(SOURCE_FILES[key])
    if not path.exists():
        raise SystemExit(f"STOP: source file {path} is missing")
    sha = sha256_file(path)
    if sha != SOURCE_SHA256[key]:
        raise SystemExit(f"STOP: SHA-256 of {path} is {sha}, expected {SOURCE_SHA256[key]} (README of the download)")
    return {"path": str(path), "sha256": sha}


def load_xy(key: str):
    """(X float64 [n, n_features], y int64 in {0, 1} with 1 = minority class, source info). Checks rows and classes."""
    spec = DATASETS[key]
    src = source_info(key)
    df = pd.read_csv(src["path"], header=None)
    if df.shape != (spec["n_rows"], spec["n_features"] + 1):
        raise SystemExit(f"STOP: {src['path']} has shape {df.shape}, expected "
                         f"({spec['n_rows']}, {spec['n_features'] + 1})")
    lab = df.iloc[:, -1].astype(str).str.strip()
    counts = {str(k): int(v) for k, v in lab.value_counts().items()}
    if counts != spec["class_counts"]:
        raise SystemExit(f"STOP: class counts {counts} differ from {spec['class_counts']}")
    pos = spec["positive"]
    if not all(counts[pos] < v for k, v in counts.items() if k != pos):
        raise SystemExit(f"STOP: positive class {pos!r} is not the minority class {counts}")
    y = (lab == pos).to_numpy().astype(np.int64)
    X = df.iloc[:, :-1].to_numpy().astype(np.float64)
    if int(y.sum()) != counts[pos] or len(y) != spec["n_rows"]:
        raise SystemExit("STOP: label encoding check failed")
    return X, y, src


def build_split(key: str, seed: int, n_components: int = 8) -> C.Split:
    """Stratified train/dev/cal/test split of dataset `key`, run_spambase.build_split_sb's pattern."""
    spec = DATASETS[key]
    sz = spec["sizes"]
    X, y, src = load_xy(key)
    if len(y) != sz["train"] + sz["dev"] + sz["cal"] + sz["test"]:
        raise SystemExit(f"STOP: split sizes {sz} do not add up to {len(y)} rows")

    x_rest, x_test, y_rest, y_test = train_test_split(
        X, y, test_size=sz["test"], random_state=seed, stratify=y)
    x_rest, x_cal, y_rest, y_cal = train_test_split(
        x_rest, y_rest, test_size=sz["cal"], random_state=seed, stratify=y_rest)
    x_tr, x_dev, y_tr, y_dev = train_test_split(
        x_rest, y_rest, test_size=sz["dev"], random_state=seed, stratify=y_rest)

    scaler = StandardScaler().fit(x_tr)
    pca = PCA(n_components=n_components, random_state=seed).fit(scaler.transform(x_tr))
    scale = np.abs(pca.transform(scaler.transform(x_tr))).max(axis=0)
    scale[scale == 0] = 1.0

    def tf(a):
        z = pca.transform(scaler.transform(a))
        return np.clip(z / scale, -1.0, 1.0) * np.pi

    sizes = {"train": len(y_tr), "dev": len(y_dev), "cal": len(y_cal), "test": len(y_test)}
    if sizes != sz:
        raise SystemExit(f"STOP: split sizes {sizes} differ from {sz}")
    return C.Split(
        x_tr=tf(x_tr), y_tr=y_tr, x_dev=tf(x_dev), y_dev=y_dev,
        x_cal=tf(x_cal), y_cal=y_cal, x_test=tf(x_test), y_test=y_test,
        meta={"seed": seed, "n_components": n_components, "dataset": spec["name"], "dataset_key": key,
              "sizes": sizes,
              "pos_rate": {"train": float(y_tr.mean()), "dev": float(y_dev.mean()),
                           "cal": float(y_cal.mean()), "test": float(y_test.mean())},
              "evr": float(pca.explained_variance_ratio_.sum()),
              "source_file": src["path"], "source_sha256": src["sha256"]})


def build_split_mg(seed: int, n_components: int = 8) -> C.Split:
    return build_split("mg", seed, n_components)


def build_split_ht(seed: int, n_components: int = 8) -> C.Split:
    return build_split("ht", seed, n_components)


BUILDERS = {"mg": build_split_mg, "ht": build_split_ht}
