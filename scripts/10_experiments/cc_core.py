# -*- coding: utf-8 -*-
"""Credit Card (UCI 350) binary VQC core for the TNNLS extension.

Differs from sqa_core (digits, 4-class) in three ways that matter:
  * binary task  -> single readout wire, K = 2  (Hoeffding on the margin is rigorous & tight)
  * train / dev / cal / test four-way split (cal is the risk-control calibration set)
  * class-weighted loss (the task is 22% positive; plain NLL collapses to the majority class)

Data lives on D: per the lab rule for externally downloaded datasets.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

DATA_ROOT = Path(os.environ.get("AIMLAB_DATA_ROOT", "D:/AIMLAB/projects/QuantumSelective/data"))
CC_CSV = DATA_ROOT / "external" / "uci_350" / "default_of_credit_card_clients.csv"

N_QUBITS = 8
READOUT_WIRES = [0]          # binary readout -> K = 2
N_CLASSES = 2
LABEL_COL = "default payment next month"

# four-way split sizes (sum = 30,000); cal = 10,000 is the size the power analysis cleared
N_TRAIN, N_DEV, N_CAL, N_TEST = 6000, 2000, 10000, 12000


def provenance() -> dict:
    import sklearn
    return {
        "python": os.sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "pennylane": qml.__version__,
        "sklearn": sklearn.__version__,
        "data_csv": str(CC_CSV),
    }


# ----------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------
class Split:
    __slots__ = ("x_tr", "y_tr", "x_dev", "y_dev", "x_cal", "y_cal", "x_test", "y_test", "meta")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def build_split(seed: int, n_components: int = N_QUBITS, subsample: int | None = None) -> Split:
    """Stratified train/dev/cal/test, StandardScaler + PCA fit on TRAIN ONLY."""
    import pandas as pd

    df = pd.read_csv(CC_CSV)
    y = df[LABEL_COL].to_numpy().astype(np.int64)
    X = df.drop(columns=["ID", LABEL_COL]).to_numpy().astype(np.float64)

    if subsample is not None and subsample < len(y):
        X, _, y, _ = train_test_split(X, y, train_size=subsample, random_state=seed, stratify=y)

    n_tr, n_dev, n_cal = N_TRAIN, N_DEV, N_CAL
    if subsample is not None:                      # scale the split down proportionally
        f = len(y) / 30000.0
        n_tr, n_dev, n_cal = int(N_TRAIN * f), int(N_DEV * f), int(N_CAL * f)

    x_rest, x_test, y_rest, y_test = train_test_split(
        X, y, test_size=len(y) - (n_tr + n_dev + n_cal), random_state=seed, stratify=y)
    x_rest, x_cal, y_rest, y_cal = train_test_split(
        x_rest, y_rest, test_size=n_cal, random_state=seed, stratify=y_rest)
    x_tr, x_dev, y_tr, y_dev = train_test_split(
        x_rest, y_rest, test_size=n_dev, random_state=seed, stratify=y_rest)

    scaler = StandardScaler().fit(x_tr)
    pca = PCA(n_components=n_components, random_state=seed).fit(scaler.transform(x_tr))

    def tf(a):
        z = pca.transform(scaler.transform(a))
        # angle encoding wants a bounded range; scale to roughly [-pi, pi] using TRAIN stats
        return np.clip(z / tf.scale, -1.0, 1.0) * np.pi

    tf.scale = np.abs(pca.transform(scaler.transform(x_tr))).max(axis=0)
    tf.scale[tf.scale == 0] = 1.0

    return Split(
        x_tr=tf(x_tr), y_tr=y_tr, x_dev=tf(x_dev), y_dev=y_dev,
        x_cal=tf(x_cal), y_cal=y_cal, x_test=tf(x_test), y_test=y_test,
        meta={"seed": seed, "n_components": n_components,
              "sizes": {"train": len(y_tr), "dev": len(y_dev), "cal": len(y_cal), "test": len(y_test)},
              "pos_rate": {"train": float(y_tr.mean()), "dev": float(y_dev.mean()),
                           "cal": float(y_cal.mean()), "test": float(y_test.mean())},
              "evr": float(pca.explained_variance_ratio_.sum())})


# ----------------------------------------------------------------------------------
# circuit
# ----------------------------------------------------------------------------------
def _body(x, weights, n_layers):
    for l in range(n_layers):
        qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
        qml.StronglyEntanglingLayers(weights[l: l + 1], wires=range(N_QUBITS))


def make_qnode(n_layers: int, interface: str = "torch"):
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface=interface, diff_method="backprop")
    def circuit(x, weights):
        _body(x, weights, n_layers)
        return qml.probs(wires=READOUT_WIRES)

    return circuit


def weight_shape(n_layers: int):
    return (n_layers, N_QUBITS, 3)


def n_vqc_params(n_layers: int) -> int:
    return int(np.prod(weight_shape(n_layers)))


def train_vqc(split: Split, seed: int, n_layers: int = 3, steps: int = 220, lr: float = 0.08,
              batch: int = 1024, verbose: bool = True, class_weight: bool = True):
    """Minibatch Adam NLL. Model selection on dev balanced accuracy.

    class_weight=True up-weights the 22% minority class. That raises balanced accuracy but
    (measured 2026-11-09) wrecks the confidence ordering: the model becomes confidently wrong
    on predicted-positives (56% base error), which drags the pooled selective-risk curve up.
    class_weight=False leaves imbalance to the selective-prediction layer instead.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    circuit = make_qnode(n_layers)
    w = (0.1 * torch.randn(weight_shape(n_layers), dtype=torch.float64)).requires_grad_(True)

    xt = torch.tensor(split.x_tr, dtype=torch.float64)
    yt = torch.tensor(split.y_tr, dtype=torch.long)
    xd = torch.tensor(split.x_dev, dtype=torch.float64)
    yd = torch.tensor(split.y_dev, dtype=torch.long)

    if class_weight:
        pos = float(split.y_tr.mean())
        cw = torch.tensor([1.0 / (1.0 - pos), 1.0 / pos], dtype=torch.float64)
        cw = cw / cw.sum() * 2.0
    else:
        cw = None

    opt = torch.optim.Adam([w], lr=lr)
    best = (-1.0, w.detach().clone(), -1)
    history = []
    n = len(yt)
    for s in range(steps):
        idx = rng.choice(n, size=min(batch, n), replace=False)
        opt.zero_grad()
        p = circuit(xt[idx], w).clamp_min(1e-12)
        loss = torch.nn.functional.nll_loss(p.log(), yt[idx], weight=cw)
        loss.backward()
        opt.step()
        if (s + 1) % 20 == 0 or s == steps - 1:
            with torch.no_grad():
                pred = circuit(xd, w).argmax(1)
                bacc = balanced_accuracy(np.asarray(pred), split.y_dev)
            history.append({"step": s + 1, "loss": float(loss), "dev_bacc": bacc})
            if bacc > best[0]:
                best = (bacc, w.detach().clone(), s + 1)
            if verbose:
                print(f"    step {s+1:4d}  loss {float(loss):.4f}  dev_bacc {bacc:.4f}", flush=True)
    return best[1], {"history": history, "selected_dev_bacc": best[0], "selected_step": best[2],
                     "steps": steps, "lr": lr, "batch": batch, "n_layers": n_layers,
                     "n_params": n_vqc_params(n_layers),
                     "class_weight": ([float(c) for c in cw] if cw is not None else None)}


def exact_probs(x: np.ndarray, w: torch.Tensor, n_layers: int, chunk: int = 2048) -> np.ndarray:
    circuit = make_qnode(n_layers)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            p = circuit(torch.tensor(x[i: i + chunk], dtype=torch.float64), w)
            out.append(np.asarray(p.detach().cpu(), dtype=np.float64))
    p = np.concatenate(out, axis=0)
    p = np.clip(p.real if np.iscomplexobj(p) else p, 0.0, None)
    return p / p.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------------
# classical arms on the SAME PCA-8 features (fair comparison)
# ----------------------------------------------------------------------------------
def classical_baselines(split: Split, seed: int, class_weight: bool = True) -> dict:
    cwarg = "balanced" if class_weight else None
    out = {}
    lr = LogisticRegression(max_iter=4000, class_weight=cwarg, random_state=seed)
    lr.fit(split.x_tr, split.y_tr)
    out["logreg"] = {
        "p_cal": lr.predict_proba(split.x_cal), "p_test": lr.predict_proba(split.x_test),
        "n_params": int(split.x_tr.shape[1] + 1)}
    sv = SVC(probability=True, class_weight=cwarg, random_state=seed)
    sv.fit(split.x_tr, split.y_tr)
    out["svm_rbf"] = {
        "p_cal": sv.predict_proba(split.x_cal), "p_test": sv.predict_proba(split.x_test),
        "n_params": int(sv.n_support_.sum())}
    return out


# ----------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------
def balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    rec = []
    for c in (0, 1):
        m = y == c
        if m.sum() == 0:
            continue
        rec.append(float((pred[m] == c).mean()))
    return float(np.mean(rec))


def margin_from_probs(p: np.ndarray) -> np.ndarray:
    """Binary margin |p1 - p0| = top1 - top2 for K = 2."""
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


def dump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
