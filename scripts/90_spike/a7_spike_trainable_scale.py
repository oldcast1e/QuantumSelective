# -*- coding: utf-8 -*-
"""A7 spike 3 (pre-plan diagnostic): trainable input scale, both readouts, both datasets.

Spike 2 found that a trainable input scale per (layer, qubit), initialised at the production
scale, lowers the dev NLL and produces confident predictions on two Spambase pilot seeds with
the parity readout. This spike checks the single-wire readout, two more pilot seeds, and the
Credit Card task (12 qubits).

  variant e0   production circuit (scales fixed at 1)
  variant ts   angle of qubit i in layer l is s[l, i] * x_i with s trainable, initialised at 1

PILOT seeds only (>= 100); only the train and dev parts of the split are built and used.
Calibration and test rows are discarded right after the split. Prints one JSON line per run
and writes nothing under results/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "10_experiments"))
import cc_core as C                                           # noqa: E402
import run_spambase as SB                                     # noqa: E402
from a7_spike_encoding_scale import stats                     # noqa: E402


def train_dev(dataset: str, seed: int):
    """Production split and production encoding e0; returns train and dev only."""
    if dataset == "sb":
        df = pd.read_csv(SB.SB_CSV, header=None)
        y = df.iloc[:, -1].to_numpy().astype(np.int64)
        X = df.iloc[:, :-1].to_numpy().astype(np.float64)
        n_dev, n_cal, n_test, n_comp = SB.N_DEV, SB.N_CAL, SB.N_TEST, 8
    else:
        df = pd.read_csv(C.CC_CSV)
        y = df[C.LABEL_COL].to_numpy().astype(np.int64)
        X = df.drop(columns=["ID", C.LABEL_COL]).to_numpy().astype(np.float64)
        n_dev, n_cal, n_comp = C.N_DEV, C.N_CAL, 12
        n_test = len(y) - (C.N_TRAIN + C.N_DEV + C.N_CAL)
    x_rest, _a, y_rest, _b = train_test_split(X, y, test_size=n_test, random_state=seed, stratify=y)
    x_rest, _c, y_rest, _d = train_test_split(x_rest, y_rest, test_size=n_cal, random_state=seed,
                                              stratify=y_rest)
    x_tr, x_dev, y_tr, y_dev = train_test_split(x_rest, y_rest, test_size=n_dev, random_state=seed,
                                                stratify=y_rest)
    del _a, _b, _c, _d                                        # calibration and test rows: never used
    scaler = StandardScaler().fit(x_tr)
    pca = PCA(n_components=n_comp, random_state=seed).fit(scaler.transform(x_tr))
    scale = np.abs(pca.transform(scaler.transform(x_tr))).max(axis=0)
    scale[scale == 0] = 1.0
    tf = lambda a: np.clip(pca.transform(scaler.transform(a)) / scale, -1.0, 1.0) * np.pi
    return tf(x_tr), y_tr, tf(x_dev), y_dev, n_comp


def make_probs(n: int, n_layers: int, readout: str):
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circ(x, weights, scales):
        for l in range(n_layers):
            for i in range(n):
                qml.RY(scales[l, i] * x[:, i], wires=i)
            qml.StronglyEntanglingLayers(weights[l: l + 1], wires=range(n))
        if readout == "parity":
            obs = qml.PauliZ(0)
            for i in range(1, n):
                obs = obs @ qml.PauliZ(i)
            return qml.expval(obs)
        return qml.probs(wires=[0])

    def probs(x, weights, scales):
        out = circ(x, weights, scales)
        if readout == "parity":
            return torch.stack([(1.0 + out) / 2.0, (1.0 - out) / 2.0], dim=1)
        return out

    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["sb", "cc"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", required=True, choices=["e0", "ts"])
    ap.add_argument("--readout", required=True, choices=["wire0", "parity"])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=440)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    if a.seed < 100:
        raise SystemExit("pilot seeds only (>= 100); main seeds 0..19 are reserved")
    torch.set_num_threads(a.threads)
    x_tr, y_tr, x_dev, y_dev, n = train_dev(a.dataset, a.seed)
    trainable = a.variant == "ts"

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    probs = make_probs(n, a.layers, a.readout)
    w = (0.1 * torch.randn((a.layers, n, 3), dtype=torch.float64)).requires_grad_(True)
    s = torch.ones((a.layers, n), dtype=torch.float64, requires_grad=trainable)
    xt = torch.tensor(x_tr, dtype=torch.float64)
    yt = torch.tensor(y_tr, dtype=torch.long)
    xd = torch.tensor(x_dev, dtype=torch.float64)
    yd = torch.tensor(y_dev, dtype=torch.long)
    opt = torch.optim.Adam([w, s] if trainable else [w], lr=0.08)
    best, hist = None, []
    t0 = time.time()
    m = len(yt)
    for step in range(a.steps):
        idx = rng.choice(m, size=min(1024, m), replace=False)
        opt.zero_grad()
        p = probs(xt[idx], w, s).clamp_min(1e-12)
        loss = torch.nn.functional.nll_loss(p.log(), yt[idx])
        loss.backward()
        opt.step()
        if (step + 1) % 20 == 0 or step == a.steps - 1:
            with torch.no_grad():
                parts = [probs(xd[i: i + 1024], w, s) for i in range(0, len(yd), 1024)]
                pd_ = torch.cat(parts, dim=0)
                nll = float(-pd_.gather(1, yd[:, None])[:, 0].clamp_min(1e-12).log().mean())
            hist.append((step + 1, round(nll, 4)))
            if best is None or nll < best["nll"]:
                best = {"nll": nll, "step": step + 1, "p": np.asarray(pd_.detach(), dtype=np.float64),
                        "s": s.detach().clone().numpy()}
    p_dev = np.clip(best["p"], 0.0, None)
    p_dev = p_dev / p_dev.sum(1, keepdims=True)
    lr = LogisticRegression(max_iter=5000).fit(x_tr, y_tr)
    out = {"dataset": a.dataset, "seed": a.seed, "variant": a.variant, "readout": a.readout,
           "layers": a.layers, "steps": a.steps, "selected_step": best["step"],
           "train_loss_last": round(float(loss.detach()), 4),
           "dev_nll_at": hist[::2],
           "vqc_dev": stats(p_dev, y_dev), "logreg_dev": stats(lr.predict_proba(x_dev), y_dev),
           "majority_rate_dev": round(float(max(y_dev.mean(), 1 - y_dev.mean())), 4),
           "dev_acc": round(float((p_dev.argmax(1) == y_dev).mean()), 4),
           "scale_abs_mean": round(float(np.abs(best["s"]).mean()), 3),
           "scale_abs_max": round(float(np.abs(best["s"]).max()), 3),
           "sec": round(time.time() - t0, 1)}
    print("SPIKE3 " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
