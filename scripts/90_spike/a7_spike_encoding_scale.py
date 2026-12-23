# -*- coding: utf-8 -*-
"""A7 spike (pre-plan diagnostic): does the input-angle scale limit the VQC's confidence?

Observation that motivates it (TRAIN features only): the production encoding divides each PCA
score by its TRAIN max-abs value, so on heavy-tailed data most encoded angles sit near zero
(Spambase: 79% of entries within 0.1*pi; Credit Card: 89%).

This spike uses PILOT seeds (>= 100, never among the main seeds 0..19) and ONLY the train and
dev parts of those splits. The calibration and test parts are never evaluated here. It prints
one JSON line per run and writes nothing under results/.

Encodings (all fitted on TRAIN only, label-free):
  e0    production: clip(z / max|z|, -1, 1) * pi
  s2h   clip(z / (2 sigma), -1, 1) * pi/2      (range [-pi/2, pi/2])
  s2p   clip(z / (2 sigma), -1, 1) * pi        (range [-pi, pi])
  q0p   empirical-CDF (quantile) map to [0, pi]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "10_experiments"))
import cc_core as C            # noqa: E402
import cc_readout as R         # noqa: E402
import run_spambase as SB      # noqa: E402


def build_train_dev(seed: int, n_components: int, enc: str):
    """Same stratified split as run_spambase.build_split_sb; returns train/dev only."""
    df = pd.read_csv(SB.SB_CSV, header=None)
    y = df.iloc[:, -1].to_numpy().astype(np.int64)
    X = df.iloc[:, :-1].to_numpy().astype(np.float64)
    x_rest, _x_test, y_rest, _y_test = train_test_split(
        X, y, test_size=SB.N_TEST, random_state=seed, stratify=y)
    x_rest, _x_cal, y_rest, _y_cal = train_test_split(
        x_rest, y_rest, test_size=SB.N_CAL, random_state=seed, stratify=y_rest)
    x_tr, x_dev, y_tr, y_dev = train_test_split(
        x_rest, y_rest, test_size=SB.N_DEV, random_state=seed, stratify=y_rest)
    del _x_test, _y_test, _x_cal, _y_cal          # never used in this spike

    scaler = StandardScaler().fit(x_tr)
    pca = PCA(n_components=n_components, random_state=seed).fit(scaler.transform(x_tr))
    z_tr = pca.transform(scaler.transform(x_tr))

    if enc == "e0":
        scale = np.abs(z_tr).max(axis=0)
        scale[scale == 0] = 1.0
        tf = lambda a: np.clip(pca.transform(scaler.transform(a)) / scale, -1.0, 1.0) * np.pi
    elif enc in ("s2h", "s2p"):
        sd = z_tr.std(axis=0)
        sd[sd == 0] = 1.0
        amp = np.pi / 2 if enc == "s2h" else np.pi
        tf = lambda a: np.clip(pca.transform(scaler.transform(a)) / (2.0 * sd), -1.0, 1.0) * amp
    elif enc == "q0p":
        qt = QuantileTransformer(n_quantiles=min(1000, len(z_tr)), output_distribution="uniform",
                                 random_state=seed).fit(z_tr)
        tf = lambda a: qt.transform(pca.transform(scaler.transform(a))) * np.pi
    else:
        raise ValueError(enc)
    return C.Split(x_tr=tf(x_tr), y_tr=y_tr, x_dev=tf(x_dev), y_dev=y_dev,
                   x_cal=None, y_cal=None, x_test=None, y_test=None, meta={"seed": seed, "enc": enc})


def stats(p: np.ndarray, y: np.ndarray) -> dict:
    m = np.abs(2 * p[:, 1] - 1)
    pred = p.argmax(1)
    bacc = 0.5 * ((pred[y == 0] == 0).mean() + (pred[y == 1] == 1).mean())
    nll = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))
    return {"bacc": round(float(bacc), 4), "nll": round(nll, 4), "m_mean": round(float(m.mean()), 3),
            "m_gt09": round(float((m > 0.9).mean()), 3), "m_lt02": round(float((m < 0.2).mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--enc", required=True, choices=["e0", "s2h", "s2p", "q0p"])
    ap.add_argument("--readout", required=True, choices=["wire0", "parity"])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=440)
    a = ap.parse_args()
    if a.seed < 100:
        raise SystemExit("pilot seeds only (>= 100); main seeds 0..19 are reserved")
    torch.set_num_threads(1)
    C.N_QUBITS = 8
    R.set_readout(a.readout)
    sp = build_train_dev(a.seed, 8, a.enc)
    ang = np.abs(sp.x_tr) / np.pi
    t0 = time.time()
    w, info = R.train_vqc_select(sp, a.seed, n_layers=a.layers, steps=a.steps, select="nll",
                                 class_weight=False, verbose=False)
    p_dev = C.exact_probs(sp.x_dev, w, a.layers)
    lr = LogisticRegression(max_iter=5000).fit(sp.x_tr, sp.y_tr)
    out = {"seed": a.seed, "enc": a.enc, "readout": a.readout, "layers": a.layers, "steps": a.steps,
           "angle_med_over_pi": round(float(np.median(ang)), 3),
           "angle_frac_lt_0.1pi": round(float((ang < 0.1).mean()), 3),
           "selected_step": info["selected_step"],
           "train_loss_last": round(info["history"][-1]["loss"], 4),
           "vqc_dev": stats(p_dev, sp.y_dev),
           "logreg_dev": stats(lr.predict_proba(sp.x_dev), sp.y_dev),
           "sec": round(time.time() - t0, 1)}
    print("SPIKE " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
