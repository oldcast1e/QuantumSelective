# -*- coding: utf-8 -*-
"""A7 spike 2 (pre-plan diagnostic): input bandwidth around the production encoding.

Spike 1 (a7_spike_encoding_scale.py) showed that spreading the encoded angles (std-based or
quantile maps) makes the VQC LESS confident on the dev split. This spike checks the remaining
variants around the production encoding e0 = clip(z / max|z|, -1, 1) * pi:

  c<val>  fixed global bandwidth: clip(c * e0, -pi, pi), c in {0.5, 1.5, 2.0}
  ts      trainable input scale per (layer, qubit), initialised at 1 (production scale)

PILOT seeds only (>= 100), train and dev parts only; calibration and test parts are never
evaluated. Prints one JSON line per run and writes nothing under results/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "10_experiments"))
import cc_core as C                                   # noqa: E402
from a7_spike_encoding_scale import build_train_dev, stats   # noqa: E402

N = 8


def make_qnode(n_layers: int, readout: str):
    dev = qml.device("default.qubit", wires=N)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circ(x, weights, scales):
        for l in range(n_layers):
            for i in range(N):
                qml.RY(scales[l, i] * x[:, i], wires=i)
            qml.StronglyEntanglingLayers(weights[l: l + 1], wires=range(N))
        if readout == "parity":
            obs = qml.PauliZ(0)
            for i in range(1, N):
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
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", required=True)            # c0.5 | c1.5 | c2.0 | c1.0 | ts
    ap.add_argument("--readout", default="parity", choices=["wire0", "parity"])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=440)
    a = ap.parse_args()
    if a.seed < 100:
        raise SystemExit("pilot seeds only (>= 100); main seeds 0..19 are reserved")
    torch.set_num_threads(1)
    C.N_QUBITS = N
    sp = build_train_dev(a.seed, N, "e0")
    trainable = a.variant == "ts"
    c = 1.0 if trainable else float(a.variant[1:])
    x_tr = np.clip(c * sp.x_tr, -np.pi, np.pi)
    x_dev = np.clip(c * sp.x_dev, -np.pi, np.pi)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    probs = make_qnode(a.layers, a.readout)
    w = (0.1 * torch.randn((a.layers, N, 3), dtype=torch.float64)).requires_grad_(True)
    s = torch.ones((a.layers, N), dtype=torch.float64, requires_grad=trainable)
    xt = torch.tensor(x_tr, dtype=torch.float64)
    yt = torch.tensor(sp.y_tr, dtype=torch.long)
    xd = torch.tensor(x_dev, dtype=torch.float64)
    yd = torch.tensor(sp.y_dev, dtype=torch.long)
    opt = torch.optim.Adam([w, s] if trainable else [w], lr=0.08)
    best = None
    t0 = time.time()
    n = len(yt)
    for step in range(a.steps):
        idx = rng.choice(n, size=min(1024, n), replace=False)
        opt.zero_grad()
        p = probs(xt[idx], w, s).clamp_min(1e-12)
        loss = torch.nn.functional.nll_loss(p.log(), yt[idx])
        loss.backward()
        opt.step()
        if (step + 1) % 20 == 0 or step == a.steps - 1:
            with torch.no_grad():
                pd_ = probs(xd, w, s)
                nll = float(-pd_.gather(1, yd[:, None])[:, 0].clamp_min(1e-12).log().mean())
            if best is None or nll < best["nll"]:
                best = {"nll": nll, "step": step + 1, "p": np.asarray(pd_.detach(), dtype=np.float64),
                        "s": s.detach().clone().numpy()}
    p_dev = np.clip(best["p"], 0.0, None)
    p_dev = p_dev / p_dev.sum(1, keepdims=True)
    lr = LogisticRegression(max_iter=5000).fit(x_tr, sp.y_tr)
    ang = np.abs(x_tr) / np.pi
    out = {"seed": a.seed, "variant": a.variant, "readout": a.readout, "layers": a.layers, "steps": a.steps,
           "angle_med_over_pi": round(float(np.median(ang)), 3), "selected_step": best["step"],
           "train_loss_last": round(float(loss.detach()), 4),
           "vqc_dev": stats(p_dev, sp.y_dev),
           "logreg_dev": stats(lr.predict_proba(x_dev), sp.y_dev),
           "scale_abs_mean": round(float(np.abs(best["s"]).mean()), 3),
           "scale_abs_max": round(float(np.abs(best["s"]).max()), 3),
           "sec": round(time.time() - t0, 1)}
    print("SPIKE2 " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
