# -*- coding: utf-8 -*-
"""Trainable input scale VQC (audit response plan v08, section 3.4, S4).

One change to the binary VQC of cc_core / cc_readout: in re-uploading layer l the angle of qubit i is
s[l, i] * x_i, where the scale tensor s (shape (n_layers, n_qubits)) is trainable and initialised at 1.

  cc_core._body              : AngleEmbedding(x, rotation="Y") then StronglyEntanglingLayers, per layer
  _body_tscale (this module) : RY(s[l, i] * x[:, i]) on every wire i, then StronglyEntanglingLayers

Everything else is unchanged: readouts "wire0" (qml.probs(wires=[0])) and "parity" ([p_even, p_odd]
from <Z x ... x Z>, exactly as cc_readout.make_qnode_parity), seeding, weight initialisation, Adam,
minibatch draws, NLL loss without class weights, evaluation every 20 steps and at the last step,
checkpoint with the smallest dev NLL (ties: earlier step; cc_readout._better is reused).

With scales fixed at 1 the angles s * x equal x bit for bit (1.0 * v == v in IEEE arithmetic), so the
forward pass and, with train_scales=False, the whole weight trajectory match
cc_readout.train_vqc_select(select="nll") (contract tests (i) and (ii)).

Reproducibility: trained weights are reproducible bit for bit only at the same torch thread count.
A forward pass differs by about 1e-16 between thread counts, and Adam amplifies this; the existing
train_vqc_select differs from itself by 5.6e-9 to 4.8e-8 between 1 and 2 threads after 1 to 40 steps
(measured 2026-11-14). The thread count is therefore stored in the info dict (`torch_threads`).

The number of qubits is read from cc_core.N_QUBITS when a circuit is built. cc_core and cc_readout
are imported, never edited.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
import torch

import cc_core as C
import cc_readout as R

READOUTS = ("wire0", "parity")
SCHEMA_VERSION = "tscale-v1"


# ----------------------------------------------------------------------------------
# shapes
# ----------------------------------------------------------------------------------
def scale_shape(n_layers: int) -> tuple:
    return (n_layers, C.N_QUBITS)


def n_scale_params(n_layers: int) -> int:
    return int(np.prod(scale_shape(n_layers)))


def _check_readout(readout: str) -> None:
    if readout not in READOUTS:
        raise ValueError(f"unknown readout {readout!r}; expected one of {READOUTS}")


def _as_t(a) -> torch.Tensor:
    if isinstance(a, torch.Tensor):
        return a.detach().to(torch.float64)
    return torch.tensor(np.asarray(a), dtype=torch.float64)


# ----------------------------------------------------------------------------------
# circuit
# ----------------------------------------------------------------------------------
def _body_tscale(x, weights, scales, n_layers: int, n: int) -> None:
    for l in range(n_layers):
        for i in range(n):
            qml.RY(scales[l, i] * x[..., i], wires=i)
        qml.StronglyEntanglingLayers(weights[l: l + 1], wires=range(n))


def make_qnode_tscale(n_layers: int, readout: str):
    """Differentiable circuit(x, weights, scales) -> (batch, 2) tensor [p_class0, p_class1].

    x: (batch, n) angles, weights: (n_layers, n, 3), scales: (n_layers, n); n = cc_core.N_QUBITS
    read now. 'wire0' returns qml.probs(wires=[0]); 'parity' returns [(1 + e) / 2, (1 - e) / 2]
    with e = <Z (x) ... (x) Z> over all n wires, as cc_readout.make_qnode_parity does.
    """
    _check_readout(readout)
    n = C.N_QUBITS
    dev = qml.device("default.qubit", wires=n)

    if readout == "wire0":
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(x, weights, scales):
            _body_tscale(x, weights, scales, n_layers, n)
            return qml.probs(wires=[0])

        return circuit

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def _expval_circuit(x, weights, scales):
        _body_tscale(x, weights, scales, n_layers, n)
        obs = qml.PauliZ(0)
        for i in range(1, n):
            obs = obs @ qml.PauliZ(i)
        return qml.expval(obs)

    def circuit(x, weights, scales):
        e = _expval_circuit(x, weights, scales)
        if e.ndim == 0:
            e = e.reshape(1)
        return torch.stack([(1.0 + e) / 2.0, (1.0 - e) / 2.0], dim=1)

    return circuit


# ----------------------------------------------------------------------------------
# training (line-by-line analogue of cc_readout.train_vqc_select(select="nll"))
# ----------------------------------------------------------------------------------
def scale_summary(scales) -> dict:
    s = np.asarray(_as_t(scales))
    return {"mean": float(s.mean()), "min": float(s.min()), "max": float(s.max()),
            "abs_max": float(np.abs(s).max()), "max_abs_change_from_1": float(np.abs(s - 1.0).max()),
            "all_equal_1": bool(np.all(s == 1.0))}


def train_vqc_tscale(split, seed: int, n_layers: int = 3, steps: int = 440, lr: float = 0.08,
                     batch: int = 1024, readout: str = "wire0", train_scales: bool = True,
                     verbose: bool = False):
    """Minibatch Adam on the NLL; checkpoint with the smallest dev NLL (ties: earlier step).

    Same seeding (torch.manual_seed, np.random.default_rng), same weight initialisation drawn first
    (0.1 * torch.randn), same minibatch draws and the same evaluation schedule as
    cc_readout.train_vqc_select(select="nll", class_weight=False). The scales start at 1 and draw no
    random numbers. One Adam optimiser with one learning rate holds the weights and, if
    train_scales, the scales. With train_scales=False the optimiser holds the weights only.

    Returns (best_weights, best_scales, info).
    """
    _check_readout(readout)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    circuit = make_qnode_tscale(n_layers, readout)
    w = (0.1 * torch.randn(C.weight_shape(n_layers), dtype=torch.float64)).requires_grad_(True)
    s = torch.ones(scale_shape(n_layers), dtype=torch.float64).requires_grad_(bool(train_scales))

    xt = torch.tensor(split.x_tr, dtype=torch.float64)
    yt = torch.tensor(split.y_tr, dtype=torch.long)
    xd = torch.tensor(split.x_dev, dtype=torch.float64)
    yd = torch.tensor(split.y_dev, dtype=torch.long)

    cw = None                                            # no class weights (class_weight=False)

    opt = torch.optim.Adam([w, s] if train_scales else [w], lr=lr)
    best_rec = None
    best_w = w.detach().clone()
    best_s = s.detach().clone()
    history = []
    n = len(yt)
    for st in range(steps):
        idx = rng.choice(n, size=min(batch, n), replace=False)
        opt.zero_grad()
        p = circuit(xt[idx], w, s).clamp_min(1e-12)
        loss = torch.nn.functional.nll_loss(p.log(), yt[idx], weight=cw)
        loss.backward()
        opt.step()
        if (st + 1) % 20 == 0 or st == steps - 1:
            with torch.no_grad():
                pd = circuit(xd, w, s)
                pred = pd.argmax(1)
                bacc = C.balanced_accuracy(np.asarray(pred), split.y_dev)
                p_true = pd.gather(1, yd[:, None])[:, 0].clamp_min(1e-12)
                nll = float(-p_true.log().mean())
            rec = {"step": st + 1, "loss": float(loss.detach()), "dev_bacc": bacc, "dev_nll": nll}
            history.append(rec)
            if R._better("nll", rec, best_rec):
                best_rec = rec
                best_w = w.detach().clone()
                best_s = s.detach().clone()
            if verbose:
                print(f"    step {st+1:4d}  loss {rec['loss']:.4f}  dev_bacc {bacc:.4f}  "
                      f"dev_nll {nll:.4f}", flush=True)
    n_w = C.n_vqc_params(n_layers)
    n_s = n_scale_params(n_layers) if train_scales else 0
    return best_w, best_s, {"history": history, "select": "nll",
                            "selected_step": best_rec["step"],
                            "selected_dev_bacc": best_rec["dev_bacc"],
                            "selected_dev_nll": best_rec["dev_nll"],
                            "steps": steps, "lr": lr, "batch": batch, "n_layers": n_layers,
                            "n_params": n_w + n_s, "n_params_weights": n_w, "n_params_scales": n_s,
                            "train_scales": bool(train_scales), "readout": readout,
                            "class_weight": None, "scale_summary": scale_summary(best_s),
                            "torch_threads": torch.get_num_threads()}


# ----------------------------------------------------------------------------------
# exact probabilities (mirror cc_core.exact_probs and cc_readout.hamming_weight_probs)
# ----------------------------------------------------------------------------------
def exact_probs_tscale(x: np.ndarray, weights, scales, n_layers: int, readout: str,
                       chunk: int = 2048) -> np.ndarray:
    """(N, 2) class probabilities, clipped at 0 and renormalised as cc_core.exact_probs does."""
    circuit = make_qnode_tscale(n_layers, readout)
    w, s = _as_t(weights), _as_t(scales)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            p = circuit(torch.tensor(np.asarray(x[i: i + chunk]), dtype=torch.float64), w, s)
            out.append(np.asarray(p.detach().cpu(), dtype=np.float64))
    p = np.concatenate(out, axis=0)
    p = np.clip(p.real if np.iscomplexobj(p) else p, 0.0, None)
    return p / p.sum(axis=1, keepdims=True)


def hamming_weight_probs_tscale(x: np.ndarray, weights, scales, n_layers: int,
                                chunk: int = 512) -> np.ndarray:
    """(N, n + 1) distribution of the Hamming weight of the full n-qubit outcome (same scales)."""
    n = C.N_QUBITS
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(xb, w, s):
        _body_tscale(xb, w, s, n_layers, n)
        return qml.probs(wires=range(n))

    w, s = _as_t(weights), _as_t(scales)
    pop = R._popcount_matrix(n)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            p = circuit(torch.tensor(np.asarray(x[i: i + chunk]), dtype=torch.float64), w, s)
            p = np.asarray(p.detach().cpu(), dtype=np.float64)
            if p.ndim == 1:
                p = p[None, :]
            out.append(p @ pop)
    return np.concatenate(out, axis=0)


def dev_nll(p: np.ndarray, y: np.ndarray) -> float:
    """Mean NLL of the true class with the same 1e-12 floor as the training loop."""
    y = np.asarray(y).astype(int)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())
