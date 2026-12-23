# -*- coding: utf-8 -*-
"""Readout-structure variants for the binary VQC (audit response plan v03, section 4.2, path 5).

The circuit body is `cc_core._body` unchanged. Only the measurement differs:

  * "wire0"  : qml.probs(wires=[0]), the original single-wire readout (cc_core.make_qnode).
  * "parity" : <Z (x) ... (x) Z> over all cc_core.N_QUBITS wires; p_even = (1 + e) / 2 is class 0,
               p_odd = (1 - e) / 2 is class 1. Still a two-outcome Bernoulli readout.

`set_readout` only rebinds the module-level name `cc_core.make_qnode`. `cc_core.train_vqc` and
`cc_core.exact_probs` look that name up at call time, so both pick up the chosen readout.
`cc_core.py` itself is not edited.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
import torch

import cc_core

_ORIG_MAKE_QNODE = cc_core.make_qnode          # captured once, at import time


def make_qnode_parity(n_layers: int, interface: str = "torch"):
    """Differentiable (batch, 2) tensor [p_even, p_odd] from <Z^{(x)n}> (n read at call time)."""
    n = cc_core.N_QUBITS
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface=interface, diff_method="backprop")
    def _expval_circuit(x, weights):
        cc_core._body(x, weights, n_layers)
        obs = qml.PauliZ(0)
        for i in range(1, n):
            obs = obs @ qml.PauliZ(i)
        return qml.expval(obs)

    def circuit(x, weights):
        e = _expval_circuit(x, weights)
        if e.ndim == 0:
            e = e.reshape(1)
        return torch.stack([(1.0 + e) / 2.0, (1.0 - e) / 2.0], dim=1)

    return circuit


def set_readout(name: str) -> None:
    """Rebind cc_core.make_qnode to the chosen readout ('wire0' restores the original)."""
    if name == "wire0":
        cc_core.make_qnode = _ORIG_MAKE_QNODE
    elif name == "parity":
        cc_core.make_qnode = make_qnode_parity
    else:
        raise ValueError(f"unknown readout {name!r}; expected 'wire0' or 'parity'")


def _as_weights(weights) -> torch.Tensor:
    if isinstance(weights, torch.Tensor):
        return weights.detach().to(torch.float64)
    return torch.tensor(np.asarray(weights), dtype=torch.float64)


def _popcount_matrix(n: int) -> np.ndarray:
    """(2**n, n + 1) 0/1 matrix mapping a basis-state index to its Hamming weight."""
    idx = np.arange(2 ** n)
    hw = np.zeros(2 ** n, dtype=np.int64)
    for b in range(n):
        hw += (idx >> b) & 1
    m = np.zeros((2 ** n, n + 1), dtype=np.float64)
    m[idx, hw] = 1.0
    return m


def hamming_weight_probs(x: np.ndarray, weights, n_layers: int, chunk: int = 512) -> np.ndarray:
    """(N, n + 1) distribution of the Hamming weight of the full n-qubit measurement outcome.

    Built from qml.probs(wires=range(n)); PennyLane orders wire 0 as the most significant bit,
    which does not matter for a popcount.
    """
    n = cc_core.N_QUBITS
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(xb, w):
        cc_core._body(xb, w, n_layers)
        return qml.probs(wires=range(n))

    w = _as_weights(weights)
    pop = _popcount_matrix(n)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            p = circuit(torch.tensor(np.asarray(x[i: i + chunk]), dtype=torch.float64), w)
            p = np.asarray(p.detach().cpu(), dtype=np.float64)
            if p.ndim == 1:
                p = p[None, :]
            out.append(p @ pop)
    return np.concatenate(out, axis=0)


def wire0_reduced_purity(x: np.ndarray, weights, n_layers: int, chunk: int = 512) -> np.ndarray:
    """Purity Tr(rho_0^2) of the wire-0 reduced state, one value per row of x (in [0.5, 1])."""
    n = cc_core.N_QUBITS
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(xb, w):
        cc_core._body(xb, w, n_layers)
        return qml.density_matrix(wires=[0])

    w = _as_weights(weights)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            rho = circuit(torch.tensor(np.asarray(x[i: i + chunk]), dtype=torch.float64), w)
            rho = np.asarray(rho.detach().cpu())
            if rho.ndim == 2:
                rho = rho[None, :, :]
            out.append(np.real(np.einsum("nij,nji->n", rho, rho)))
    return np.concatenate(out, axis=0)


# ----------------------------------------------------------------------------------
# Training with a selectable checkpoint rule (audit response plan v05, section 4.2.2)
# ----------------------------------------------------------------------------------
def _better(select: str, cand: dict, best: dict | None) -> bool:
    """True if the evaluation record `cand` replaces `best` under the rule `select`.

    Strict comparison in both modes, so ties keep the earliest evaluation:
      "bacc": maximise dev_bacc (the original cc_core.train_vqc rule, `bacc > best`);
      "nll" : minimise dev_nll.
    """
    if select not in ("bacc", "nll"):
        raise ValueError(f"unknown select {select!r}; expected 'bacc' or 'nll'")
    if best is None:
        return True
    if select == "bacc":
        return cand["dev_bacc"] > best["dev_bacc"]
    return cand["dev_nll"] < best["dev_nll"]


def select_from_history(history: list, select: str) -> dict:
    """Pure helper: the history record the rule `select` picks (earliest on ties)."""
    best = None
    for rec in history:
        if _better(select, rec, best):
            best = rec
    if best is None:
        raise ValueError("empty history")
    return best


def train_vqc_select(split, seed: int, n_layers: int = 3, steps: int = 220, lr: float = 0.08,
                     batch: int = 1024, select: str = "bacc", class_weight: bool = False,
                     verbose: bool = False):
    """cc_core.train_vqc with the checkpoint rule as a parameter.

    The loop is a line-by-line copy of cc_core.train_vqc (same seeding, initialisation, Adam,
    minibatch draws, loss, evaluation every 20 steps and at the last step). The only differences:
    the dev NLL is computed at each evaluation from the same forward pass that gives the dev
    balanced accuracy (no random numbers are drawn), and `select` chooses which of the two
    quantities picks the checkpoint. make_qnode is looked up at call time (set_readout works).
    """
    if select not in ("bacc", "nll"):
        raise ValueError(f"unknown select {select!r}; expected 'bacc' or 'nll'")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    circuit = cc_core.make_qnode(n_layers)
    w = (0.1 * torch.randn(cc_core.weight_shape(n_layers), dtype=torch.float64)).requires_grad_(True)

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
    best_rec = None
    best_w = w.detach().clone()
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
                pd = circuit(xd, w)
                pred = pd.argmax(1)
                bacc = cc_core.balanced_accuracy(np.asarray(pred), split.y_dev)
                p_true = pd.gather(1, yd[:, None])[:, 0].clamp_min(1e-12)
                nll = float(-p_true.log().mean())
            rec = {"step": s + 1, "loss": float(loss.detach()), "dev_bacc": bacc, "dev_nll": nll}
            history.append(rec)
            if _better(select, rec, best_rec):
                best_rec = rec
                best_w = w.detach().clone()
            if verbose:
                print(f"    step {s+1:4d}  loss {rec['loss']:.4f}  dev_bacc {bacc:.4f}  "
                      f"dev_nll {nll:.4f}", flush=True)
    return best_w, {"history": history, "select": select,
                    "selected_step": best_rec["step"],
                    "selected_dev_bacc": best_rec["dev_bacc"],
                    "selected_dev_nll": best_rec["dev_nll"],
                    "steps": steps, "lr": lr, "batch": batch, "n_layers": n_layers,
                    "n_params": cc_core.n_vqc_params(n_layers),
                    "class_weight": ([float(c) for c in cw] if cw is not None else None)}
