# -*- coding: utf-8 -*-
"""Class-weighted trainable input scale VQC (S39; plan docs/03_protocols/06_audit_response_plan_v18b.md, section 1,
with audit docs/05_review/39_fable_audit_plan_v18b.md, changes R6 and R7 and recommendations 1 and 2).

Two changes to cc_tscale.train_vqc_tscale(train_scales=True), nothing else:

  1. loss: class-weighted negative log likelihood. The weights come from the class-1 share pi of the TRAIN labels,
     [1 / (1 - pi), 1 / pi] normalised to sum 2, built in the order of cc_readout.train_vqc_select(class_weight=True)
     (pos = float(y_tr.mean()), reciprocals, divide by the sum, times 2). The training loss is the line of cc_tscale with
     the weights passed: torch.nn.functional.nll_loss(p.log(), y, weight=cw), i.e. the weighted mean.
  2. checkpoint: the evaluation step with the smallest dev class-weighted NLL
        dev_wnll = sum_i w(y_i) l_i / sum_i w(y_i),   l_i = -log max(p_{y_i}(x_i), 1e-12),
     computed by this formula directly (weighted_nll), not by nll_loss (audit R7: with weights [1, 1] the formula gives the
     main model's dev_nll bit for bit, nll_loss does not). Ties: earlier step (strict comparison in this module;
     cc_readout._better accepts "bacc" and "nll" only). The evaluation schedule is unchanged (every 20 steps and the last).

Recorded besides (audit R7 and recommendation 1): every evaluation also stores the unweighted dev_nll with the main model's
formula; info["selected_step_by_dev_nll"] is the dev_nll argmin (ties: earlier); info["alt_checkpoint"] holds the weights
and scales of that step (the runner writes them to a side file and removes them from the info dict before it is saved).

Unchanged (imported, never copied or edited): the circuit cc_tscale._body_tscale via cc_tscale.make_qnode_tscale
(RY(s[l, i] * x_i) then StronglyEntanglingLayers, scales initialised at 1), readout, Adam with one learning rate on the
weights and the scales, seeding (torch.manual_seed(seed), np.random.default_rng(seed), weight initialisation is the first
draw), minibatch draws, the 1e-12 probability floor, exact probabilities (cc_tscale.exact_probs_tscale).

`class_weights` is looked up at call time, so a test can force [1, 1]; the weight and scale trajectories then equal
cc_tscale.train_vqc_tscale bit for bit at the same torch thread count (contract test (i)).

Reproducibility: as in cc_tscale, trained weights are reproducible bit for bit only at the same torch thread count.
"""
from __future__ import annotations

import numpy as np
import torch

import cc_core as C
import cc_tscale as T

SELECT = "wnll"
ALT_SELECT = "nll"
PROB_FLOOR = 1e-12


# ----------------------------------------------------------------------------------
# class weights and weighted NLL
# ----------------------------------------------------------------------------------
def class_weights(y_tr) -> torch.Tensor:
    """[1 / (1 - pi), 1 / pi] / sum * 2 with pi = mean of the train labels (cc_readout.train_vqc_select, same order)."""
    y = np.asarray(y_tr)
    if y.ndim != 1 or len(y) == 0 or not np.isin(y, (0, 1)).all():
        raise ValueError("class_weights needs a non-empty 1-d array of 0/1 labels")
    pos = float(y.mean())
    if not 0.0 < pos < 1.0:
        raise ValueError(f"class_weights needs both classes in the train labels (class-1 share {pos})")
    cw = torch.tensor([1.0 / (1.0 - pos), 1.0 / pos], dtype=torch.float64)
    cw = cw / cw.sum() * 2.0
    return cw


def weighted_nll(p: torch.Tensor, y: torch.Tensor, cw: torch.Tensor) -> torch.Tensor:
    """sum_i w(y_i) l_i / sum_i w(y_i) with l_i = -log max(p_i[y_i], 1e-12), written out (not nll_loss).

    p: (N, 2) class probabilities, y: (N,) long labels, cw: (2,) class weights. With cw = [1, 1] the value equals the
    main model's dev_nll, -log(max(p_true, 1e-12)).mean(), bit for bit.
    """
    p_true = p.gather(1, y[:, None])[:, 0].clamp_min(PROB_FLOOR)
    wy = cw[y]
    return (wy * -p_true.log()).sum() / wy.sum()


def weighted_nll_np(p: np.ndarray, y: np.ndarray, cw) -> float:
    """NumPy recomputation of weighted_nll from stored probabilities (used by the runner's --verify)."""
    y = np.asarray(y).astype(int)
    w = np.asarray(cw, dtype=np.float64)[y]
    lp = np.log(np.clip(np.asarray(p, dtype=np.float64)[np.arange(len(y)), y], PROB_FLOOR, None))
    return float(-(w * lp).sum() / w.sum())


def _better(key: str, cand: dict, best: dict | None) -> bool:
    """Strictly smaller cand[key] replaces the best record, so ties keep the earliest evaluation."""
    if key not in ("dev_wnll", "dev_nll"):
        raise ValueError(f"unknown criterion {key!r}; expected 'dev_wnll' or 'dev_nll'")
    return best is None or cand[key] < best[key]


def select_from_history(history: list, key: str = "dev_wnll") -> dict:
    """Pure helper: the history record with the smallest value of `key` (earliest on ties)."""
    best = None
    for rec in history:
        if _better(key, rec, best):
            best = rec
    if best is None:
        raise ValueError("empty history")
    return best


# ----------------------------------------------------------------------------------
# training (line-by-line analogue of cc_tscale.train_vqc_tscale(train_scales=True))
# ----------------------------------------------------------------------------------
def train_vqc_tscale_cw(split, seed: int, n_layers: int, steps: int, lr: float = 0.08,
                        batch: int = 1024, readout: str = "wire0", verbose: bool = False):
    """Minibatch Adam on the class-weighted NLL; checkpoint with the smallest dev_wnll (ties: earlier step).

    n_layers and steps have no defaults (audit trap 2: cc_tscale's default of 440 steps is wrong for Credit Card).
    Returns (best_weights, best_scales, info); info["alt_checkpoint"] = {"select": "nll", "step", "weights", "scales"}
    is the dev_nll checkpoint (tensors; not JSON).
    """
    T._check_readout(readout)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    circuit = T.make_qnode_tscale(n_layers, readout)
    w = (0.1 * torch.randn(C.weight_shape(n_layers), dtype=torch.float64)).requires_grad_(True)
    s = torch.ones(T.scale_shape(n_layers), dtype=torch.float64).requires_grad_(True)

    xt = torch.tensor(split.x_tr, dtype=torch.float64)
    yt = torch.tensor(split.y_tr, dtype=torch.long)
    xd = torch.tensor(split.x_dev, dtype=torch.float64)
    yd = torch.tensor(split.y_dev, dtype=torch.long)

    cw = class_weights(split.y_tr)                       # change 1: class weights from the train labels

    opt = torch.optim.Adam([w, s], lr=lr)
    best_rec = None
    best_w = w.detach().clone()
    best_s = s.detach().clone()
    alt_rec = None                                       # dev_nll checkpoint, kept for the side file
    alt_w = w.detach().clone()
    alt_s = s.detach().clone()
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
                wnll = float(weighted_nll(pd, yd, cw))
            rec = {"step": st + 1, "loss": float(loss.detach()), "dev_wnll": wnll, "dev_nll": nll, "dev_bacc": bacc}
            history.append(rec)
            if _better("dev_wnll", rec, best_rec):        # change 2: dev class-weighted NLL checkpoint
                best_rec = rec
                best_w = w.detach().clone()
                best_s = s.detach().clone()
            if _better("dev_nll", rec, alt_rec):
                alt_rec = rec
                alt_w = w.detach().clone()
                alt_s = s.detach().clone()
            if verbose:
                print(f"    step {st+1:4d}  loss {rec['loss']:.4f}  dev_wnll {wnll:.4f}  dev_nll {nll:.4f}  "
                      f"dev_bacc {bacc:.4f}", flush=True)
    n_w = C.n_vqc_params(n_layers)
    n_s = T.n_scale_params(n_layers)
    return best_w, best_s, {"history": history, "select": SELECT,
                            "selected_step": best_rec["step"],
                            "selected_dev_wnll": best_rec["dev_wnll"],
                            "selected_dev_nll": best_rec["dev_nll"],
                            "selected_dev_bacc": best_rec["dev_bacc"],
                            "selected_step_by_dev_nll": alt_rec["step"],
                            "steps": steps, "lr": lr, "batch": batch, "n_layers": n_layers,
                            "n_params": n_w + n_s, "n_params_weights": n_w, "n_params_scales": n_s,
                            "train_scales": True, "readout": readout,
                            "class_weight": [float(c) for c in cw],
                            "class_weight_pos_rate": float(np.asarray(split.y_tr).mean()),
                            "scale_summary": T.scale_summary(best_s),
                            "torch_threads": torch.get_num_threads(),
                            "alt_checkpoint": {"select": ALT_SELECT, "step": alt_rec["step"],
                                               "weights": alt_w, "scales": alt_s}}
