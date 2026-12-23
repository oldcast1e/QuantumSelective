# -*- coding: utf-8 -*-
"""Contract tests V1-V4 (+ smoke, purity) for the readout module (plan v03, section 4.2).

V2 needs results/instances/cc_sb_w0chk_seed0.npz, produced once by
`run_readout.py --dataset sb --readout wire0 --seeds 0 --tag sb_w0chk`; it is skipped if absent.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "10_experiments"))

import cc_core as C                       # noqa: E402
import cc_readout as R                    # noqa: E402
from run_spambase import build_split_sb   # noqa: E402

INST = ROOT / "results" / "instances"


@pytest.fixture(autouse=True)
def _restore_state():
    nq = C.N_QUBITS
    yield
    R.set_readout("wire0")
    C.N_QUBITS = nq


def _load(name):
    return np.load(INST / name)


def _margin(p):
    return np.abs(p[:, 1] - p[:, 0])


# ---------------------------------------------------------------- V1
@pytest.mark.parametrize("name,nq,dataset", [("cc_sb_seed0.npz", 8, "sb"),
                                             ("cc_q12_seed0.npz", 12, "cc")])
def test_v1_wire0_reproduces_stored_probs(name, nq, dataset):
    C.N_QUBITS = nq
    R.set_readout("wire0")
    z = _load(name)
    w = torch.tensor(z["weights"], dtype=torch.float64)
    L = int(z["n_layers"])
    sp = build_split_sb(0, nq) if dataset == "sb" else C.build_split(0, n_components=nq, subsample=None)
    for part in ("dev", "cal", "test"):
        p = C.exact_probs(getattr(sp, f"x_{part}"), w, L)
        assert np.abs(p - z[f"p_exact_{part}"]).max() < 1e-12, (name, part)


# ---------------------------------------------------------------- V2
def test_v2_retrain_reproduces_stored_sb_seed0():
    f = INST / "cc_sb_w0chk_seed0.npz"
    if not f.exists():
        pytest.skip("cc_sb_w0chk_seed0.npz not produced yet")
    a, b = np.load(f), _load("cc_sb_seed0.npz")
    assert np.abs(a["weights"] - b["weights"]).max() < 1e-8
    for part in ("dev", "cal", "test"):
        assert np.abs(a[f"p_exact_{part}"] - b[f"p_exact_{part}"]).max() < 1e-8, part
    assert str(a["readout"]) == "wire0" and str(a["schema_version"]) == "readout-v1"
    for part in ("dev", "cal", "test"):
        assert a[f"p_hw_{part}"].shape[1] == 9


# ---------------------------------------------------------------- V3
def test_v3_parity_equals_odd_hamming_weight_mass():
    C.N_QUBITS = 8
    z = _load("cc_sb_seed0.npz")
    w = torch.tensor(z["weights"], dtype=torch.float64)
    L = int(z["n_layers"])
    sp = build_split_sb(0, 8)
    x = sp.x_test[:300]
    R.set_readout("parity")
    p_par = C.exact_probs(x, w, L)
    hw = R.hamming_weight_probs(x, w, L, chunk=128)
    assert hw.shape == (len(x), 9)
    assert np.abs(hw.sum(1) - 1.0).max() < 1e-12
    assert np.abs(p_par.sum(1) - 1.0).max() < 1e-12
    p_odd = hw[:, 1::2].sum(1)
    p_even = hw[:, 0::2].sum(1)
    assert np.abs(p_par[:, 1] - p_odd).max() < 1e-12
    assert np.abs(p_par[:, 0] - p_even).max() < 1e-12


# ---------------------------------------------------------------- V4
def test_v4_margin_diagnostics_spambase_seed0():
    C.N_QUBITS = 8
    z = _load("cc_sb_seed0.npz")
    w = torch.tensor(z["weights"], dtype=torch.float64)
    L = int(z["n_layers"])
    sp = build_split_sb(0, 8)
    R.set_readout("wire0")
    m0 = _margin(C.exact_probs(sp.x_test, w, L))
    R.set_readout("parity")
    m1 = _margin(C.exact_probs(sp.x_test, w, L))
    assert abs(m0.mean() - 0.4266) < 1e-4, m0.mean()
    assert abs((m0 > 0.90).mean() - 0.0070) < 1e-4, (m0 > 0.90).mean()
    assert abs(m1.mean() - 0.7250) < 1e-4, m1.mean()
    assert abs((m1 > 0.90).mean() - 0.2090) < 1e-4, (m1 > 0.90).mean()


# ---------------------------------------------------------------- smoke and purity
def test_smoke_train_two_steps_parity(tmp_path):
    C.N_QUBITS = 8
    sp = build_split_sb(0, 8)
    R.set_readout("parity")
    w, info = C.train_vqc(sp, 0, n_layers=2, steps=2, class_weight=False, verbose=False)
    assert tuple(w.shape) == (2, 8, 3) and torch.isfinite(w).all()
    assert info["steps"] == 2
    circ = C.make_qnode(2)
    out = circ(torch.tensor(sp.x_dev[:5], dtype=torch.float64), w)
    assert tuple(out.shape) == (5, 2)
    assert np.allclose(out.detach().sum(1).numpy(), 1.0)


def test_set_readout_restores_original_and_rejects_unknown():
    orig = R._ORIG_MAKE_QNODE
    R.set_readout("parity")
    assert C.make_qnode is R.make_qnode_parity
    R.set_readout("wire0")
    assert C.make_qnode is orig
    with pytest.raises(ValueError):
        R.set_readout("bogus")


def test_purity_helper_range():
    C.N_QUBITS = 8
    z = _load("cc_sb_seed0.npz")
    sp = build_split_sb(0, 8)
    pur = R.wire0_reduced_purity(sp.x_test[:200], z["weights"], int(z["n_layers"]), chunk=64)
    assert pur.shape == (200,)
    assert pur.min() >= 0.5 - 1e-9 and pur.max() <= 1.0 + 1e-9
    # consistency with the stored single-wire probabilities: |<Z0>| <= sqrt(2*purity - 1)
    p = C.exact_probs(sp.x_test[:200], torch.tensor(z["weights"], dtype=torch.float64), int(z["n_layers"]))
    assert (_margin(p) <= np.sqrt(np.clip(2 * pur - 1, 0, None)) + 1e-9).all()


# ---------------------------------------------------------------- V2a/V2b (plan v05, 4.2.2)
_THREADS = 4


def _identical_to_core(readout: str):
    """Train with cc_core.train_vqc and with R.train_vqc_select(select='bacc') in this very
    process, with the same explicit torch thread count for both runs, and compare weights."""
    C.N_QUBITS = 8
    prev = torch.get_num_threads()
    torch.set_num_threads(_THREADS)
    try:
        sp = build_split_sb(0, 8)
        R.set_readout(readout)
        w_core, info_core = C.train_vqc(sp, 0, n_layers=3, steps=220, lr=0.08, batch=1024,
                                        class_weight=False, verbose=False)
        w_sel, info_sel = R.train_vqc_select(sp, 0, n_layers=3, steps=220, lr=0.08, batch=1024,
                                             select="bacc", class_weight=False, verbose=False)
    finally:
        torch.set_num_threads(prev)
    assert tuple(w_sel.shape) == tuple(w_core.shape) == (3, 8, 3)
    assert float((w_sel - w_core).abs().max()) == 0.0
    assert info_sel["selected_step"] == info_core["selected_step"]
    assert info_sel["selected_dev_bacc"] == info_core["selected_dev_bacc"]
    assert [h["step"] for h in info_sel["history"]] == [h["step"] for h in info_core["history"]]
    assert [h["dev_bacc"] for h in info_sel["history"]] == [h["dev_bacc"] for h in info_core["history"]]
    assert all(set(h) == {"step", "loss", "dev_bacc", "dev_nll"} for h in info_sel["history"])


def test_v2a_select_bacc_bit_identical_to_core_parity():
    """V2a. Both trainings run inside this same test process with the same explicit
    torch.set_num_threads value (so no thread-count dependent summation order differs)."""
    _identical_to_core("parity")


def test_v2b_select_bacc_bit_identical_to_core_wire0():
    """V2b. Same as V2a with the original single-wire readout; both trainings share the same
    process and the same explicit torch thread setting."""
    _identical_to_core("wire0")


# ---------------------------------------------------------------- V3 (plan v05, 4.2.2)
def test_v3_select_from_history_pure_rule_with_ties():
    h = [{"step": 20, "dev_bacc": 0.70, "dev_nll": 0.60},
         {"step": 40, "dev_bacc": 0.80, "dev_nll": 0.50},
         {"step": 60, "dev_bacc": 0.80, "dev_nll": 0.50},     # ties with step 40 on both
         {"step": 80, "dev_bacc": 0.75, "dev_nll": 0.55},
         {"step": 100, "dev_bacc": 0.90, "dev_nll": 0.50}]    # ties on nll, best bacc
    assert R.select_from_history(h, "nll")["step"] == 40      # strict <, earliest tie
    assert R.select_from_history(h, "bacc")["step"] == 100
    h2 = [{"step": 20, "dev_bacc": 0.8, "dev_nll": 0.5}, {"step": 40, "dev_bacc": 0.8, "dev_nll": 0.5}]
    assert R.select_from_history(h2, "bacc")["step"] == 20    # strict >, earliest tie
    assert R.select_from_history(h2, "nll")["step"] == 20
    with pytest.raises(ValueError):
        R.select_from_history(h, "bogus")
    with pytest.raises(ValueError):
        R.select_from_history([], "nll")


def test_v3_select_nll_picks_argmin_of_recorded_dev_nll_short_run():
    C.N_QUBITS = 8
    sp = build_split_sb(0, 8)
    R.set_readout("parity")
    w, info = R.train_vqc_select(sp, 0, n_layers=3, steps=60, select="nll")
    nll = [h["dev_nll"] for h in info["history"]]
    assert [h["step"] for h in info["history"]] == [20, 40, 60]
    assert all(np.isfinite(nll)) and all(v >= 0.0 for v in nll)
    k = int(np.argmin(nll))                                   # np.argmin returns the first minimum
    assert info["select"] == "nll"
    assert info["selected_step"] == info["history"][k]["step"]
    assert info["selected_dev_nll"] == nll[k]
    assert info["selected_dev_bacc"] == info["history"][k]["dev_bacc"]
    assert R.select_from_history(info["history"], "nll")["step"] == info["selected_step"]
    # the returned weights are the checkpoint of the selected step: re-evaluate dev NLL exactly
    p = C.exact_probs(sp.x_dev, w, 3)
    nll_w = float(-np.log(np.clip(p[np.arange(len(sp.y_dev)), sp.y_dev], 1e-12, None)).mean())
    assert abs(nll_w - info["selected_dev_nll"]) < 1e-9
    with pytest.raises(ValueError):
        R.train_vqc_select(sp, 0, steps=1, select="bogus")
